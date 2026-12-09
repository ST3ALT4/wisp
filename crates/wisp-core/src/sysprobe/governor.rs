//! Hardware- and model-adaptive execution governor computing [`AdaptiveProfile`].

use wisp_proto::{
    AdaptiveProfile, ConcurrencyGate, HostCapabilities, MachineProfile, ModelClass, ModelProfile,
    ResidencyPolicy, SubagentSchedulingMode, TokenBudget,
};

use crate::config::WispConfig;

/// Minimum memory headroom (MiB) reserved before allowing co-resident large+fast models.
const CO_RESIDENT_RESERVE_MIB: u64 = 4096;

/// Compute a deterministic, hardware-, model-, and `profile`-adaptive execution policy.
#[must_use]
pub fn compute_adaptive_profile(
    host: &HostCapabilities,
    models: &[ModelProfile],
    config: &WispConfig,
    override_model: Option<&str>,
) -> AdaptiveProfile {
    let mut notes = Vec::new();
    let mut sorted_models: Vec<&ModelProfile> = models.iter().collect();
    sorted_models.sort_by(|a, b| {
        a.param_billions
            .total_cmp(&b.param_billions)
            .then_with(|| a.size_mib.cmp(&b.size_mib))
            .then_with(|| a.name.cmp(&b.name))
    });

    let mode_spec = config.resolved_active_mode_spec(
        host.preferred_inference_cores,
        host.physical_cores,
        host.total_ram_mib,
        host.available_ram_mib,
    );
    let reserve_mib = config.effective_min_avail_ram_mib(host.total_ram_mib);
    let pct_cap = config.effective_max_ram_pct();
    let pct_budget = (host.available_ram_mib * pct_cap) / 100;
    let abs_budget = host.available_ram_mib.saturating_sub(reserve_mib);
    let safe_model_budget_mib = pct_budget.min(abs_budget).max(512);

    let (selected_fast, selected_think) = select_tier_models(
        &sorted_models,
        safe_model_budget_mib,
        config.effective_fast_model_override(),
        config.effective_think_model_override(),
        &mut notes,
    );

    let active_model = override_model
        .and_then(|name| sorted_models.iter().copied().find(|m| m.name == name))
        .or(selected_think)
        .or(selected_fast);

    let model_class = active_model.map_or(ModelClass::Small, |m| m.class);

    let residency_policy = compute_residency_policy(
        host.available_ram_mib,
        safe_model_budget_mib,
        selected_fast,
        selected_think,
        &mut notes,
    );

    let subagent_mode = config.resources.subagent_mode;
    let subagent_threads = match subagent_mode {
        SubagentSchedulingMode::ReservedCoreConcurrent if !host.subagent_cpu_ids.is_empty() => {
            host.subagent_cpu_ids.len().clamp(1, 4)
        }
        SubagentSchedulingMode::ReservedCoreConcurrent => 1,
        SubagentSchedulingMode::SerializedCompute => host
            .compute_cpu_ids
            .len()
            .max(host.preferred_inference_cores)
            .clamp(1, 8),
    };

    let base_threads = if !host.compute_cpu_ids.is_empty() {
        host.compute_cpu_ids.len()
    } else {
        compute_inference_threads(host.preferred_inference_cores, config.profile)
    };
    let mode_capped_threads = mode_spec
        .max_threads
        .map_or(base_threads, |cap| base_threads.min(cap.max(1)));
    let inference_threads = config.models.threads.unwrap_or(mode_capped_threads).max(1);
    if let Some(t) = config.models.threads {
        notes.push(format!(
            "inference_threads overridden to {t} via config/env"
        ));
    } else {
        notes.push(format!(
            "profile={} | inference_threads={inference_threads} | os_reserved={:?} | subagent_threads={subagent_threads} ({subagent_mode})",
            config.active_mode_name(),
            host.os_cpu_ids
        ));
    }

    let (concurrency_gate, max_build_jobs) =
        compute_concurrency_gate(host, config.profile, mode_spec.concurrency_gate);
    notes.push(format!(
        "concurrency_gate={concurrency_gate}, max_build_jobs={max_build_jobs} (avail_ram={} MiB, reserve={} MiB, load_1m={:.2})",
        host.available_ram_mib, reserve_mib, host.load_avg_1m
    ));

    let (mut token_budget, max_tools_exposed, mut base_ctx_cap) =
        budget_for_model_class(model_class);
    if config.profile == MachineProfile::PureAi
        && host.available_ram_mib >= 24576
        && matches!(model_class, ModelClass::Medium | ModelClass::Large)
    {
        base_ctx_cap = base_ctx_cap.max(16384);
    }

    let host_ctx_cap = host_context_cap(host.available_ram_mib, config.profile);
    let mode_ctx_cap = mode_spec.max_ctx_cap.map_or(u32::MAX, |c| c.max(256));
    let trained_ctx_cap = active_model
        .and_then(|m| m.max_ctx_trained)
        .unwrap_or(u32::MAX);
    let mut max_num_ctx = base_ctx_cap
        .min(host_ctx_cap)
        .min(mode_ctx_cap)
        .min(trained_ctx_cap);
    if let Some(ctx_override) = config.models.num_ctx {
        max_num_ctx = ctx_override.min(trained_ctx_cap);
        notes.push(format!("max_num_ctx overridden to {max_num_ctx}"));
    }

    let prompt_ceiling = (max_num_ctx * 3) / 4;
    if token_budget.total() > prompt_ceiling && prompt_ceiling > 0 {
        token_budget = scale_token_budget(token_budget, prompt_ceiling);
    }

    notes.push(format!(
        "model_class={model_class}, max_num_ctx={max_num_ctx}, active_prompt_budget={} tok, max_tools={max_tools_exposed}",
        token_budget.total()
    ));

    AdaptiveProfile {
        inference_threads,
        subagent_threads,
        subagent_mode,
        max_build_jobs,
        max_num_ctx,
        max_tools_exposed,
        residency_policy,
        concurrency_gate,
        token_budget,
        selected_fast_model: selected_fast.map(|m| m.name.clone()),
        selected_think_model: selected_think.map(|m| m.name.clone()),
        notes,
    }
}

fn select_tier_models<'a>(
    sorted_models: &[&'a ModelProfile],
    safe_budget_mib: u64,
    fast_override: Option<&str>,
    think_override: Option<&str>,
    notes: &mut Vec<String>,
) -> (Option<&'a ModelProfile>, Option<&'a ModelProfile>) {
    if sorted_models.is_empty() {
        notes.push(
            "no models discovered yet; profile computed from host capabilities only".to_string(),
        );
        return (None, None);
    }

    let find_named = |name: &str| sorted_models.iter().copied().find(|m| m.name == name);

    let selected_fast = fast_override
        .and_then(find_named)
        .or_else(|| {
            sorted_models
                .iter()
                .copied()
                .find(|m| m.size_mib <= safe_budget_mib)
        })
        .or_else(|| sorted_models.first().copied());

    let selected_think = think_override
        .and_then(find_named)
        .or_else(|| {
            sorted_models
                .iter()
                .copied()
                .rfind(|m| m.size_mib <= safe_budget_mib)
        })
        .or(selected_fast);

    if let Some(think) = selected_think
        && think.size_mib > safe_budget_mib
    {
        notes.push(format!(
            "warning: lightest available model '{}' ({} MiB) exceeds safe RAM budget ({safe_budget_mib} MiB)",
            think.name, think.size_mib
        ));
    }

    (selected_fast, selected_think)
}

fn compute_residency_policy(
    available_ram_mib: u64,
    safe_budget_mib: u64,
    fast: Option<&ModelProfile>,
    think: Option<&ModelProfile>,
    notes: &mut Vec<String>,
) -> ResidencyPolicy {
    let (Some(fast_m), Some(think_m)) = (fast, think) else {
        return if available_ram_mib <= 7168 {
            ResidencyPolicy::SingleModelOnly
        } else {
            ResidencyPolicy::SwapOnTierChange
        };
    };

    if fast_m.name == think_m.name || available_ram_mib <= 6144 {
        notes.push(
            "residency=single_model_only (single active model keeps RAM predictable)".to_string(),
        );
        return ResidencyPolicy::SingleModelOnly;
    }

    let combined = fast_m.size_mib.saturating_add(think_m.size_mib);
    if available_ram_mib >= 12288
        && combined.saturating_add(CO_RESIDENT_RESERVE_MIB) <= available_ram_mib
    {
        notes.push(format!(
            "residency=co_resident (fast+think={} MiB + {} MiB reserve <= {} MiB avail)",
            combined, CO_RESIDENT_RESERVE_MIB, available_ram_mib
        ));
        ResidencyPolicy::CoResident
    } else if think_m.size_mib <= safe_budget_mib {
        notes.push(format!(
            "residency=swap_on_tier_change (unloads inactive tier model; avail={} MiB)",
            available_ram_mib
        ));
        ResidencyPolicy::SwapOnTierChange
    } else {
        ResidencyPolicy::SingleModelOnly
    }
}

fn compute_inference_threads(preferred_cores: usize, machine_profile: MachineProfile) -> usize {
    let cores = preferred_cores.max(1);
    let reserved = match machine_profile {
        MachineProfile::PureAi => 0,
        MachineProfile::DailyDriver => {
            if cores >= 10 {
                2
            } else if cores >= 6 {
                1
            } else {
                0
            }
        }
        MachineProfile::Eco => {
            if cores >= 6 {
                2
            } else if cores >= 4 {
                1
            } else {
                0
            }
        }
    };
    cores.saturating_sub(reserved).clamp(1, 16)
}

fn compute_concurrency_gate(
    host: &HostCapabilities,
    machine_profile: MachineProfile,
    mode_gate: Option<ConcurrencyGate>,
) -> (ConcurrencyGate, usize) {
    let overloaded = host.load_avg_1m > (host.physical_cores.max(1) as f32) * 0.85;
    if overloaded {
        let jobs = (host.physical_cores / 2).clamp(1, 2);
        return (ConcurrencyGate::MutualExclusion, jobs);
    }

    if let Some(gate) = mode_gate {
        let jobs = match gate {
            ConcurrencyGate::MutualExclusion => (host.physical_cores / 2).clamp(1, 2),
            ConcurrencyGate::ThrottledConcurrent => (host.physical_cores / 3).clamp(2, 4),
            ConcurrencyGate::ParallelBudgeted => (host.physical_cores / 2).clamp(4, 12),
        };
        return (gate, jobs);
    }

    if machine_profile == MachineProfile::Eco
        || host.available_ram_mib <= 8192
        || host.physical_cores <= 4
    {
        let jobs = (host.physical_cores / 2).clamp(1, 2);
        (ConcurrencyGate::MutualExclusion, jobs)
    } else if machine_profile == MachineProfile::DailyDriver
        || host.available_ram_mib <= 20480
        || host.physical_cores < 16
    {
        let jobs = (host.physical_cores / 3).clamp(2, 4);
        (ConcurrencyGate::ThrottledConcurrent, jobs)
    } else {
        let jobs = (host.physical_cores / 2).clamp(4, 12);
        (ConcurrencyGate::ParallelBudgeted, jobs)
    }
}

const fn budget_for_model_class(class: ModelClass) -> (TokenBudget, usize, u32) {
    match class {
        ModelClass::Micro => (
            TokenBudget {
                system: 400,
                repo_map: 350,
                target_ast: 750,
                diagnostics: 250,
                history: 300,
            },
            4,
            3072,
        ),
        ModelClass::Small => (
            TokenBudget {
                system: 500,
                repo_map: 600,
                target_ast: 1400,
                diagnostics: 450,
                history: 900,
            },
            5,
            4096,
        ),
        ModelClass::Medium => (
            TokenBudget {
                system: 700,
                repo_map: 1200,
                target_ast: 3000,
                diagnostics: 800,
                history: 2000,
            },
            8,
            8192,
        ),
        ModelClass::Large => (
            TokenBudget {
                system: 900,
                repo_map: 2200,
                target_ast: 5000,
                diagnostics: 1200,
                history: 4000,
            },
            12,
            16384,
        ),
    }
}

const fn host_context_cap(available_ram_mib: u64, profile: MachineProfile) -> u32 {
    let base = if available_ram_mib <= 6144 {
        2048
    } else if available_ram_mib <= 10240 {
        4096
    } else if available_ram_mib <= 20480 {
        8192
    } else {
        32768
    };
    match profile {
        MachineProfile::Eco => {
            if base > 4096 {
                4096
            } else {
                base
            }
        }
        MachineProfile::DailyDriver => base,
        MachineProfile::PureAi => {
            if available_ram_mib > 10240 && base < 16384 {
                16384
            } else {
                base
            }
        }
    }
}

fn scale_token_budget(budget: TokenBudget, target_total: u32) -> TokenBudget {
    let current = budget.total().max(1);
    let scale = |v: u32| -> u32 {
        ((u64::from(v) * u64::from(target_total)) / u64::from(current)).max(64) as u32
    };
    TokenBudget {
        system: scale(budget.system),
        repo_map: scale(budget.repo_map),
        target_ast: scale(budget.target_ast),
        diagnostics: scale(budget.diagnostics),
        history: scale(budget.history),
    }
}
