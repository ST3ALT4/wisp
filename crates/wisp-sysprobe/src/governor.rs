//! Hardware- and model-adaptive execution governor computing [`AdaptiveProfile`].

use wisp_proto::{AdaptiveProfile, BackendKind, HostCapabilities, ModelClass, ModelProfile};

use wisp_config::{ModeSpec, WispConfig};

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
    let reserve_mib = config.effective_keep_free_ram_mib(host.total_ram_mib);
    let safe_model_budget_mib = model_ram_budget_mib(host, config);

    let selected = select_model(
        &sorted_models,
        (!config.backend.is_remote()).then_some(safe_model_budget_mib),
        config.main_model_override(),
        &mut notes,
    );

    let active_model = override_model
        .and_then(|name| sorted_models.iter().copied().find(|m| m.name == name))
        .or(selected);

    let model_class = active_model.map_or(ModelClass::Small, |m| m.class);

    let side_threads = host.side_cpu_ids.len().clamp(1, 4);

    let base_threads = if !host.compute_cpu_ids.is_empty() {
        host.compute_cpu_ids.len()
    } else {
        compute_inference_threads(
            host.preferred_inference_cores,
            config.effective_reserve_cores(host.preferred_inference_cores),
        )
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
            "profile={} | inference_threads={inference_threads} | os_reserved={:?} | side_threads={side_threads}",
            config.active_mode_name(),
            host.os_cpu_ids
        ));
    }

    let max_build_jobs = compute_build_jobs(host, mode_spec.build_jobs);
    notes.push(format!(
        "max_build_jobs={max_build_jobs} (avail_ram={} MiB, reserve={} MiB, load_1m={:.2})",
        host.available_ram_mib, reserve_mib, host.load_avg_1m
    ));

    let max_tools_exposed = config
        .tools
        .max_tools
        .unwrap_or_else(|| tools_for_model_class(model_class));
    let trained = active_model.and_then(|m| m.max_ctx_trained);
    let served = active_model.and_then(|m| m.served_ctx).filter(|c| *c > 0);
    let max_num_ctx = match (config.models.num_ctx, served) {
        // A running server holds its context already; more than that it cannot use.
        (own, Some(served)) => {
            notes.push(format!("the server's context is {served}"));
            own.map_or(served, |c| c.min(served))
        }
        (Some(own), None) => {
            let ctx = own.min(trained.unwrap_or(u32::MAX));
            notes.push(format!("max_num_ctx overridden to {ctx}"));
            ctx
        }
        (None, None) if is_remote(active_model, config) => {
            let loaded = active_model.and_then(|m| m.fits_ctx);
            let ctx = loaded
                .unwrap_or(DEFAULT_MAX_CTX)
                .max(MIN_CTX)
                .min(trained.unwrap_or(u32::MAX));
            notes.push(match loaded {
                Some(loaded) => format!("the server has the model loaded with {loaded}"),
                None => format!("the server does not tell its context: {ctx} assumed"),
            });
            ctx
        }
        (None, None) => {
            let ceiling = context_ceiling(&mode_spec, trained);
            let fits = active_model
                .and_then(|m| context_in_ram(m, safe_model_budget_mib))
                .unwrap_or_else(|| host_context_cap(host.available_ram_mib))
                .max(active_model.and_then(|m| m.fits_ctx).unwrap_or(0));
            bounded_context(fits, ceiling, &mode_spec)
        }
    };

    notes.push(format!(
        "model_class={model_class}, max_num_ctx={max_num_ctx}, max_tools={max_tools_exposed}"
    ));

    AdaptiveProfile {
        inference_threads,
        side_threads,
        max_build_jobs,
        max_num_ctx,
        max_tools_exposed,
        selected_model: selected.map(|m| m.name.clone()),
        notes,
    }
}

/// The configured model if discovered, else the largest one that fits the RAM budget, else the
/// smallest. On another machine (no budget): one it has loaded, else the largest.
fn select_model<'a>(
    sorted_models: &[&'a ModelProfile],
    safe_budget_mib: Option<u64>,
    configured: Option<&str>,
    notes: &mut Vec<String>,
) -> Option<&'a ModelProfile> {
    if sorted_models.is_empty() {
        notes.push(
            "no models discovered yet; profile computed from host capabilities only".to_string(),
        );
        return None;
    }
    configured
        .and_then(|name| sorted_models.iter().copied().find(|m| m.name == name))
        .or_else(|| {
            let mut models = sorted_models.iter().copied();
            match safe_budget_mib {
                Some(budget) => models.rfind(|m| m.size_mib <= budget),
                None => models
                    .rfind(|m| m.fits_ctx.is_some())
                    .or_else(|| sorted_models.last().copied()),
            }
        })
        .or_else(|| sorted_models.first().copied())
}

/// Preferred cores minus the ones the mode keeps for the OS (1..=16; the mode's `max_threads` caps it later).
fn compute_inference_threads(preferred_cores: usize, reserve_cores: usize) -> usize {
    preferred_cores
        .max(1)
        .saturating_sub(reserve_cores)
        .clamp(1, 16)
}

/// Jobs for build tools: 1 on an overloaded host, else the mode's `build_jobs`, else what the
/// host's cores and free RAM allow.
fn compute_build_jobs(host: &HostCapabilities, mode_jobs: Option<usize>) -> usize {
    let cores = host.physical_cores;
    if host.load_avg_1m > (cores.max(1) as f32) * 0.85 {
        return 1;
    }
    let from_host = if host.available_ram_mib <= 8192 || cores <= 4 {
        1
    } else if host.available_ram_mib <= 20480 || cores < 16 {
        (cores / 3).clamp(2, 4)
    } else {
        (cores / 2).clamp(4, 12)
    };
    mode_jobs.unwrap_or(from_host).max(1)
}

/// Tools offered to a model of this size.
const fn tools_for_model_class(class: ModelClass) -> usize {
    match class {
        ModelClass::Micro => 4,
        ModelClass::Small => 5,
        ModelClass::Medium => 8,
        ModelClass::Large => 12,
    }
}

/// Largest context wisp picks by itself, unless the mode's `max_ctx` says otherwise.
pub const DEFAULT_MAX_CTX: u32 = 32768;
/// Smallest one: the system prompt, the tools and a few steps need this much.
const MIN_CTX: u32 = 4096;
/// Compute buffers of a model on top of its weights and context.
const BUFFERS_MIB: u64 = 128;

/// Whether main's model runs on another server, which this machine's memory does not limit.
/// `model` may also be a file wisp is about to load for another role: that one is local.
fn is_remote(model: Option<&ModelProfile>, config: &WispConfig) -> bool {
    model.is_some_and(|m| {
        m.backend == BackendKind::OpenAi
            || (m.backend == config.backend.kind && config.backend.is_remote())
    })
}

/// What to tell the user when the context of the model in use is only assumed.
#[must_use]
pub fn assumed_context_notice(
    models: &[ModelProfile],
    config: &WispConfig,
    model: &str,
) -> Option<String> {
    let found = models.iter().find(|m| m.name == model);
    (is_remote(found, config)
        && config.models.num_ctx.is_none()
        && found.is_some_and(|m| m.served_ctx.is_none() && m.fits_ctx.is_none()))
    .then(|| {
        let trained = found.and_then(|m| m.max_ctx_trained);
        let ctx = DEFAULT_MAX_CTX.min(trained.unwrap_or(u32::MAX));
        format!(
            "the server does not tell how long the context of {model} is; assuming \
             {ctx} tokens. Set `ctx` on the model in init.lua if it is different"
        )
    })
}

/// Upper bound on the context wisp picks for a model on this machine.
#[must_use]
pub fn context_ceiling(mode: &ModeSpec, trained: Option<u32>) -> u32 {
    mode.max_ctx
        .unwrap_or(DEFAULT_MAX_CTX)
        .max(256)
        .min(trained.unwrap_or(u32::MAX))
}

/// `fits` within the limits of the mode, and never too small to work with.
#[must_use]
pub fn bounded_context(fits: u32, ceiling: u32, mode: &ModeSpec) -> u32 {
    fits.max(MIN_CTX)
        .max(mode.min_ctx.unwrap_or(0))
        .min(ceiling)
}

/// Context sizes to try, largest first: `ceiling`, then powers of two and the steps halfway.
pub fn context_steps(ceiling: u32) -> impl Iterator<Item = u32> {
    let mut next = Some(ceiling);
    std::iter::from_fn(move || {
        let now = next?;
        let power = 1u32 << (31 - now.max(2).leading_zeros());
        let half = power / 2;
        let below = [power + half, power, power - half / 2];
        next = below.into_iter().find(|c| *c < now && *c >= MIN_CTX);
        Some(now)
    })
}

/// RAM (MiB) that models may take now.
#[must_use]
pub fn model_ram_budget_mib(host: &HostCapabilities, config: &WispConfig) -> u64 {
    let reserve = config.effective_keep_free_ram_mib(host.total_ram_mib);
    let share = (host.available_ram_mib * config.effective_max_ram_pct()) / 100;
    share
        .min(host.available_ram_mib.saturating_sub(reserve))
        .max(512)
}

/// Largest context `model` can have in `budget_mib` of RAM; `None` if its cost is not known.
fn context_in_ram(model: &ModelProfile, budget_mib: u64) -> Option<u32> {
    // The buffers grow by about 1 MiB per 1024 tokens as well.
    let per_1k = f64::from(model.ctx_mib_per_1k?) + 1.0;
    let left = budget_mib.saturating_sub(model.size_mib + BUFFERS_MIB);
    #[allow(clippy::cast_precision_loss)]
    let tokens = left as f64 / per_1k * 1024.0;
    // Round down to a step: the size must not change with every MiB that is free.
    Some(
        context_steps(1 << 24)
            .find(|c| f64::from(*c) <= tokens)
            .unwrap_or(0),
    )
}

/// Context by free RAM alone, for a model whose own cost is not known.
const fn host_context_cap(available_ram_mib: u64) -> u32 {
    if available_ram_mib <= 10240 {
        4096
    } else if available_ram_mib <= 20480 {
        8192
    } else {
        32768
    }
}
