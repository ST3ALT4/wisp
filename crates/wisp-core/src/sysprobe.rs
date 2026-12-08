//! Cross-platform CPU/RAM probing, cached static topology, and `machine_profile` governor.

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;
use std::sync::OnceLock;

use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};
use wisp_proto::{
    AdaptiveProfile, ConcurrencyGate, HostCapabilities, MachineProfile, MemorySnapshot, ModelClass,
    ModelProfile, ResidencyPolicy, SubagentSchedulingMode, TokenBudget,
};

use crate::config::{WispConfig, format_cpu_list, parse_cpu_list};

/// Minimum memory headroom (MiB) reserved before allowing co-resident large+fast models.
const CO_RESIDENT_RESERVE_MIB: u64 = 4096;

#[derive(Debug, Clone)]
struct StaticHostTopology {
    os: String,
    arch: String,
    logical_cpus: usize,
    physical_cores: usize,
    total_ram_mib: u64,
    simd_features: Vec<String>,
    cpu_samples: Vec<CpuTopologySample>,
}

static STATIC_TOPOLOGY: OnceLock<StaticHostTopology> = OnceLock::new();

#[derive(Debug, Clone)]
struct CpuTopologySample {
    logical_id: usize,
    pkg_id: u32,
    core_id: u32,
    score: u64,
}

fn static_topology() -> &'static StaticHostTopology {
    STATIC_TOPOLOGY.get_or_init(init_static_topology)
}

fn init_static_topology() -> StaticHostTopology {
    let fallback_cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);

    #[cfg(target_os = "linux")]
    let linux_samples = read_linux_cpu_samples(Path::new("/sys/devices/system/cpu"));
    #[cfg(not(target_os = "linux"))]
    let linux_samples: Option<Vec<CpuTopologySample>> = None;

    #[cfg(target_os = "linux")]
    let proc_mem = fs::read_to_string("/proc/meminfo")
        .ok()
        .map(|raw| parse_proc_meminfo_snapshot(&raw));
    #[cfg(not(target_os = "linux"))]
    let proc_mem: Option<MemorySnapshot> = None;

    if let (Some(samples), Some(mem)) = (&linux_samples, proc_mem)
        && !samples.is_empty()
        && mem.total_mib > 0
    {
        let mut unique_cores = BTreeMap::new();
        for s in samples {
            unique_cores.insert((s.pkg_id, s.core_id), ());
        }
        return StaticHostTopology {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cpus: samples.len().max(fallback_cpus),
            physical_cores: unique_cores.len().max(1),
            total_ram_mib: mem.total_mib,
            simd_features: detect_simd_features(),
            cpu_samples: samples.clone(),
        };
    }

    let (logical_cpus, total_ram_mib) = match System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    ) {
        Ok(mut sys) => {
            sys.refresh_memory();
            (
                sys.cpus().len().max(fallback_cpus),
                sys.total_memory() / (1024 * 1024),
            )
        }
        Err(_) => (fallback_cpus, 0),
    };
    let physical_cores = System::physical_core_count().unwrap_or(logical_cpus).max(1);

    StaticHostTopology {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        logical_cpus,
        physical_cores,
        total_ram_mib,
        simd_features: detect_simd_features(),
        cpu_samples: linux_samples.unwrap_or_default(),
    }
}

/// Probe live memory, load average, and CPU partition using default (`daily_driver`) profile.
#[must_use]
pub fn probe_host() -> HostCapabilities {
    probe_host_for_config(&WispConfig::baseline())
}

/// Collect minimal raw numeric hardware metrics for Lua `wisp.sys.info()`.
#[must_use]
pub fn collect_lua_sys_info() -> wisp_lua::LuaSysInfo {
    let topo = static_topology();
    let mem = probe_memory_snapshot();
    wisp_lua::LuaSysInfo {
        physical_cores: topo.physical_cores,
        logical_cpus: topo.logical_cpus,
        total_ram_mib: mem.total_mib.max(topo.total_ram_mib),
        available_ram_mib: mem.available_mib,
        swap_used_mib: mem.swap_used_mib,
        load_avg_1m: fast_load_avg_1m(),
    }
}

/// Probe live host capabilities tuned to `config.machine_profile` and `fast_llamacpp_url`.
///
/// Static CPU topology and SIMD flags are cached once via `OnceLock`; only `/proc/meminfo`
/// and `/proc/loadavg` are read per call on Linux.
#[must_use]
pub fn probe_host_for_config(config: &WispConfig) -> HostCapabilities {
    let topo = static_topology();
    let mem = probe_memory_snapshot();
    let load_avg_1m = fast_load_avg_1m();

    let preferred_raw = if topo.cpu_samples.is_empty() {
        topo.physical_cores
    } else {
        count_preferred_cores(&topo.cpu_samples)
    };
    let os_reserved = config.effective_os_reserved_cores(preferred_raw);
    let reserve_subagent = config.has_fast_sidecar()
        && config.subagent_mode == SubagentSchedulingMode::ReservedCoreConcurrent;

    let (preferred_inference_cores, compute_cpu_ids, subagent_cpu_ids, harness_cpu_ids, os_cpu_ids) =
        if topo.cpu_samples.is_empty() {
            partition_uniform_fallback(
                topo.logical_cpus,
                topo.physical_cores,
                os_reserved,
                reserve_subagent,
            )
        } else {
            partition_cpu_samples(&topo.cpu_samples, os_reserved, reserve_subagent)
        };

    HostCapabilities {
        os: topo.os.clone(),
        arch: topo.arch.clone(),
        logical_cpus: topo.logical_cpus,
        physical_cores: topo.physical_cores,
        preferred_inference_cores,
        compute_cpu_ids,
        subagent_cpu_ids,
        harness_cpu_ids,
        os_cpu_ids,
        total_ram_mib: mem.total_mib.max(topo.total_ram_mib),
        available_ram_mib: mem.available_mib,
        load_avg_1m,
        simd_features: topo.simd_features.clone(),
    }
}

/// Probe full live memory and swap snapshot rapidly from `/proc/meminfo` on Linux.
#[must_use]
pub fn probe_memory_snapshot() -> MemorySnapshot {
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
            return parse_proc_meminfo_snapshot(&raw);
        }
    }
    if let Ok(mut sys) = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
    ) {
        sys.refresh_memory();
        let avail = if sys.available_memory() > 0 {
            sys.available_memory()
        } else {
            sys.free_memory()
        };
        return MemorySnapshot {
            total_mib: sys.total_memory() / (1024 * 1024),
            available_mib: avail / (1024 * 1024),
            free_mib: sys.free_memory() / (1024 * 1024),
            cached_mib: 0,
            swap_used_mib: sys.used_swap() / (1024 * 1024),
        };
    }
    MemorySnapshot::default()
}

/// Parse `MemTotal`, `MemAvailable`, `MemFree`, `Cached`, `SwapTotal`, `SwapFree` in one pass.
#[must_use]
pub fn parse_proc_meminfo_snapshot(raw: &str) -> MemorySnapshot {
    let mut snap = MemorySnapshot::default();
    let mut mem_avail_kib = None;
    let mut swap_total_kib = 0u64;
    let mut swap_free_kib = 0u64;

    for line in raw.lines() {
        if let Some(k) = parse_meminfo_kib(line, "MemTotal:") {
            snap.total_mib = k / 1024;
        } else if let Some(k) = parse_meminfo_kib(line, "MemAvailable:") {
            mem_avail_kib = Some(k);
        } else if let Some(k) = parse_meminfo_kib(line, "MemFree:") {
            snap.free_mib = k / 1024;
        } else if let Some(k) = parse_meminfo_kib(line, "Cached:") {
            snap.cached_mib = k / 1024;
        } else if let Some(k) = parse_meminfo_kib(line, "SwapTotal:") {
            swap_total_kib = k;
        } else if let Some(k) = parse_meminfo_kib(line, "SwapFree:") {
            swap_free_kib = k;
        }
    }

    snap.available_mib = mem_avail_kib.map_or(snap.free_mib, |k| k / 1024);
    snap.swap_used_mib = swap_total_kib.saturating_sub(swap_free_kib) / 1024;
    snap
}

fn parse_meminfo_kib(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?;
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

/// Probe live available physical RAM (MiB) rapidly from `/proc/meminfo` on Linux.
#[must_use]
pub fn fast_available_ram_mib() -> u64 {
    probe_memory_snapshot().available_mib
}

fn fast_load_avg_1m() -> f32 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/loadavg")
            && let Some(first) = raw.split_whitespace().next()
            && let Ok(val) = first.parse::<f32>()
        {
            return val;
        }
    }
    System::load_average().map_or(0.0, |l| l.one as f32)
}

/// Compute a deterministic, hardware-, model-, and `machine_profile`-adaptive execution policy.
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

    let mode_spec = config.active_mode_spec();
    let reserve_mib = config.effective_min_avail_ram_mib(host.total_ram_mib);
    let pct_cap = mode_spec
        .and_then(|m| m.max_ram_pct)
        .map(|p| p.clamp(10, 95))
        .unwrap_or(match config.machine_profile {
            MachineProfile::PureAi => 80,
            MachineProfile::DailyDriver => 65,
            MachineProfile::Eco => 55,
        });
    let pct_budget = (host.available_ram_mib * pct_cap) / 100;
    let abs_budget = host.available_ram_mib.saturating_sub(reserve_mib);
    let safe_model_budget_mib = pct_budget.min(abs_budget).max(512);

    let (selected_fast, selected_think) = select_tier_models(
        &sorted_models,
        safe_model_budget_mib,
        config.fast_model_override.as_deref(),
        config.think_model_override.as_deref(),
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

    let subagent_mode = config.subagent_mode;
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
        compute_inference_threads(host.preferred_inference_cores, config.machine_profile)
    };
    let mode_capped_threads = mode_spec
        .and_then(|m| m.max_threads)
        .map_or(base_threads, |cap| base_threads.min(cap.max(1)));
    let inference_threads = config
        .inference_threads_override
        .unwrap_or(mode_capped_threads)
        .max(1);
    if let Some(t) = config.inference_threads_override {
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

    let (concurrency_gate, max_build_jobs) = compute_concurrency_gate(host, config.machine_profile);
    notes.push(format!(
        "concurrency_gate={concurrency_gate}, max_build_jobs={max_build_jobs} (avail_ram={} MiB, reserve={} MiB, load_1m={:.2})",
        host.available_ram_mib, reserve_mib, host.load_avg_1m
    ));

    let (mut token_budget, max_tools_exposed, mut base_ctx_cap) =
        budget_for_model_class(model_class);
    if config.machine_profile == MachineProfile::PureAi
        && host.available_ram_mib >= 24576
        && matches!(model_class, ModelClass::Medium | ModelClass::Large)
    {
        base_ctx_cap = base_ctx_cap.max(16384);
    }

    let host_ctx_cap = host_context_cap(host.available_ram_mib, config.machine_profile);
    let mode_ctx_cap = mode_spec
        .and_then(|m| m.max_ctx_cap)
        .map_or(u32::MAX, |c| c.max(256));
    let trained_ctx_cap = active_model
        .and_then(|m| m.max_ctx_trained)
        .unwrap_or(u32::MAX);
    let mut max_num_ctx = base_ctx_cap
        .min(host_ctx_cap)
        .min(mode_ctx_cap)
        .min(trained_ctx_cap);
    if let Some(ctx_override) = config.num_ctx_override {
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
            "no local models discovered yet; profile computed from host capabilities only"
                .to_string(),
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
) -> (ConcurrencyGate, usize) {
    let overloaded = host.load_avg_1m > (host.physical_cores.max(1) as f32) * 0.85;
    if machine_profile == MachineProfile::Eco
        || host.available_ram_mib <= 8192
        || host.physical_cores <= 4
        || overloaded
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

/// Check safely whether the current process's Linux CPU affinity matches `expected`.
#[must_use]
pub fn current_cpu_affinity_matches(expected: &[usize]) -> bool {
    if expected.is_empty() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/self/status")
            && let Some(allowed) = parse_cpus_allowed_list(&raw)
        {
            let mut sorted_expected = expected.to_vec();
            sorted_expected.sort_unstable();
            sorted_expected.dedup();
            return allowed == sorted_expected;
        }
    }
    false
}

/// Parse `Cpus_allowed_list:` from `/proc/self/status`.
#[must_use]
pub fn parse_cpus_allowed_list(status_text: &str) -> Option<Vec<usize>> {
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return Some(parse_cpu_list(rest));
        }
    }
    None
}

/// Return resolved harness CPU IDs from explicit config override or host probe.
#[must_use]
pub fn resolve_harness_cpus(host: &HostCapabilities, config: &WispConfig) -> Vec<usize> {
    if let Some(ref override_cpus) = config.harness_cpus_override
        && !override_cpus.is_empty()
    {
        return override_cpus.clone();
    }
    host.harness_cpu_ids.clone()
}

/// Build a pure safe `std::process::Command` pinned via `taskset -c` (and optional `nice -n 10`).
#[must_use]
pub fn build_pinned_command_with_nice(
    program: &std::ffi::OsStr,
    harness_cpus: &[usize],
    nice_level: Option<i8>,
) -> std::process::Command {
    #[cfg(target_os = "linux")]
    {
        let use_taskset = !harness_cpus.is_empty() && binary_in_path("taskset");
        let use_nice = nice_level.is_some() && binary_in_path("nice");

        if use_taskset
            && use_nice
            && let Some(lvl) = nice_level
        {
            let mut cmd = std::process::Command::new("taskset");
            cmd.arg("-c")
                .arg(format_cpu_list(harness_cpus))
                .arg("nice")
                .arg("-n")
                .arg(lvl.to_string())
                .arg(program);
            return cmd;
        }
        if use_taskset {
            let mut cmd = std::process::Command::new("taskset");
            cmd.arg("-c")
                .arg(format_cpu_list(harness_cpus))
                .arg(program);
            return cmd;
        }
        if use_nice && let Some(lvl) = nice_level {
            let mut cmd = std::process::Command::new("nice");
            cmd.arg("-n").arg(lvl.to_string()).arg(program);
            return cmd;
        }
    }
    let _ = (harness_cpus, nice_level);
    std::process::Command::new(program)
}

/// Build a pure safe `std::process::Command` pinned via `taskset -c` when available.
#[must_use]
pub fn build_pinned_command(
    program: &std::ffi::OsStr,
    harness_cpus: &[usize],
) -> std::process::Command {
    build_pinned_command_with_nice(program, harness_cpus, None)
}

#[cfg(target_os = "linux")]
fn binary_in_path(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_samples(cpu_root: &Path) -> Option<Vec<CpuTopologySample>> {
    let entries = fs::read_dir(cpu_root).ok()?;
    let mut raw_entries = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let Some(suffix) = name_str.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(logical_id) = suffix.parse::<usize>() else {
            continue;
        };
        let path = entry.path();
        if let Some(online) = read_u64_file(&path.join("online"))
            && online == 0
        {
            continue;
        }
        let pkg = read_u64_file(&path.join("topology/physical_package_id")).unwrap_or(0) as u32;
        let core_id =
            read_u64_file(&path.join("topology/core_id")).unwrap_or(logical_id as u64) as u32;
        let capacity = read_u64_file(&path.join("cpu_capacity"));
        let freq = read_u64_file(&path.join("cpufreq/cpuinfo_max_freq"))
            .or_else(|| read_u64_file(&path.join("cpufreq/scaling_max_freq")));
        raw_entries.push((logical_id, pkg, core_id, capacity, freq));
    }
    if raw_entries.is_empty() {
        return None;
    }

    let caps: Vec<u64> = raw_entries.iter().filter_map(|e| e.3).collect();
    let use_capacity = caps.iter().min() != caps.iter().max();
    let samples = raw_entries
        .into_iter()
        .map(|(logical_id, pkg_id, core_id, cap, freq)| {
            let score = if use_capacity {
                cap.or(freq).unwrap_or(100)
            } else {
                freq.or(cap).unwrap_or(100)
            };
            CpuTopologySample {
                logical_id,
                pkg_id,
                core_id,
                score,
            }
        })
        .collect();
    Some(samples)
}

fn group_preferred_cores(samples: &[CpuTopologySample]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let target_pkg = samples.iter().map(|s| s.pkg_id).min().unwrap_or(0);
    let mut cores: BTreeMap<u32, (u64, Vec<usize>)> = BTreeMap::new();
    let mut extra_pkg_cpus = Vec::new();

    for s in samples {
        if s.pkg_id != target_pkg {
            extra_pkg_cpus.push(s.logical_id);
            continue;
        }
        cores
            .entry(s.core_id)
            .and_modify(|(best_score, ids)| {
                *best_score = (*best_score).max(s.score);
                ids.push(s.logical_id);
            })
            .or_insert_with(|| (s.score, vec![s.logical_id]));
    }

    for (_, ids) in cores.values_mut() {
        ids.sort_unstable();
        ids.dedup();
    }

    let max_score = cores.values().map(|(sc, _)| *sc).max().unwrap_or(0);
    let threshold = if max_score == 0 {
        0
    } else {
        (max_score * 85) / 100
    };

    let mut preferred_cores = Vec::new();
    let mut secondary_cpus = extra_pkg_cpus;

    for (score, ids) in cores.into_values() {
        if score >= threshold {
            preferred_cores.push(ids);
        } else {
            secondary_cpus.extend(ids);
        }
    }

    (preferred_cores, secondary_cpus)
}

fn count_preferred_cores(samples: &[CpuTopologySample]) -> usize {
    let (preferred, _) = group_preferred_cores(samples);
    preferred.len().max(1)
}

fn partition_uniform_fallback(
    logical_cpus: usize,
    physical_cores: usize,
    os_reserved_cores: usize,
    reserve_subagent: bool,
) -> (usize, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let phys = physical_cores.max(1);
    let logical = logical_cpus.max(phys);
    let mut samples = Vec::with_capacity(logical);
    for id in 0..logical {
        samples.push(CpuTopologySample {
            logical_id: id,
            pkg_id: 0,
            core_id: (id % phys) as u32,
            score: 100,
        });
    }
    partition_cpu_samples(&samples, os_reserved_cores, reserve_subagent)
}

/// Partition CPUs into `(preferred_count, compute_cpu_ids, subagent_cpu_ids, harness_cpu_ids, os_cpu_ids)`.
fn partition_cpu_samples(
    samples: &[CpuTopologySample],
    os_reserved_cores: usize,
    reserve_subagent: bool,
) -> (usize, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let (mut preferred_cores, secondary_cpus) = group_preferred_cores(samples);
    let preferred_count = preferred_cores.len().max(1);

    let mut compute_cpu_ids = Vec::new();
    let mut subagent_cpu_ids = Vec::new();
    let mut harness_cpu_ids = secondary_cpus;
    let mut os_cpu_ids = Vec::new();

    // 1. Reserve dedicated physical core(s) (+ SMT siblings) strictly for OS / Neovim / LSP.
    let actual_os_reserve = os_reserved_cores.min(preferred_cores.len().saturating_sub(1));
    for _ in 0..actual_os_reserve {
        if let Some(core_cpus) = preferred_cores.pop() {
            os_cpu_ids.extend(core_cpus);
        }
    }

    // 2. Carve out 1 physical core + SMT sibling(s) for Fast subagent ONLY when sidecar is active.
    if reserve_subagent
        && preferred_cores.len() >= 3
        && let Some(sub_cpus) = preferred_cores.pop()
    {
        subagent_cpu_ids.extend(sub_cpus);
    }

    // 3. Remaining preferred physical cores go to Think compute; their SMT siblings run wisp harness.
    for ids in preferred_cores {
        if let Some((&primary, siblings)) = ids.split_first() {
            compute_cpu_ids.push(primary);
            harness_cpu_ids.extend_from_slice(siblings);
        }
    }

    compute_cpu_ids.sort_unstable();
    subagent_cpu_ids.sort_unstable();
    harness_cpu_ids.sort_unstable();
    harness_cpu_ids.dedup();
    os_cpu_ids.sort_unstable();

    (
        preferred_count,
        compute_cpu_ids,
        subagent_cpu_ids,
        harness_cpu_ids,
        os_cpu_ids,
    )
}

#[cfg(test)]
fn estimate_preferred_cores_from_samples(
    samples: &[(u32, u32, Option<u64>, Option<u64>)],
) -> Option<usize> {
    if samples.is_empty() {
        return None;
    }

    let target_pkg = samples.iter().map(|&(pkg, _, _, _)| pkg).min().unwrap_or(0);
    let pkg_samples: Vec<_> = samples
        .iter()
        .copied()
        .filter(|&(pkg, _, _, _)| pkg == target_pkg)
        .collect();

    let caps: Vec<u64> = pkg_samples.iter().filter_map(|s| s.2).collect();
    let use_capacity = caps.iter().min() != caps.iter().max();

    let converted: Vec<CpuTopologySample> = pkg_samples
        .into_iter()
        .enumerate()
        .map(|(idx, (pkg_id, core_id, cap, freq))| CpuTopologySample {
            logical_id: idx,
            pkg_id,
            core_id,
            score: if use_capacity {
                cap.or(freq).unwrap_or(100)
            } else {
                freq.or(cap).unwrap_or(100)
            },
        })
        .collect();

    Some(count_preferred_cores(&converted))
}

#[cfg(target_os = "linux")]
fn read_u64_file(path: &Path) -> Option<u64> {
    let raw = fs::read_to_string(path).ok()?;
    raw.trim().parse::<u64>().ok()
}

fn detect_simd_features() -> Vec<String> {
    let mut feats = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma".to_string());
        }
        if std::arch::is_x86_feature_detected!("avxvnni") {
            feats.push("avxvnni".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            feats.push("neon".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            feats.push("dotprod".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            feats.push("sve".to_string());
        }
    }
    feats
}

#[cfg(test)]
mod tests {
    use wisp_proto::BackendKind;

    use super::*;

    fn sample_model(name: &str, params_b: f32, size_mib: u64) -> ModelProfile {
        ModelProfile {
            name: name.to_string(),
            backend: BackendKind::LlamaCpp,
            param_billions: params_b,
            quantization: Some("Q4_K_M".to_string()),
            size_mib,
            max_ctx_trained: Some(32768),
            class: ModelClass::from_params_billions(params_b),
            supports_tools: true,
        }
    }

    fn host(phys: usize, pref: usize, avail_mib: u64, load: f32) -> HostCapabilities {
        HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            logical_cpus: phys * 2,
            physical_cores: phys,
            preferred_inference_cores: pref,
            compute_cpu_ids: (0..pref).collect(),
            subagent_cpu_ids: Vec::new(),
            harness_cpu_ids: (pref..(phys * 2)).collect(),
            os_cpu_ids: Vec::new(),
            total_ram_mib: avail_mib + 2048,
            available_ram_mib: avail_mib,
            load_avg_1m: load,
            simd_features: vec!["avx2".to_string()],
        }
    }

    #[test]
    fn constrained_laptop_selects_safe_single_model_and_mutual_exclusion() {
        let h = host(4, 4, 4096, 0.5);
        let models = vec![
            sample_model("tiny:1.5b", 1.5, 986),
            sample_model("big:7b", 7.0, 4800),
        ];
        let cfg = WispConfig::default();
        let profile = compute_adaptive_profile(&h, &models, &cfg, None);

        assert_eq!(profile.selected_fast_model.as_deref(), Some("tiny:1.5b"));
        assert_eq!(profile.selected_think_model.as_deref(), Some("tiny:1.5b"));
        assert_eq!(profile.residency_policy, ResidencyPolicy::SingleModelOnly);
        assert_eq!(profile.concurrency_gate, ConcurrencyGate::MutualExclusion);
        assert!(profile.max_num_ctx <= 2048);
        assert_eq!(profile.max_tools_exposed, 4);
    }

    #[test]
    fn workstation_unlocks_coresident_and_parallel_budget_in_pure_ai() {
        let h = host(32, 32, 48000, 1.0);
        let models = vec![
            sample_model("small:3b", 3.0, 2200),
            sample_model("coder:14b", 14.0, 9200),
        ];
        let cfg = WispConfig {
            machine_profile: MachineProfile::PureAi,
            ..Default::default()
        };
        let profile = compute_adaptive_profile(&h, &models, &cfg, None);

        assert_eq!(profile.residency_policy, ResidencyPolicy::CoResident);
        assert_eq!(profile.concurrency_gate, ConcurrencyGate::ParallelBudgeted);
        assert_eq!(profile.max_num_ctx, 16384);
        assert_eq!(profile.max_tools_exposed, 8);
    }

    #[test]
    fn hybrid_core_scoring_filters_efficiency_cores_and_extra_sockets() {
        let x86_samples = vec![
            (0, 0, Some(1024), Some(4_800_000)),
            (0, 0, Some(1024), Some(4_800_000)),
            (0, 1, Some(1024), Some(4_500_000)),
            (0, 1, Some(1024), Some(4_500_000)),
            (0, 2, Some(1024), Some(3_800_000)),
            (0, 3, Some(1024), Some(3_800_000)),
            (0, 4, Some(1024), Some(2_500_000)),
            (1, 0, Some(1024), Some(4_800_000)),
        ];
        assert_eq!(estimate_preferred_cores_from_samples(&x86_samples), Some(2));
    }

    #[test]
    fn partitions_six_core_smt_for_daily_driver_vs_pure_ai() {
        let mut samples = Vec::new();
        for core in 0..6u32 {
            samples.push(CpuTopologySample {
                logical_id: core as usize,
                pkg_id: 0,
                core_id: core,
                score: 4_500_000,
            });
            samples.push(CpuTopologySample {
                logical_id: (core + 6) as usize,
                pkg_id: 0,
                core_id: core,
                score: 4_500_000,
            });
        }

        // Daily driver + Fast sidecar: 4 compute, 1 subagent (4,10), 1 dedicated OS (5,11), 4 harness (6..9)
        let (pref, compute, subagent, harness, os) = partition_cpu_samples(&samples, 1, true);
        assert_eq!(pref, 6);
        assert_eq!(compute, vec![0, 1, 2, 3]);
        assert_eq!(subagent, vec![4, 10]);
        assert_eq!(os, vec![5, 11]);
        assert_eq!(harness, vec![6, 7, 8, 9]);

        // Daily driver single-model (no Fast sidecar): 5 compute, 1 OS (5,11), 5 harness (6..10)
        let (_, compute_single, sub_single, harness_single, os_single) =
            partition_cpu_samples(&samples, 1, false);
        assert_eq!(compute_single, vec![0, 1, 2, 3, 4]);
        assert!(sub_single.is_empty());
        assert_eq!(os_single, vec![5, 11]);
        assert_eq!(harness_single, vec![6, 7, 8, 9, 10]);

        // PureAi with Fast sidecar: 5 compute, 1 subagent (5,11), 0 OS reserve, 5 harness (6..10)
        let (_, compute_ai, sub_ai, harness_ai, os_ai) = partition_cpu_samples(&samples, 0, true);
        assert_eq!(compute_ai, vec![0, 1, 2, 3, 4]);
        assert_eq!(sub_ai, vec![5, 11]);
        assert!(os_ai.is_empty());
        assert_eq!(harness_ai, vec![6, 7, 8, 9, 10]);
    }

    #[test]
    fn parses_full_proc_meminfo_snapshot_and_cpus_allowed_list() {
        let meminfo = "MemTotal:       32645120 kB\nMemFree:         2048000 kB\nMemAvailable:   11796480 kB\nCached:          8192000 kB\nSwapTotal:       4194304 kB\nSwapFree:        3670016 kB\n";
        let snap = parse_proc_meminfo_snapshot(meminfo);
        assert_eq!(snap.total_mib, 31880);
        assert_eq!(snap.available_mib, 11520);
        assert_eq!(snap.free_mib, 2000);
        assert_eq!(snap.cached_mib, 8000);
        assert_eq!(snap.swap_used_mib, 512);

        let status = "Name:\twispd\nCpus_allowed:\t0fc0\nCpus_allowed_list:\t6-10\n";
        assert_eq!(parse_cpus_allowed_list(status), Some(vec![6, 7, 8, 9, 10]));
    }

    #[test]
    fn custom_mode_spec_overrides_reserves_threads_and_ctx() {
        let mut cfg = WispConfig::from_env();
        cfg.active_mode = Some("gaming".to_string());
        cfg.modes.insert(
            "gaming".to_string(),
            crate::config::ModeSpec {
                os_reserved_cores: Some(4),
                min_avail_ram_mib: Some(6144),
                max_ram_pct: Some(50),
                max_threads: Some(2),
                max_ctx_cap: Some(2048),
                nice_level: Some(15),
                daemon_worker_threads: Some(1),
            },
        );
        assert_eq!(cfg.active_mode_name(), "gaming");
        assert_eq!(cfg.effective_os_reserved_cores(8), 4);
        assert_eq!(cfg.effective_min_avail_ram_mib(16384), 6144);
        assert_eq!(cfg.effective_nice_level(), Some(15));
        assert_eq!(cfg.daemon_worker_threads(), 1);

        let host = HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            logical_cpus: 16,
            physical_cores: 8,
            preferred_inference_cores: 8,
            compute_cpu_ids: vec![0, 1, 2, 3],
            subagent_cpu_ids: Vec::new(),
            harness_cpu_ids: vec![4, 5],
            os_cpu_ids: vec![6, 7],
            total_ram_mib: 16384,
            available_ram_mib: 12288,
            load_avg_1m: 0.4,
            simd_features: vec!["avx2".to_string()],
        };
        let profile = compute_adaptive_profile(&host, &[], &cfg, None);
        assert_eq!(profile.inference_threads, 2);
        assert_eq!(profile.max_num_ctx, 2048);
    }
}
