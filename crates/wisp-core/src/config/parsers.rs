//! Canonical configuration string parsers shared across env vars and Lua overrides.

use wisp_proto::{
    BackendKind, ChildLifelinePolicy, ConcurrencyGate, MachineProfile, ModelTier,
    OrchestrationMode, ReasoningEffort, SubagentSchedulingMode, WarmupMode,
};

use super::WispConfig;

/// Parse a backend kind strictly (`llama_cpp`, `ollama`, `openai`, `mock`, and common OpenAI-compatible aliases).
#[must_use]
pub fn parse_backend_kind_strict(raw: &str) -> Option<BackendKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "llama_cpp" | "llamacpp" | "llama-server" => Some(BackendKind::LlamaCpp),
        "ollama" => Some(BackendKind::Ollama),
        "openai" | "openai_compat" | "openai-compat" | "openai_compatible" | "custom"
        | "generic" | "vllm" | "lmstudio" | "lm_studio" | "sglang" | "litellm" | "openrouter"
        | "llamafile" | "localai" | "tabby" | "tabbyapi" => Some(BackendKind::OpenAi),
        "mock" => Some(BackendKind::Mock),
        _ => None,
    }
}

/// Parse a backend name, defaulting unrecognized strings to [`BackendKind::LlamaCpp`].
#[must_use]
pub fn parse_backend_kind(raw: &str) -> BackendKind {
    parse_backend_kind_strict(raw).unwrap_or(BackendKind::LlamaCpp)
}

/// Parse a built-in [`MachineProfile`] preset strictly.
#[must_use]
pub fn parse_machine_profile_strict(raw: &str) -> Option<MachineProfile> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pure_ai" | "pure-ai" | "ai" => Some(MachineProfile::PureAi),
        "eco" | "low_power" => Some(MachineProfile::Eco),
        "daily_driver" | "daily-driver" | "desktop" => Some(MachineProfile::DailyDriver),
        _ => None,
    }
}

/// Apply either a built-in [`MachineProfile`] or a custom Lua mode name onto [`WispConfig`].
pub fn apply_profile_or_mode(cfg: &mut WispConfig, raw: &str) {
    if let Some(mp) = parse_machine_profile_strict(raw) {
        cfg.profile = mp;
        cfg.active_mode = None;
    } else {
        cfg.active_mode = Some(raw.trim().to_ascii_lowercase());
    }
}

/// Parse a concurrency gate policy strictly (`mutual_exclusion`, `throttled_concurrent`, `parallel_budgeted`).
#[must_use]
pub fn parse_concurrency_gate_strict(raw: &str) -> Option<ConcurrencyGate> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mutual_exclusion" | "mutual-exclusion" | "exclusive" => {
            Some(ConcurrencyGate::MutualExclusion)
        }
        "throttled_concurrent" | "throttled-concurrent" | "throttled" => {
            Some(ConcurrencyGate::ThrottledConcurrent)
        }
        "parallel_budgeted" | "parallel-budgeted" | "parallel" => {
            Some(ConcurrencyGate::ParallelBudgeted)
        }
        _ => None,
    }
}

/// Parse a model tier (`fast` vs `think`).
#[must_use]
pub fn parse_model_tier(raw: &str) -> ModelTier {
    if raw.trim().eq_ignore_ascii_case("fast") {
        ModelTier::Fast
    } else {
        ModelTier::Think
    }
}

/// Parse a subagent scheduling mode (`serialized`/`shared` vs `reserved_core`).
#[must_use]
pub fn parse_subagent_mode(raw: &str) -> SubagentSchedulingMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "serialized" | "shared" => SubagentSchedulingMode::SerializedCompute,
        _ => SubagentSchedulingMode::ReservedCoreConcurrent,
    }
}

/// Parse a startup warm-up mode (`prefix`, `ping`, `off`).
#[must_use]
pub fn parse_warmup_mode(raw: &str) -> WarmupMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ping" => WarmupMode::Ping,
        "off" | "none" | "false" | "0" => WarmupMode::Off,
        _ => WarmupMode::Prefix,
    }
}

/// Parse a reasoning effort level (`off`/`none`, `low`, `high`).
#[must_use]
pub fn parse_reasoning_effort(raw: &str) -> ReasoningEffort {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => ReasoningEffort::Off,
        "high" => ReasoningEffort::High,
        _ => ReasoningEffort::Low,
    }
}

/// Parse comma- and dash-separated CPU lists such as `"6-10"` or `"6,7,8,9,10"`.
#[must_use]
pub fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((a, b)) = trimmed.split_once('-')
            && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
            && start <= end
            && end - start <= 1024
        {
            for id in start..=end {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            continue;
        }
        if let Ok(id) = trimmed.parse::<usize>()
            && !out.contains(&id)
        {
            out.push(id);
        }
    }
    out.sort_unstable();
    out
}

/// Format CPU IDs as a compact `taskset -c` argument (e.g., `[6, 7, 8]` -> `"6,7,8"`).
#[must_use]
pub fn format_cpu_list(cpus: &[usize]) -> String {
    cpus.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Parse orchestration mode text (`auto`, `single_model`, `orchestrator`).
#[must_use]
pub fn parse_orchestration_mode(raw: &str) -> OrchestrationMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "single" | "single_model" | "single-model" => OrchestrationMode::SingleModel,
        "orchestrator" | "multi" => OrchestrationMode::Orchestrator,
        _ => OrchestrationMode::Auto,
    }
}

/// Parse child lifeline text (`free_immediately`, `idle_ttl[:secs]`, `wait_for_user`).
#[must_use]
pub fn parse_child_lifeline(raw: &str, idle_ttl_secs: Option<u64>) -> ChildLifelinePolicy {
    let lower = raw.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "wait" | "wait_for_user" | "wait-for-user" | "keep" | "keep_alive" | "persistent"
    ) {
        return ChildLifelinePolicy::WaitForUser;
    }
    if let Some(secs_str) = lower.strip_prefix("idle_ttl:")
        && let Ok(secs) = secs_str.trim().parse::<u64>()
    {
        return ChildLifelinePolicy::IdleTtl { secs: secs.max(1) };
    }
    if matches!(
        lower.as_str(),
        "idle_ttl" | "idle-ttl" | "ttl" | "keep_warm"
    ) {
        return ChildLifelinePolicy::IdleTtl {
            secs: idle_ttl_secs.unwrap_or(30).max(1),
        };
    }
    if let Some(secs) = idle_ttl_secs
        && secs > 0
        && lower.is_empty()
    {
        return ChildLifelinePolicy::IdleTtl { secs };
    }
    ChildLifelinePolicy::FreeImmediately
}

/// Normalize a user-provided HTTP, HTTPS, or Unix socket endpoint URL.
#[must_use]
pub fn normalize_http_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("unix://")
        || trimmed.starts_with("http+unix://")
    {
        trimmed.to_string()
    } else if trimmed.starts_with('/') {
        format!("unix://{trimmed}")
    } else {
        format!("http://{trimmed}")
    }
}
