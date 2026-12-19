//! Canonical configuration string parsers shared across env vars and Lua overrides.

use wisp_proto::{BackendKind, ChildLifelinePolicy, ConcurrencyGate, ReasoningEffort, WarmupMode};

use super::WispConfig;

/// Parse a backend kind strictly (`llama_cpp`, `ollama`, `openai`, `mock`, and common OpenAI-compatible aliases).
#[must_use]
pub fn parse_backend_kind_strict(raw: &str) -> Option<BackendKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "llama_cpp" => Some(BackendKind::LlamaCpp),
        "ollama" => Some(BackendKind::Ollama),
        "openai" => Some(BackendKind::OpenAi),
        "mock" => Some(BackendKind::Mock),
        _ => None,
    }
}

/// Choose the machine mode by name (`machine = "<name>"` / `WISP_PROFILE`). The mode must be
/// registered in Lua; see [`WispConfig::validate_mode`].
pub fn apply_profile_or_mode(cfg: &mut WispConfig, raw: &str) {
    cfg.mode = Some(raw.trim().to_ascii_lowercase());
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

/// Parse an `after` value: `"unload"`, `"keep_warm"` (for `keep_warm_secs`, default 30), or
/// `"keep"`. Returns `None` for anything else.
#[must_use]
pub fn parse_after(raw: &str, keep_warm_secs: Option<u64>) -> Option<ChildLifelinePolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "unload" => Some(ChildLifelinePolicy::FreeImmediately),
        "keep_warm" => Some(ChildLifelinePolicy::IdleTtl {
            secs: keep_warm_secs.unwrap_or(30).max(1),
        }),
        "keep" => Some(ChildLifelinePolicy::WaitForUser),
        _ => None,
    }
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
