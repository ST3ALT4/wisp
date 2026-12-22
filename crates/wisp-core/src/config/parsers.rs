//! Canonical configuration string parsers shared across env vars and Lua overrides.

use wisp_proto::{
    BackendKind, ChildLifelinePolicy, ConcurrencyGate, MachineProfile, ReasoningEffort,
};

use serde_json::Value;

use super::WispConfig;

/// Parse a backend kind strictly (`llama_cpp`, `ollama`, `openai`, `mock`).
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

/// Parse a built-in [`MachineProfile`] preset strictly.
#[must_use]
pub fn parse_machine_profile_strict(raw: &str) -> Option<MachineProfile> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pure_ai" => Some(MachineProfile::PureAi),
        "eco" => Some(MachineProfile::Eco),
        "daily_driver" => Some(MachineProfile::DailyDriver),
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
        "mutual_exclusion" => Some(ConcurrencyGate::MutualExclusion),
        "throttled_concurrent" => Some(ConcurrencyGate::ThrottledConcurrent),
        "parallel_budgeted" => Some(ConcurrencyGate::ParallelBudgeted),
        _ => None,
    }
}

/// Parse a reasoning effort level (`off`, `low`, `high`).
///
/// # Errors
/// Says what is accepted.
pub fn parse_reasoning_effort(raw: &str) -> Result<ReasoningEffort, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(ReasoningEffort::Off),
        "low" => Ok(ReasoningEffort::Low),
        "high" => Ok(ReasoningEffort::High),
        _ => Err(format!(
            "unknown reasoning effort `{raw}` (use \"off\", \"low\" or \"high\")"
        )),
    }
}

/// Default for `keep_warm_secs`.
const DEFAULT_KEEP_WARM_SECS: u64 = 30;

/// Parse `after` + `keep_warm_secs`; `keep_warm_secs` alone means `keep_warm`.
///
/// # Errors
/// Says what is accepted, or that the two contradict each other.
pub fn parse_after(
    after: Option<&str>,
    keep_warm_secs: Option<u64>,
) -> Result<Option<ChildLifelinePolicy>, String> {
    let raw = after.map(|s| s.trim().to_ascii_lowercase());
    let policy = match (raw.as_deref(), keep_warm_secs) {
        (None, None) => return Ok(None),
        (_, Some(0)) => return Err("keep_warm_secs: must be at least 1".to_string()),
        (None | Some("keep_warm"), secs) => ChildLifelinePolicy::IdleTtl {
            secs: secs.unwrap_or(DEFAULT_KEEP_WARM_SECS),
        },
        (Some(a @ ("unload" | "keep")), Some(_)) => {
            return Err(format!(
                "keep_warm_secs: only goes with after = \"keep_warm\", not \"{a}\""
            ));
        }
        (Some("unload"), None) => ChildLifelinePolicy::FreeImmediately,
        (Some("keep"), None) => ChildLifelinePolicy::WaitForUser,
        (Some(other), _) => {
            return Err(format!(
                "after: unknown `{other}` (use \"unload\" = free its RAM when done, \"keep_warm\" = \
                 stay loaded keep_warm_secs, \"keep\" = stay loaded until released)"
            ));
        }
    };
    Ok(Some(policy))
}

/// Read `after` / `keep_warm_secs` from a table a Lua hook returned or passed to the SDK.
///
/// # Errors
/// As [`parse_after`], and for the names these fields had before.
pub fn after_from_lua(table: &Value) -> Result<Option<ChildLifelinePolicy>, String> {
    for (old, new) in [
        ("lifeline", "after"),
        ("child_lifeline", "after"),
        ("idle_ttl_secs", "keep_warm_secs"),
        ("ttl_secs", "keep_warm_secs"),
        ("action", "after"),
    ] {
        if table.get(old).is_some() {
            return Err(format!("`{old}` is now `{new}`"));
        }
    }
    let after = match table.get("after") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => return Err(format!("after: expected a string, got {other}")),
    };
    let secs = match table.get("keep_warm_secs") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .ok_or_else(|| format!("keep_warm_secs: expected whole seconds, got {v}"))?,
        ),
    };
    parse_after(after, secs)
}

/// A policy in the words Lua uses: `after`, and `keep_warm_secs` when it applies.
#[must_use]
pub const fn after_words(policy: ChildLifelinePolicy) -> (&'static str, Option<u64>) {
    match policy {
        ChildLifelinePolicy::FreeImmediately => ("unload", None),
        ChildLifelinePolicy::IdleTtl { secs } => ("keep_warm", Some(secs)),
        ChildLifelinePolicy::WaitForUser => ("keep", None),
    }
}

/// Parse an IDE adapter name.
///
/// # Errors
/// Returns the reason when `raw` is not `auto`, `socket` or `none`.
pub fn parse_ide_adapter(raw: &str) -> Result<String, String> {
    let adapter = raw.trim().to_ascii_lowercase();
    if matches!(adapter.as_str(), "auto" | "socket" | "none") {
        Ok(adapter)
    } else {
        Err(format!(
            "unknown `{adapter}` (use \"auto\", \"socket\" or \"none\")"
        ))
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
