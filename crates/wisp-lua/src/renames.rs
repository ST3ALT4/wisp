//! Names that changed in the Lua API. The old ones are errors; these hints say what to write.

/// Old name and what replaced it.
const RENAMED: &[(&str, &str)] = &[
    ("gpu", "`device`"),
    ("reasoning", "`reasoning_effort`"),
    ("preserve_thinking", "`keep_thinking`"),
    ("os_reserved_cores", "`reserve_cores`"),
    ("min_avail_ram_mib", "`keep_free_ram_mib`"),
    ("max_ctx_cap", "`max_ctx`"),
    (
        "sandbox",
        "`lua` (the sandbox for commands is `tools.sandbox`)",
    ),
    ("sandbox_network", "`sandbox = { network = ... }`"),
    ("sandbox_write", "`sandbox = { write = ... }`"),
    ("sandbox_hide", "`sandbox = { hide = ... }`"),
    (
        "compaction_trigger_tokens",
        "`compaction = { trigger_tokens = ... }`",
    ),
    (
        "compaction_summarizer",
        "`compaction = { summarizer = ... }`",
    ),
    (
        "compaction_timeout_secs",
        "`compaction = { timeout_secs = ... }`",
    ),
    ("concurrency_gate", "`build_jobs` (a number)"),
    ("adapter", "`enabled` (`true` or `false`)"),
    ("supports_tools", "`models.<key>.supports_tools`"),
    ("pre_prompt", "`on_prompt`"),
    ("pre_tool_call", "`on_tool_call`"),
    ("post_edit", "`on_edit`"),
];

/// What replaced `old`, if it is a name wisp used to accept.
#[must_use]
pub fn renamed(old: &str) -> Option<&'static str> {
    RENAMED.iter().find(|(o, _)| *o == old).map(|(_, new)| *new)
}

/// Add the new name to an "unknown field `x`" message when `x` is an old one.
#[must_use]
pub fn explain_renamed(msg: String) -> String {
    let hint = msg
        .split_once("unknown field `")
        .and_then(|(_, rest)| rest.split_once('`'))
        .and_then(|(old, _)| Some(format!("`{old}` is now called {}: ", renamed(old)?)));
    match hint {
        Some(hint) => format!("{hint}{msg}"),
        None => msg,
    }
}
