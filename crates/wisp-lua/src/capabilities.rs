//! Hook event bitmasks and sandbox capability permissions for Lua extensions.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// Lifecycle hook points exposed to LuaJIT plugins in `init.lua`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    /// Runs once when an agent session initializes.
    OnSessionStart,
    /// Runs once when an agent session finishes.
    OnSessionEnd,
    /// Runs before building the prompt payload for a turn.
    OnPrompt,
    /// Runs after context gathering to customize or trim context slices.
    OnContextPack,
    /// Runs before turn routing to customize `role`, `model`, `reasoning_effort`, or `sampling`.
    OnRoute,
    /// Runs right before a turn on a role whose model server wisp starts on demand.
    OnChildStart,
    /// Runs right after that turn; may return `{ after = ..., keep_warm_secs = ... }`.
    OnChildDone,
    /// Runs before executing any tool call; can approve, transform, or deny.
    OnToolCall,
    /// Runs after applying a verified file edit batch.
    OnEdit,
    /// Runs post-edit verification steps cleanly from Lua.
    OnVerify,
    /// Runs when a syntax/compiler/LSP check fails after an edit.
    OnVerifyFail,
    /// Runs before asking the user for interactive diff or command approval.
    OnApproval,
    /// Runs before history compaction; may return `{ summary = "..." }` to replace the digest.
    OnCompact,
    /// Runs after the assistant answers; may replace `advice`.
    OnAssistant,
    /// Runs after each model turn of the built-in loop, before its tool calls run; may return
    /// `{ tool_calls = {...}, text = "..." }` (e.g. parse tool calls written as plain text).
    OnResponse,
    /// Runs when memory runs short; may choose what wisp gives up (context, idle models, KV cache).
    OnMemoryPressure,
    /// Runs before wisp starts a `llama-server`, once it knows where the model will run.
    OnServerStart,
    /// Runs when the static start of the prompt is built; may change its text and tool descriptions.
    OnPrefix,
}

impl HookEvent {
    /// Every hook, in the order `wisp.on` documents them.
    pub const ALL: [Self; 18] = [
        Self::OnSessionStart,
        Self::OnSessionEnd,
        Self::OnPrompt,
        Self::OnContextPack,
        Self::OnRoute,
        Self::OnChildStart,
        Self::OnChildDone,
        Self::OnToolCall,
        Self::OnEdit,
        Self::OnVerify,
        Self::OnVerifyFail,
        Self::OnApproval,
        Self::OnCompact,
        Self::OnAssistant,
        Self::OnResponse,
        Self::OnMemoryPressure,
        Self::OnServerStart,
        Self::OnPrefix,
    ];

    /// Canonical snake_case event name used in `wisp.on(name, fn)` and JSON frames.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnSessionStart => "on_session_start",
            Self::OnSessionEnd => "on_session_end",
            Self::OnPrompt => "on_prompt",
            Self::OnContextPack => "on_context_pack",
            Self::OnRoute => "on_route",
            Self::OnChildStart => "on_child_start",
            Self::OnChildDone => "on_child_done",
            Self::OnToolCall => "on_tool_call",
            Self::OnEdit => "on_edit",
            Self::OnVerify => "on_verify",
            Self::OnVerifyFail => "on_verify_fail",
            Self::OnApproval => "on_approval",
            Self::OnCompact => "on_compact",
            Self::OnAssistant => "on_assistant",
            Self::OnResponse => "on_response",
            Self::OnMemoryPressure => "on_memory_pressure",
            Self::OnServerStart => "on_server_start",
            Self::OnPrefix => "on_prefix",
        }
    }

    /// Parse an event name exactly as `wisp.on` stores it into [`HookEvent`].
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|ev| ev.as_str() == raw)
    }

    /// Keys wisp reads from the table this hook returns; empty for hooks that only observe.
    #[must_use]
    pub const fn answer_fields(self) -> &'static [&'static str] {
        match self {
            Self::OnSessionStart | Self::OnSessionEnd | Self::OnEdit => &[],
            Self::OnPrompt => &["prompt"],
            Self::OnContextPack => &["diagnostics"],
            Self::OnRoute => &[
                "role",
                "model",
                "reasoning_effort",
                "sampling",
                "after",
                "keep_warm_secs",
            ],
            Self::OnChildStart => &["cancel", "model", "after", "keep_warm_secs"],
            Self::OnChildDone => &["after", "keep_warm_secs"],
            Self::OnToolCall => &["action", "reason", "arguments"],
            Self::OnVerify => &["ok", "message"],
            Self::OnVerifyFail => &["consult", "question"],
            Self::OnApproval => &["action", "reason"],
            Self::OnCompact => &["summary", "skip", "keep_recent"],
            Self::OnAssistant => &["advice"],
            Self::OnResponse => &["tool_calls", "text", "text_mode", "result_template"],
            Self::OnMemoryPressure => &["max_ctx", "compact", "unload_idle", "erase_slot"],
            Self::OnServerStart => &["speculative", "threads", "threads_batch", "llama"],
            Self::OnPrefix => &["system", "instructions", "tools"],
        }
    }

    /// Answer keys whose tables add up when several hooks set them; others are replaced.
    #[must_use]
    pub const fn merged_fields(self) -> &'static [&'static str] {
        match self {
            Self::OnPrefix => &["tools"],
            Self::OnServerStart => &["llama"],
            _ => &[],
        }
    }

    /// Values of `action` for hooks that decide about an action; empty for all others.
    #[must_use]
    pub const fn answer_actions(self) -> &'static [&'static str] {
        match self {
            Self::OnToolCall => &["allow", "deny", "modify"],
            Self::OnApproval => &["allow", "deny"],
            _ => &[],
        }
    }

    /// Single-bit flag for lock-free zero-allocation hook dispatch checks.
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::OnSessionStart => 1 << 0,
            Self::OnSessionEnd => 1 << 1,
            Self::OnPrompt => 1 << 2,
            Self::OnContextPack => 1 << 3,
            Self::OnRoute => 1 << 4,
            Self::OnChildStart => 1 << 5,
            Self::OnChildDone => 1 << 6,
            Self::OnToolCall => 1 << 7,
            Self::OnEdit => 1 << 8,
            Self::OnVerify => 1 << 9,
            Self::OnVerifyFail => 1 << 10,
            Self::OnApproval => 1 << 11,
            Self::OnCompact => 1 << 12,
            Self::OnAssistant => 1 << 13,
            Self::OnResponse => 1 << 14,
            Self::OnMemoryPressure => 1 << 15,
            Self::OnServerStart => 1 << 16,
            Self::OnPrefix => 1 << 17,
        }
    }
}

/// Explicit host capability permissions granted to sandboxed Lua extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Read files inside the workspace root.
    FsRead,
    /// Write files inside the workspace root via patch verification.
    FsWrite,
    /// Spawn bounded verification or custom commands.
    Shell,
    /// Perform outbound HTTP/MCP network requests.
    Net,
    /// Interact with the active IDE bridge (`wisp-ide`).
    IdeRpc,
    /// Invoke configured local inference backends and child lifelines (`wisp.infer`, `wisp.child`).
    Infer,
}

impl Capability {
    /// Every capability.
    pub const ALL: [Self; 6] = [
        Self::FsRead,
        Self::FsWrite,
        Self::Shell,
        Self::Net,
        Self::IdeRpc,
        Self::Infer,
    ];

    /// Name used in `lua.capabilities`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FsRead => "fs_read",
            Self::FsWrite => "fs_write",
            Self::Shell => "shell",
            Self::Net => "net",
            Self::IdeRpc => "ide_rpc",
            Self::Infer => "infer",
        }
    }

    /// Parse a capability name as written in `lua.capabilities` or `WISP_LUA_CAPS`
    /// (`fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `infer`).
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        Self::ALL
            .into_iter()
            .find(|cap| cap.as_str().eq_ignore_ascii_case(raw))
    }
}

/// Immutable permission set enforced by the LuaJIT runtime sandbox.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilitySet {
    granted: BTreeSet<Capability>,
}

impl CapabilitySet {
    /// Create a capability set containing the specified permissions.
    #[must_use]
    pub fn from_iter_caps(caps: impl IntoIterator<Item = Capability>) -> Self {
        Self {
            granted: caps.into_iter().collect(),
        }
    }

    /// Return `true` if `cap` is explicitly allowed.
    #[must_use]
    pub fn allows(&self, cap: Capability) -> bool {
        self.granted.contains(&cap)
    }

    /// This set plus `cap`.
    #[must_use]
    pub fn with(&self, cap: Capability) -> Self {
        let mut set = self.clone();
        set.granted.insert(cap);
        set
    }

    /// The set as a Lua table, `{ "fs_read", "infer" }`.
    #[must_use]
    pub fn to_lua_list(&self) -> String {
        let names: Vec<String> = self
            .granted
            .iter()
            .map(|cap| format!("\"{}\"", cap.as_str()))
            .collect();
        format!("{{ {} }}", names.join(", "))
    }

    /// Return the number of granted capabilities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.granted.len()
    }

    /// Return `true` when zero host capabilities are granted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.granted.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_names_parse_and_others_do_not() {
        for (raw, cap) in [
            ("fs_read", Capability::FsRead),
            (" FS_Write ", Capability::FsWrite),
            ("shell", Capability::Shell),
            ("net", Capability::Net),
            ("ide_rpc", Capability::IdeRpc),
            ("infer", Capability::Infer),
        ] {
            assert_eq!(Capability::from_name(raw), Some(cap), "{raw}");
        }
        for raw in ["root", "read", "ide"] {
            assert_eq!(Capability::from_name(raw), None, "{raw}");
        }
    }

    #[test]
    fn every_hook_has_its_own_bit_and_round_trips_its_name() {
        let mut mask = 0u32;
        for ev in HookEvent::ALL {
            assert_eq!(mask & ev.bit(), 0, "{} shares a bit", ev.as_str());
            mask |= ev.bit();
            assert_eq!(HookEvent::from_name(ev.as_str()), Some(ev));
        }
    }
}
