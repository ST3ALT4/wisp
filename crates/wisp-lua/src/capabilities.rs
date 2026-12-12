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
    PrePrompt,
    /// Runs after context gathering to customize or trim context slices.
    OnContextPack,
    /// Runs before turn routing to customize `role`, `model`, `reasoning_effort`, or `sampling`.
    OnRoute,
    /// Runs right before a turn on a role whose model server wisp starts on demand.
    OnChildStart,
    /// Runs right after a child completes; can override `"free"`, `"keep"`, or `"idle_ttl"`.
    OnChildDone,
    /// Runs before executing any tool call; can approve, transform, or deny.
    PreToolCall,
    /// Runs after applying a verified file edit batch.
    PostEdit,
    /// Runs post-edit verification steps cleanly from Lua.
    OnVerify,
    /// Runs when a syntax/compiler/LSP check fails after an edit.
    OnVerifyFail,
    /// Runs before asking the user for interactive diff or command approval.
    OnApproval,
    /// Runs before history compaction; may return `{ summary = "..." }` to replace the digest.
    OnCompact,
    /// Runs after the advisor answers; may replace `advice`.
    OnAdvice,
    /// Runs after each model turn of the built-in loop, before its tool calls run; may return
    /// `{ tool_calls = {...}, text = "..." }` (e.g. parse tool calls written as plain text).
    OnResponse,
}

impl HookEvent {
    /// Canonical snake_case event name used in `wisp.on(name, fn)` and JSON frames.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnSessionStart => "on_session_start",
            Self::OnSessionEnd => "on_session_end",
            Self::PrePrompt => "pre_prompt",
            Self::OnContextPack => "on_context_pack",
            Self::OnRoute => "on_route",
            Self::OnChildStart => "on_child_start",
            Self::OnChildDone => "on_child_done",
            Self::PreToolCall => "pre_tool_call",
            Self::PostEdit => "post_edit",
            Self::OnVerify => "on_verify",
            Self::OnVerifyFail => "on_verify_fail",
            Self::OnApproval => "on_approval",
            Self::OnCompact => "on_compact",
            Self::OnAdvice => "on_advice",
            Self::OnResponse => "on_response",
        }
    }

    /// Parse a canonical snake_case event name into [`HookEvent`].
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "on_session_start" => Some(Self::OnSessionStart),
            "on_session_end" => Some(Self::OnSessionEnd),
            "pre_prompt" => Some(Self::PrePrompt),
            "on_context_pack" => Some(Self::OnContextPack),
            "on_route" => Some(Self::OnRoute),
            "on_child_start" => Some(Self::OnChildStart),
            "on_child_done" => Some(Self::OnChildDone),
            "pre_tool_call" => Some(Self::PreToolCall),
            "post_edit" => Some(Self::PostEdit),
            "on_verify" => Some(Self::OnVerify),
            "on_verify_fail" => Some(Self::OnVerifyFail),
            "on_approval" => Some(Self::OnApproval),
            "on_compact" => Some(Self::OnCompact),
            // `on_assistant` is the current name; `on_advice` the older one.
            "on_assistant" | "on_advice" => Some(Self::OnAdvice),
            "on_response" => Some(Self::OnResponse),
            _ => None,
        }
    }

    /// Single-bit flag for lock-free zero-allocation hook dispatch checks.
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::OnSessionStart => 1 << 0,
            Self::OnSessionEnd => 1 << 1,
            Self::PrePrompt => 1 << 2,
            Self::OnContextPack => 1 << 3,
            Self::OnRoute => 1 << 4,
            Self::OnChildStart => 1 << 5,
            Self::OnChildDone => 1 << 6,
            Self::PreToolCall => 1 << 7,
            Self::PostEdit => 1 << 8,
            Self::OnVerify => 1 << 9,
            Self::OnVerifyFail => 1 << 10,
            Self::OnApproval => 1 << 11,
            Self::OnCompact => 1 << 12,
            Self::OnAdvice => 1 << 15,
            Self::OnResponse => 1 << 16,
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
    /// Parse a capability name as written in `sandbox.capabilities` or `WISP_LUA_CAPS`
    /// (`fs_read`/`read`, `fs_write`/`write`, `shell`, `net`, `ide_rpc`/`ide`, `infer`).
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fs_read" | "read" => Some(Self::FsRead),
            "fs_write" | "write" => Some(Self::FsWrite),
            "shell" => Some(Self::Shell),
            "net" => Some(Self::Net),
            "ide_rpc" | "ide" => Some(Self::IdeRpc),
            "infer" => Some(Self::Infer),
            _ => None,
        }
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
    fn capability_names_and_aliases_parse() {
        for (raw, cap) in [
            ("fs_read", Capability::FsRead),
            ("read", Capability::FsRead),
            (" Write ", Capability::FsWrite),
            ("shell", Capability::Shell),
            ("net", Capability::Net),
            ("ide", Capability::IdeRpc),
            ("ide_rpc", Capability::IdeRpc),
            ("infer", Capability::Infer),
        ] {
            assert_eq!(Capability::from_name(raw), Some(cap), "{raw}");
        }
        assert_eq!(Capability::from_name("root"), None);
    }
}
