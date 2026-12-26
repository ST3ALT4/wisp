//! Error types produced by sandboxed Lua extension loading and execution.

use thiserror::Error;

use crate::capabilities::Capability;

/// Errors produced when loading or enforcing sandboxed Lua extensions.
#[derive(Debug, Error)]
pub enum LuaRuntimeError {
    /// A hook or tool attempted to use an ungranted host capability.
    #[error(
        "{what} needs the \"{}\" capability; allow it in your own init.lua: wisp.setup({{ lua = {{ capabilities = {list} }} }})",
        .needed.as_str()
    )]
    PermissionDenied {
        /// What was refused.
        what: String,
        /// The missing capability.
        needed: Capability,
        /// `lua.capabilities` that would allow it: what is granted now, plus all it needs.
        list: String,
    },

    /// Workspace Lua script has not been explicitly trusted by the user.
    #[error("untrusted workspace script at {0} (run `wisp trust {0}` to allow)")]
    UntrustedWorkspaceScript(String),

    /// I/O failure communicating with the Lua worker or reading scripts.
    #[error("lua I/O error: {0}")]
    Io(String),

    /// Script execution or protocol error inside the Lua worker.
    #[error("lua runtime error: {0}")]
    Runtime(String),
}
