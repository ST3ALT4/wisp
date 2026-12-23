//! Structured error type for `wisp-tools`.

use thiserror::Error;

/// Error returned by tool execution and context packing.
#[derive(Debug, Error)]
pub enum ToolError {
    /// Invalid tool configuration or arguments.
    #[error("configuration error: {0}")]
    Config(String),

    /// Tool call failed (reported to clients with the `inference_error` code).
    #[error("{0}")]
    Failed(String),

    /// A command ran into its time limit and was killed.
    #[error("command timed out after {secs}s and was killed; output so far:\n{output}")]
    TimedOut {
        /// The limit that was hit.
        secs: u64,
        /// What the command had printed by then.
        output: String,
    },

    /// JSON encoding/decoding error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem or process I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}
