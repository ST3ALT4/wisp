//! Structured error type for `wisp-tools`.

use thiserror::Error;

/// Error returned by tool execution and context packing.
#[derive(Debug, Error)]
pub enum ToolError {
    /// Invalid tool configuration or arguments.
    #[error("configuration error: {0}")]
    Config(String),

    /// Tool call failed (reported to clients with the `inference_error` code).
    #[error("inference error: {0}")]
    Failed(String),

    /// JSON encoding/decoding error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem or process I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}
