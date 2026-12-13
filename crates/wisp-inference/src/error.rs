//! Structured error type for `wisp-inference`.

use thiserror::Error;
use wisp_proto::ProtoError;

/// Error returned by inference providers and the managed backend lifecycle.
#[derive(Debug, Error)]
pub enum InferenceError {
    /// Invalid backend configuration or runtime environment.
    #[error("configuration error: {0}")]
    Config(String),

    /// Inference backend error or malformed stream frame.
    #[error("inference error: {0}")]
    Backend(String),

    /// HTTP or local socket transport failure communicating with a local backend.
    #[error("backend transport error: {0}")]
    Http(String),

    /// Internal synchronization lock or bounded channel closed unexpectedly.
    #[error("internal channel or lock error: {0}")]
    Internal(String),

    /// Wire protocol serialization or framing error.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtoError),

    /// JSON encoding/decoding error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem or socket I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// Configuration could not be resolved.
    #[error(transparent)]
    ConfigResolve(#[from] wisp_config::ConfigError),
}
