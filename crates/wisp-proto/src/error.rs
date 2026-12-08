//! Error types for protocol validation and serialization.

use thiserror::Error;

/// Errors returned when parsing or validating protocol payloads.
#[derive(Debug, Error)]
pub enum ProtoError {
    /// Failed to serialize or deserialize JSON wire data.
    #[error("json protocol error: {0}")]
    Json(#[from] serde_json::Error),

    /// Protocol version mismatch between client and daemon.
    #[error("protocol version mismatch: expected {expected}, got {found}")]
    VersionMismatch {
        /// Expected protocol version.
        expected: u32,
        /// Received protocol version.
        found: u32,
    },
}
