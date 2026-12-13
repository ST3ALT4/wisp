//! Structured error type for `wisp-store`.

use thiserror::Error;

/// Error returned by the session store and edit journal.
#[derive(Debug, Error)]
pub enum StoreError {
    /// Invalid store location or on-disk layout.
    #[error("configuration error: {0}")]
    Invalid(String),

    /// Store lock poisoned or record malformed.
    #[error("internal channel or lock error: {0}")]
    Internal(String),

    /// JSON encoding/decoding error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}
