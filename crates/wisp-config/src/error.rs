//! Structured error type for `wisp-config`.

use thiserror::Error;

/// Error returned while resolving, validating or writing configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// Invalid configuration or runtime environment.
    #[error("configuration error: {0}")]
    Invalid(String),

    /// Filesystem I/O error while reading or writing config files.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}
