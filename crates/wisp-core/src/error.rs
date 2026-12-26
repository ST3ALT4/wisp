//! Structured error types for `wisp-core`.

use thiserror::Error;
use wisp_ide::IdeError;
use wisp_lua::LuaRuntimeError;

/// Unified error type returned by `wisp-core` subsystems.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Invalid configuration or runtime environment.
    #[error("configuration error: {0}")]
    Config(String),

    /// Inference backend error or malformed stream frame.
    #[error("inference error: {0}")]
    Inference(String),

    /// No usable models were found on the configured backend.
    #[error("no local models available; pull or start a model in your inference backend")]
    NoModelsAvailable,

    /// HTTP or local socket transport failure communicating with a local backend.
    #[error("backend transport error: {0}")]
    Http(String),

    /// JSON encoding/decoding error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem or socket I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// Daemon socket could not be reached or started.
    #[error("daemon unavailable: {0}")]
    DaemonUnavailable(String),

    /// The models needed are in use by a run that will not end by itself.
    #[error("{0}")]
    Busy(String),

    /// An error the daemon already described in full.
    #[error("{0}")]
    Remote(String),

    /// Internal synchronization lock or bounded channel closed unexpectedly.
    #[error("internal channel or lock error: {0}")]
    Internal(String),

    /// Sandboxed Lua extension or custom harness error.
    #[error("lua extension error: {0}")]
    Lua(#[from] LuaRuntimeError),

    /// IDE RPC adapter error (`wisp-ide`).
    #[error("IDE adapter error: {0}")]
    Ide(#[from] IdeError),
}

impl CoreError {
    /// Return a stable machine-readable error code for RPC error frames.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config_error",
            Self::Inference(_) => "inference_error",
            Self::NoModelsAvailable => "no_models_available",
            Self::Http(_) => "backend_http_error",
            Self::Json(_) => "json_error",
            Self::Io(_) => "io_error",
            Self::DaemonUnavailable(_) => "daemon_unavailable",
            Self::Busy(_) => "busy",
            Self::Remote(_) => "remote_error",
            Self::Internal(_) => "internal_error",
            Self::Lua(_) => "lua_error",
            Self::Ide(_) => "ide_error",
        }
    }
}

impl From<wisp_config::ConfigError> for CoreError {
    fn from(err: wisp_config::ConfigError) -> Self {
        match err {
            wisp_config::ConfigError::Invalid(msg) => Self::Config(msg),
            wisp_config::ConfigError::Io(e) => Self::Io(e),
        }
    }
}

impl From<wisp_store::StoreError> for CoreError {
    fn from(err: wisp_store::StoreError) -> Self {
        match err {
            wisp_store::StoreError::Invalid(msg) => Self::Config(msg),
            wisp_store::StoreError::Internal(msg) => Self::Internal(msg),
            wisp_store::StoreError::Json(e) => Self::Json(e),
            wisp_store::StoreError::Io(e) => Self::Io(e),
        }
    }
}

impl From<wisp_inference::InferenceError> for CoreError {
    fn from(err: wisp_inference::InferenceError) -> Self {
        use wisp_inference::InferenceError as E;
        match err {
            E::Config(msg) => Self::Config(msg),
            E::Backend(msg) => Self::Inference(msg),
            E::Http(msg) => Self::Http(msg),
            E::Internal(msg) => Self::Internal(msg),
            E::Json(e) => Self::Json(e),
            E::Io(e) => Self::Io(e),
            E::ConfigResolve(e) => e.into(),
        }
    }
}

impl From<wisp_tools::ToolError> for CoreError {
    fn from(err: wisp_tools::ToolError) -> Self {
        use wisp_tools::ToolError as E;
        match err {
            E::Config(msg) => Self::Config(msg),
            E::Failed(msg) => Self::Inference(msg),
            e @ E::TimedOut { .. } => Self::Inference(e.to_string()),
            E::Json(e) => Self::Json(e),
            E::Io(e) => Self::Io(e),
        }
    }
}
