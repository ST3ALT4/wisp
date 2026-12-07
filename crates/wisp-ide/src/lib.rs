//! Editor-agnostic IDE bridge traits decoupling `wisp-core` from concrete editors.
//!
//! Built-in implementations start with `wisp-nvim` (`NvimRpcClient`), while future IDEs
//! (e.g., VS Code, Zed, Helix, Emacs) can implement [`IdeBridge`] without changing core
//! agent, tool, or verification logic.

use async_trait::async_trait;
use thiserror::Error;
use wisp_proto::{DiffHunk, EditorSnapshot, IdeCapabilities};

/// Boxed trait object for an active IDE bridge connection.
pub type DynIdeBridge = Box<dyn IdeBridge>;

/// Errors returned when communicating with a connected IDE adapter.
#[derive(Debug, Error)]
pub enum IdeError {
    /// Transport socket or pipe connection failed.
    #[error("IDE connection failed: {0}")]
    Connection(String),

    /// Malformed or unexpected IDE RPC payload.
    #[error("IDE protocol error: {0}")]
    Protocol(String),

    /// Connected IDE adapter does not support the requested capability.
    #[error("IDE capability unsupported: {0}")]
    Unsupported(String),
}

/// Abstract asynchronous interface implemented by IDE adapters (starting with `wisp-nvim`).
#[async_trait]
pub trait IdeBridge: Send + Sync {
    /// Identifier of the active IDE adapter (e.g., `"nvim"`).
    fn ide_name(&self) -> &str;

    /// Feature flags declared by this adapter.
    fn capabilities(&self) -> IdeCapabilities;

    /// Capture active buffer, cursor, selection, and LSP diagnostics from the IDE.
    async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError>;

    /// Propose hunk-level edits to the IDE; returns `true` when applied directly in the editor.
    async fn propose_diff(
        &mut self,
        file: &str,
        hunks: &[DiffHunk],
        auto_approve: bool,
    ) -> Result<bool, IdeError>;

    /// Prompt the IDE user interactively to approve an edit or command.
    async fn request_approval(
        &mut self,
        kind: &str,
        summary: &str,
        detail: &str,
    ) -> Result<bool, IdeError> {
        let _ = (kind, summary, detail);
        Ok(false)
    }

    /// Ask the IDE to reload modified files from disk (`:checktime` or workspace refresh).
    async fn reload_buffers(&mut self, files: &[String]) -> Result<(), IdeError> {
        let _ = files;
        Ok(())
    }
}

/// Passive headless IDE adapter reporting empty capabilities (useful for tests or CLI fallback).
#[derive(Debug, Clone, Default)]
pub struct NoopIdeBridge {
    name: String,
}

impl NoopIdeBridge {
    /// Create a passive bridge tagged with `name` (e.g., `"headless"`).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

#[async_trait]
impl IdeBridge for NoopIdeBridge {
    fn ide_name(&self) -> &str {
        if self.name.is_empty() {
            "none"
        } else {
            &self.name
        }
    }

    fn capabilities(&self) -> IdeCapabilities {
        IdeCapabilities::default()
    }

    async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
        Err(IdeError::Unsupported(
            "no active IDE bridge connected".to_string(),
        ))
    }

    async fn propose_diff(
        &mut self,
        _file: &str,
        _hunks: &[DiffHunk],
        _auto_approve: bool,
    ) -> Result<bool, IdeError> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn noop_ide_bridge_reports_empty_capabilities_and_safe_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut bridge: DynIdeBridge = Box::new(NoopIdeBridge::new("headless"));
        assert_eq!(bridge.ide_name(), "headless");
        assert!(!bridge.capabilities().diff_review);
        assert!(!bridge.propose_diff("src/lib.rs", &[], false).await?);
        assert!(!bridge.request_approval("shell", "test", "echo ok").await?);
        bridge.reload_buffers(&[]).await?;
        assert!(bridge.fetch_snapshot().await.is_err());
        Ok(())
    }
}
