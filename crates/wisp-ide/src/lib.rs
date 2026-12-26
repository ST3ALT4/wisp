//! Editor-agnostic IDE bridge traits decoupling `wisp-core` from concrete editors.
//!
//! External IDEs (e.g., Neovim, VS Code, Zed, Helix, Emacs) can implement [`IdeBridge`]
//! to expose buffer snapshots, diff review, interactive approvals, and IDE LSP queries
//! without changing core agent, tool, or verification logic.

pub mod socket;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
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

    /// The editor understood the request and answered that it will not do it, and why.
    #[error("{0}")]
    Refused(String),

    /// Connected IDE adapter does not support the requested capability.
    #[error("IDE capability unsupported: {0}")]
    Unsupported(String),
}

/// Supported compact LSP query operations routed through the connected IDE's LSP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LspQueryKind {
    /// Return bounded workspace or file diagnostics.
    Diagnostics,
    /// Resolve symbol definition locations.
    Definition,
    /// Find symbol reference locations.
    References,
    /// Fetch hover type/doc summary at a cursor position.
    Hover,
    /// List document symbols in a file.
    Symbols,
}

/// Compact LSP query request routed through [`IdeBridge::lsp_query`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspQuery {
    /// Query kind.
    pub action: LspQueryKind,
    /// Optional workspace-relative or absolute file path.
    pub path: Option<String>,
    /// Optional 1-based line number.
    pub line: Option<u32>,
    /// Optional 1-based column number.
    pub col: Option<u32>,
    /// Maximum results to return.
    pub max_results: usize,
}

/// The user's decision on a proposed diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiffDecision {
    /// The change was written (by the editor).
    pub applied: bool,
    /// The user modified the proposal before accepting it.
    pub edited: bool,
}

/// Abstract asynchronous interface implemented by IDE adapters.
#[async_trait]
pub trait IdeBridge: Send + Sync {
    /// Identifier of the active IDE adapter (e.g., `"vscode"`, `"zed"`, `"nvim"`).
    fn ide_name(&self) -> &str;

    /// Feature flags declared by this adapter.
    fn capabilities(&self) -> IdeCapabilities;

    /// Capture active buffer, cursor, selection, and LSP diagnostics from the IDE.
    async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError>;

    /// Propose hunk-level edits; the editor applies them itself when accepted.
    async fn propose_diff(
        &mut self,
        file: &str,
        hunks: &[DiffHunk],
        auto_approve: bool,
    ) -> Result<DiffDecision, IdeError>;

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

    /// Send a coarse run-progress event (only when the adapter declared `events`).
    async fn notify_event(&mut self, event: &serde_json::Value) -> Result<(), IdeError> {
        let _ = event;
        Ok(())
    }

    /// Query the connected IDE's LSP (`diagnostics`, `definition`, `references`, `hover`, `symbols`).
    async fn lsp_query(&mut self, query: &LspQuery) -> Result<String, IdeError> {
        let _ = query;
        Err(IdeError::Unsupported(
            "LSP queries not supported by this IDE bridge".to_string(),
        ))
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
    ) -> Result<DiffDecision, IdeError> {
        Ok(DiffDecision::default())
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
        assert!(!bridge.propose_diff("src/lib.rs", &[], false).await?.applied);
        assert!(!bridge.request_approval("shell", "test", "echo ok").await?);
        bridge.reload_buffers(&[]).await?;
        assert!(bridge.fetch_snapshot().await.is_err());
        Ok(())
    }
}
