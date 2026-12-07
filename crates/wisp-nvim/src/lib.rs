//! Neovim RPC bridge data structures and Msgpack-RPC client for editor context extraction and diff review.

pub mod msgpack;
pub mod rpc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// LSP diagnostic severity aligned with Neovim's `vim.diagnostic.severity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    /// Compiler or static analysis error.
    Error,
    /// Compiler or linter warning.
    Warn,
    /// Informational diagnostic.
    Info,
    /// Style or optimization hint.
    Hint,
}

/// Single diagnostic extracted from Neovim's active LSP buffers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticItem {
    /// Workspace-relative or absolute file path.
    pub file: String,
    /// 1-based start line number.
    pub line: u32,
    /// 1-based start column number.
    pub col: u32,
    /// Diagnostic severity level.
    pub severity: DiagnosticSeverity,
    /// Concise diagnostic message.
    pub message: String,
    /// Diagnostic source (e.g., `rust-analyzer`, `lua_ls`).
    pub source: Option<String>,
}

/// 1-based visual or range selection inside a Neovim buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionRange {
    /// Start line (1-based).
    pub start_line: u32,
    /// Start column (1-based).
    pub start_col: u32,
    /// End line (1-based).
    pub end_line: u32,
    /// End column (1-based).
    pub end_col: u32,
}

/// Compact editor snapshot captured from Neovim without full-buffer duplication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvimContextSnapshot {
    /// Neovim working directory.
    pub cwd: String,
    /// Active buffer path, if attached to a file.
    pub active_file: Option<String>,
    /// Buffer filetype (e.g., `rust`, `lua`).
    pub filetype: Option<String>,
    /// Current 1-based cursor line.
    pub cursor_line: u32,
    /// Active visual selection range, if any.
    pub selection: Option<SelectionRange>,
    /// Selected text snippet when a visual selection is active.
    pub selected_text: Option<String>,
    /// Relevant LSP diagnostics scoped near the cursor or active file.
    pub diagnostics: Vec<DiagnosticItem>,
}

/// Hunk-level edit proposal streamed back to `wisp.nvim` for interactive `[y/n]` review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunkProposal {
    /// Target file path.
    pub file: String,
    /// 1-based starting line in the original file.
    pub start_line: u32,
    /// Original lines expected at the anchor.
    pub old_lines: Vec<String>,
    /// Replacement lines proposed by the agent.
    pub new_lines: Vec<String>,
    /// Short explanation shown in the diff header.
    pub rationale: String,
}

/// Errors emitted by the Neovim RPC bridge.
#[derive(Debug, Error)]
pub enum NvimBridgeError {
    /// Neovim RPC socket or pipe is unavailable.
    #[error("neovim RPC connection failed: {0}")]
    Connection(String),
    /// Malformed or unexpected Msgpack-RPC frame.
    #[error("neovim RPC protocol error: {0}")]
    Protocol(String),
}

impl From<NvimBridgeError> for wisp_ide::IdeError {
    fn from(value: NvimBridgeError) -> Self {
        match value {
            NvimBridgeError::Connection(msg) => Self::Connection(msg),
            NvimBridgeError::Protocol(msg) => Self::Protocol(msg),
        }
    }
}

impl From<DiagnosticSeverity> for wisp_proto::EditorDiagnosticSeverity {
    fn from(value: DiagnosticSeverity) -> Self {
        match value {
            DiagnosticSeverity::Error => Self::Error,
            DiagnosticSeverity::Warn => Self::Warn,
            DiagnosticSeverity::Info => Self::Info,
            DiagnosticSeverity::Hint => Self::Hint,
        }
    }
}

impl From<NvimContextSnapshot> for wisp_proto::EditorSnapshot {
    fn from(value: NvimContextSnapshot) -> Self {
        Self {
            ide_name: "nvim".to_string(),
            cwd: value.cwd,
            active_file: value.active_file,
            language_id: value.filetype,
            cursor_line: value.cursor_line,
            cursor_col: value.selection.map(|s| s.start_col),
            selection: value.selection.map(|s| wisp_proto::EditorSelection {
                start_line: s.start_line,
                start_col: s.start_col,
                end_line: s.end_line,
                end_col: s.end_col,
            }),
            selected_text: value.selected_text,
            diagnostics: value
                .diagnostics
                .into_iter()
                .map(|d| wisp_proto::EditorDiagnostic {
                    file: d.file,
                    line: d.line,
                    col: d.col,
                    severity: d.severity.into(),
                    message: d.message,
                    source: d.source,
                })
                .collect(),
        }
    }
}

impl From<&wisp_proto::DiffHunk> for DiffHunkProposal {
    fn from(value: &wisp_proto::DiffHunk) -> Self {
        Self {
            file: value.file.clone(),
            start_line: value.start_line,
            old_lines: value.old_lines.clone(),
            new_lines: value.new_lines.clone(),
            rationale: value.rationale.clone(),
        }
    }
}

impl From<&DiffHunkProposal> for wisp_proto::DiffHunk {
    fn from(value: &DiffHunkProposal) -> Self {
        Self {
            file: value.file.clone(),
            start_line: value.start_line,
            old_lines: value.old_lines.clone(),
            new_lines: value.new_lines.clone(),
            rationale: value.rationale.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_snapshot_and_hunk_roundtrip_json() -> Result<(), Box<dyn std::error::Error>> {
        let snap = NvimContextSnapshot {
            cwd: "/tmp/repo".to_string(),
            active_file: Some("src/main.rs".to_string()),
            filetype: Some("rust".to_string()),
            cursor_line: 42,
            selection: Some(SelectionRange {
                start_line: 40,
                start_col: 1,
                end_line: 45,
                end_col: 2,
            }),
            selected_text: Some("let x = foo()?;".to_string()),
            diagnostics: vec![DiagnosticItem {
                file: "src/main.rs".to_string(),
                line: 42,
                col: 9,
                severity: DiagnosticSeverity::Error,
                message: "cannot find function `foo`".to_string(),
                source: Some("rust-analyzer".to_string()),
            }],
        };
        let encoded = serde_json::to_string(&snap)?;
        let decoded: NvimContextSnapshot = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, snap);

        let hunk = DiffHunkProposal {
            file: "src/main.rs".to_string(),
            start_line: 42,
            old_lines: vec!["let x = foo()?;".to_string()],
            new_lines: vec!["let x = bar()?;".to_string()],
            rationale: "call renamed helper bar".to_string(),
        };
        let hunk_json = serde_json::to_string(&hunk)?;
        let decoded_hunk: DiffHunkProposal = serde_json::from_str(&hunk_json)?;
        assert_eq!(decoded_hunk, hunk);
        Ok(())
    }
}
