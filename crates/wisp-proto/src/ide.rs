//! Editor-agnostic diagnostics, selections, snapshots, and diff hunk DTOs.

use serde::{Deserialize, Serialize};

/// LSP or editor diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditorDiagnosticSeverity {
    /// Compiler or static analysis error.
    #[default]
    Error,
    /// Compiler or linter warning.
    Warn,
    /// Informational diagnostic.
    Info,
    /// Style or optimization hint.
    Hint,
}

/// Single diagnostic reported by an editor or LSP bridge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditorDiagnostic {
    /// Workspace-relative or absolute file path.
    pub file: String,
    /// 1-based start line number.
    pub line: u32,
    /// 1-based start column number.
    pub col: u32,
    /// Diagnostic severity level.
    pub severity: EditorDiagnosticSeverity,
    /// Concise diagnostic message.
    pub message: String,
    /// Diagnostic source (e.g., `rust-analyzer`, `lua_ls`).
    pub source: Option<String>,
}

/// 1-based visual or range selection inside an editor buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditorSelection {
    /// Start line (1-based).
    pub start_line: u32,
    /// Start column (1-based).
    pub start_col: u32,
    /// End line (1-based).
    pub end_line: u32,
    /// End column (1-based).
    pub end_col: u32,
}

/// Capabilities supported by a connected IDE adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IdeCapabilities {
    /// Adapter can review and apply hunk-level diffs inside open buffers.
    pub diff_review: bool,
    /// Adapter can prompt the user interactively for diff or shell approvals.
    pub approval_prompt: bool,
    /// Adapter can provide live LSP/editor diagnostics.
    pub diagnostics: bool,
    /// Adapter can reload open buffers after on-disk edits.
    pub buffer_reload: bool,
    /// Adapter wants coarse run-progress `event` notifications (statusline, notifications).
    #[serde(default)]
    pub events: bool,
}

/// Editor-agnostic context snapshot extracted from the connected IDE.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EditorSnapshot {
    /// Connected IDE adapter name (e.g., `lsp`, `vscode`, `zed`).
    pub ide_name: String,
    /// Editor workspace directory.
    pub cwd: String,
    /// Active buffer path, if attached to a file.
    pub active_file: Option<String>,
    /// Language/filetype identifier (e.g., `rust`, `lua`).
    pub language_id: Option<String>,
    /// Current 1-based cursor line.
    pub cursor_line: u32,
    /// Current 1-based cursor column, if known.
    #[serde(default)]
    pub cursor_col: Option<u32>,
    /// Active visual selection range, if any.
    pub selection: Option<EditorSelection>,
    /// Selected text snippet when a visual selection is active.
    pub selected_text: Option<String>,
    /// Relevant LSP diagnostics scoped near the cursor or active file.
    #[serde(default)]
    pub diagnostics: Vec<EditorDiagnostic>,
}

/// Hunk-level edit proposal sent to an IDE adapter for review/application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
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
