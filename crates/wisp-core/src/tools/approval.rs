//! Interactive approval of edits and shell commands when no IDE reviews them.
//!
//! The tool executor asks an [`Approver`] before writing a file or running a command whenever
//! `auto_approve` is off and no connected IDE handled the review. The daemon's implementation
//! forwards the request to the CLI over the RPC connection (see `daemon::approval`).

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use wisp_proto::DiffHunk;

/// Kind label for file edits (`edit_file`, `write_file`).
pub const APPROVAL_KIND_EDIT: &str = "edit";
/// Kind label for shell commands (`run_command`).
pub const APPROVAL_KIND_SHELL: &str = "shell";

/// Most diff lines shown in an approval preview.
const MAX_PREVIEW_LINES: usize = 200;

/// Decides whether the agent may perform an edit or command.
#[async_trait]
pub trait Approver: Send + Sync {
    /// Ask the user; `true` allows the action. `kind` is [`APPROVAL_KIND_EDIT`] or
    /// [`APPROVAL_KIND_SHELL`], `summary` a one-line label, `detail` the full preview.
    async fn approve(&self, kind: &str, summary: &str, detail: &str) -> bool;
}

/// Shared, cloneable handle to an [`Approver`].
#[derive(Clone)]
pub struct SharedApprover(pub Arc<dyn Approver>);

impl fmt::Debug for SharedApprover {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedApprover")
    }
}

/// Render hunks as a compact unified-style diff for an approval prompt.
#[must_use]
pub fn render_diff_preview(display_path: &str, hunks: &[DiffHunk]) -> String {
    let mut out = format!("--- {display_path}\n+++ {display_path}\n");
    let mut lines = 0usize;
    let mut omitted = 0usize;
    for h in hunks {
        let header = format!(
            "@@ -{},{} +{},{} @@\n",
            h.start_line,
            h.old_lines.len(),
            h.start_line,
            h.new_lines.len()
        );
        let body = h
            .old_lines
            .iter()
            .map(|l| format!("-{l}\n"))
            .chain(h.new_lines.iter().map(|l| format!("+{l}\n")));
        if lines < MAX_PREVIEW_LINES {
            out.push_str(&header);
        }
        for line in body {
            if lines < MAX_PREVIEW_LINES {
                out.push_str(&line);
                lines += 1;
            } else {
                omitted += 1;
            }
        }
    }
    if omitted > 0 {
        out.push_str(&format!("[... {omitted} more diff lines]\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_preview_is_unified_style_and_capped() {
        let hunk = DiffHunk {
            file: "a.rs".to_string(),
            start_line: 3,
            old_lines: vec!["old".to_string()],
            new_lines: vec!["new".to_string()],
            rationale: String::new(),
        };
        let out = render_diff_preview("a.rs", &[hunk]);
        assert!(out.contains("@@ -3,1 +3,1 @@\n-old\n+new\n"));

        let big = DiffHunk {
            file: "b.rs".to_string(),
            start_line: 1,
            old_lines: Vec::new(),
            new_lines: (0..250).map(|i| i.to_string()).collect(),
            rationale: String::new(),
        };
        let out = render_diff_preview("b.rs", &[big]);
        assert!(out.contains("[... 50 more diff lines]"));
    }
}
