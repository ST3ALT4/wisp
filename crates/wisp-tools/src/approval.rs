//! Interactive approval of edits and shell commands when no IDE reviews them.
//!
//! The tool executor asks an [`Approver`] before writing a file or running a command whenever
//! `auto_approve` is off and no connected IDE handled the review. The daemon's implementation
//! forwards the request to the CLI over the RPC connection (see `daemon::approval`).

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use wisp_lua::HookEvent;
use wisp_lua::runtime::{LuaWorker, NoopSdkHandler};
use wisp_proto::DiffHunk;

/// Kind label for file edits (`edit_file`, `write_file`).
pub const APPROVAL_KIND_EDIT: &str = "edit";
/// Kind label for file edits inside `.git`, which are asked about whatever the rules say.
pub const APPROVAL_KIND_GIT: &str = "git";
/// Kind label for shell commands (`run_command`).
pub const APPROVAL_KIND_SHELL: &str = "shell";

/// Most diff lines shown in an approval preview.
const MAX_PREVIEW_LINES: usize = 200;

/// Decides whether the agent may perform an edit or command.
#[async_trait]
pub trait Approver: Send + Sync {
    /// Ask the user; `true` allows the action. `kind` is one of the `APPROVAL_KIND_*`
    /// labels, `summary` a one-line label, `detail` the full preview.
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

/// What a Lua `on_approval` handler decided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    /// Run the action without asking.
    Allow,
    /// Refuse the action; the string tells the model why.
    Deny(String),
}

/// Lua `on_approval` policy, consulted before any IDE or terminal prompt.
///
/// The handler gets `{ kind, summary, detail }` and returns `{ action = "allow" }`,
/// `{ action = "deny", reason = "..." }`, or nothing to ask the user as usual. An answer that is
/// neither refuses the action.
///
/// Never attach it to an executor that serves SDK calls from Lua: Lua is waiting for that call,
/// so asking it for a decision would deadlock.
#[derive(Clone)]
pub struct ApprovalHook(pub Arc<LuaWorker>);

impl fmt::Debug for ApprovalHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApprovalHook")
    }
}

impl ApprovalHook {
    /// Ask the Lua policy; `None` means "no opinion, ask the user as usual".
    pub async fn decide(&self, kind: &str, summary: &str, detail: &str) -> Option<HookDecision> {
        let payload = serde_json::json!({ "kind": kind, "summary": summary, "detail": detail });
        // Waits when another session keeps Lua busy: skipping the policy would let
        // `agent.auto_approve` run something it denies.
        match self
            .0
            .call_hook(HookEvent::OnApproval, payload, &NoopSdkHandler)
            .await
        {
            Ok(Some(v)) => parse_hook_decision(&v),
            Ok(None) => None,
            Err(e) => {
                // A policy that cannot answer must not let the action through.
                Some(HookDecision::Deny(format!(
                    "the on_approval hook failed: {e}"
                )))
            }
        }
    }
}

/// Interpret what an `on_approval` or `on_tool_call` hook returned (`None` = no opinion).
/// The Lua runtime rejects unclear answers already; one that gets here is refused too.
#[must_use]
pub fn parse_hook_decision(v: &Value) -> Option<HookDecision> {
    let text = |key: &str| v.get(key).and_then(Value::as_str);
    match text("action") {
        Some("allow") => Some(HookDecision::Allow),
        Some("deny") => {
            let reason = text("reason").unwrap_or("denied by a Lua hook");
            Some(HookDecision::Deny(reason.to_string()))
        }
        _ if v.is_null() || *v == serde_json::json!({}) || *v == serde_json::json!([]) => None,
        _ => Some(HookDecision::Deny(format!(
            "a Lua hook gave an unclear answer: {v}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_decisions_parse() {
        use serde_json::json;
        assert_eq!(
            parse_hook_decision(&json!({"action": "allow"})),
            Some(HookDecision::Allow)
        );
        for unclear in [json!("allow"), json!(true), json!({"action": "ask"})] {
            assert!(
                matches!(parse_hook_decision(&unclear), Some(HookDecision::Deny(_))),
                "{unclear}"
            );
        }
        assert_eq!(
            parse_hook_decision(&json!({"action": "deny", "reason": "nope"})),
            Some(HookDecision::Deny("nope".to_string()))
        );
        assert_eq!(parse_hook_decision(&json!({})), None);
        assert_eq!(parse_hook_decision(&json!(null)), None);
    }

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
