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

/// Most changed lines shown in an approval preview.
const MAX_PREVIEW_LINES: usize = 200;
/// Unchanged lines shown around a change.
const CONTEXT_LINES: usize = 3;
/// Largest line comparison table (old lines times new lines): 8 MiB.
const MAX_DIFF_CELLS: usize = 2 * 1024 * 1024;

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

/// Render hunks as a compact unified-style diff for an approval prompt. A long one is cut, with
/// room for both the removed and the added lines.
#[must_use]
pub fn render_diff_preview(display_path: &str, hunks: &[DiffHunk]) -> String {
    render_diff(display_path, hunks, MAX_PREVIEW_LINES)
}

/// Render hunks as a unified-style diff with every changed line.
#[must_use]
pub fn render_full_diff(display_path: &str, hunks: &[DiffHunk]) -> String {
    render_diff(display_path, hunks, usize::MAX)
}

fn render_diff(display_path: &str, hunks: &[DiffHunk], max_changed: usize) -> String {
    let diffs: Vec<_> = hunks
        .iter()
        .map(|h| (h.start_line as usize, line_diff(&h.old_lines, &h.new_lines)))
        .collect();
    let count = |tag: char| {
        diffs
            .iter()
            .flat_map(|(_, ops)| ops)
            .filter(|(t, _)| *t == tag)
            .count()
    };
    let (removed, added) = (count('-'), count('+'));
    let mut out = format!("--- {display_path}\n+++ {display_path}\n");
    if removed + added == 0 {
        out.push_str("[no line changes: at most line endings or the final newline differ]\n");
        return out;
    }
    // Each side gets half, plus what the other one does not need.
    let half = max_changed / 2;
    let mut removed_left = removed.min(half.max(max_changed.saturating_sub(added)));
    let mut added_left = added.min(max_changed - removed_left);
    let omitted = (removed - removed_left, added - added_left);

    for (start_line, ops) in &diffs {
        let (mut old_no, mut new_no) = (*start_line, *start_line);
        let mut i = 0;
        while let Some(first) = ops[i..].iter().position(|(t, _)| *t != ' ') {
            // A group runs until the next change is too far away to share context lines.
            let change = i + first;
            let from = change.saturating_sub(CONTEXT_LINES).max(i);
            let mut last = change;
            for (j, (tag, _)) in ops.iter().enumerate().skip(change) {
                if *tag != ' ' {
                    last = j;
                } else if j - last > 2 * CONTEXT_LINES {
                    break;
                }
            }
            let to = (last + 1 + CONTEXT_LINES).min(ops.len());
            old_no += from - i;
            new_no += from - i;
            let group = &ops[from..to];
            let old_len = group.iter().filter(|(t, _)| *t != '+').count();
            let new_len = group.iter().filter(|(t, _)| *t != '-').count();
            if removed_left + added_left > 0 {
                out.push_str(&format!("@@ -{old_no},{old_len} +{new_no},{new_len} @@\n"));
            }
            for (tag, line) in group {
                let show = match tag {
                    '-' => take_one(&mut removed_left),
                    '+' => take_one(&mut added_left),
                    _ => removed_left + added_left > 0 || omitted == (0, 0),
                };
                if show {
                    out.push(*tag);
                    out.push_str(line);
                    out.push('\n');
                }
            }
            old_no += old_len;
            new_no += new_len;
            i = to;
        }
    }
    if omitted != (0, 0) {
        out.push_str(&format!(
            "[... {} more diff lines: {} removed, {} added]\n",
            omitted.0 + omitted.1,
            omitted.0,
            omitted.1
        ));
    }
    out
}

fn take_one(left: &mut usize) -> bool {
    let any = *left > 0;
    *left = left.saturating_sub(1);
    any
}

/// Lines of `old` and `new` tagged `' '` (in both), `'-'` or `'+'`, in diff order. A part too big
/// to compare line by line is all removed, then all added.
fn line_diff<'a>(old: &'a [String], new: &'a [String]) -> Vec<(char, &'a str)> {
    let prefix = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    let suffix = old[prefix..]
        .iter()
        .rev()
        .zip(new[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let (a, b) = (
        &old[prefix..old.len() - suffix],
        &new[prefix..new.len() - suffix],
    );
    let mut ops: Vec<(char, &str)> = old[..prefix].iter().map(|l| (' ', l.as_str())).collect();
    let (mut i, mut j) = (0, 0);
    if a.len().saturating_mul(b.len()) <= MAX_DIFF_CELLS {
        // lcs[i * width + j]: length of the longest common subsequence of a[i..] and b[j..].
        let width = b.len() + 1;
        let mut lcs = vec![0u32; (a.len() + 1) * width];
        for i in (0..a.len()).rev() {
            for j in (0..b.len()).rev() {
                lcs[i * width + j] = if a[i] == b[j] {
                    lcs[(i + 1) * width + j + 1] + 1
                } else {
                    lcs[(i + 1) * width + j].max(lcs[i * width + j + 1])
                };
            }
        }
        while i < a.len() && j < b.len() {
            if a[i] == b[j] {
                ops.push((' ', a[i].as_str()));
                i += 1;
                j += 1;
            } else if lcs[(i + 1) * width + j] >= lcs[i * width + j + 1] {
                ops.push(('-', a[i].as_str()));
                i += 1;
            } else {
                ops.push(('+', b[j].as_str()));
                j += 1;
            }
        }
    }
    ops.extend(a[i..].iter().map(|l| ('-', l.as_str())));
    ops.extend(b[j..].iter().map(|l| ('+', l.as_str())));
    ops.extend(old[old.len() - suffix..].iter().map(|l| (' ', l.as_str())));
    ops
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
        assert!(out.contains("[... 50 more diff lines: 0 removed, 50 added]"));
    }

    fn hunk(old: Vec<String>, new: Vec<String>) -> DiffHunk {
        DiffHunk {
            file: "a".to_string(),
            start_line: 1,
            old_lines: old,
            new_lines: new,
            rationale: String::new(),
        }
    }

    #[test]
    fn a_rewrite_shows_what_changes_on_both_sides() {
        let old: Vec<String> = (1..=300).map(|i| format!("line {i}")).collect();
        let mut new = old.clone();
        new[9] = "changed".to_string();
        new.insert(200, "inserted".to_string());
        let out = render_diff_preview("a", &[hunk(old.clone(), new)]);
        assert_eq!(
            out,
            "--- a\n+++ a\n\
             @@ -7,7 +7,7 @@\n line 7\n line 8\n line 9\n-line 10\n+changed\n line 11\n line 12\n line 13\n\
             @@ -198,6 +198,7 @@\n line 198\n line 199\n line 200\n+inserted\n line 201\n line 202\n line 203\n"
        );

        // Nothing in common: a share of both, and the hook's version has everything.
        let new: Vec<String> = (1..=500).map(|i| format!("new {i}")).collect();
        let hunks = [hunk(old.clone(), new)];
        let out = render_diff_preview("a", &hunks);
        assert!(out.contains("-line 100\n+new 1\n"), "{out}");
        assert!(
            out.ends_with("+new 100\n[... 600 more diff lines: 200 removed, 400 added]\n"),
            "{out}"
        );
        let full = render_full_diff("a", &hunks);
        assert!(full.contains("-line 300\n+new 1\n") && full.ends_with("+new 500\n"));

        let same = render_diff_preview("a", &[hunk(old.clone(), old)]);
        assert!(same.contains("no line changes"), "{same}");
    }
}
