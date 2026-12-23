//! Terminal approval prompt for edits and shell commands (no IDE attached).

use wisp_proto::ApprovalDecision;

use super::layout::truncate_display;
use super::{UiContext, style_err, style_muted, style_ok, style_title, style_warn};

impl UiContext {
    /// Render the approval block shown on stderr before asking: a header, then a colored diff
    /// (edits) or the command (shell), then the question.
    #[must_use]
    pub fn format_approval(&self, kind: &str, summary: &str, detail: &str) -> String {
        let g = self.glyphs();
        let max_w = self.layout_width();
        let mut out = String::new();
        let header = match kind {
            "shell" => format!("{} run command?", g.arrow),
            "git" => format!("{} change git's own files? {summary}", g.arrow),
            _ => format!("{} apply edit? {summary}", g.arrow),
        };
        out.push_str(&self.style(
            true,
            style_title(),
            &truncate_display(&header, max_w, g.ellipsis),
        ));
        out.push('\n');
        if kind == "shell" {
            out.push_str(&self.style(true, style_warn(), &format!("  $ {detail}")));
            out.push('\n');
        } else {
            for line in detail.lines() {
                let style = if line.starts_with("+++") || line.starts_with("---") {
                    style_muted()
                } else if line.starts_with('+') {
                    style_ok()
                } else if line.starts_with('-') {
                    style_err()
                } else {
                    style_muted()
                };
                out.push_str(&self.style(true, style, &format!("  {line}")));
                out.push('\n');
            }
        }
        let what = approval_noun(kind);
        out.push_str(&format!("  [y]es  [n]o  [a]lways allow {what} this run > "));
        out
    }
}

/// What "always" allows for an approval of this `kind`.
#[must_use]
pub fn approval_noun(kind: &str) -> &'static str {
    match kind {
        "shell" => "commands",
        "git" => "edits inside .git",
        _ => "edits",
    }
}

/// Map a typed answer to a decision; anything unrecognized (or empty) denies.
#[must_use]
pub fn parse_approval_answer(answer: &str) -> ApprovalDecision {
    match answer.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => ApprovalDecision::Allow,
        "a" | "always" => ApprovalDecision::AllowAlways,
        _ => ApprovalDecision::Deny,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_map_to_decisions_and_default_to_deny() {
        assert_eq!(parse_approval_answer("y\n"), ApprovalDecision::Allow);
        assert_eq!(parse_approval_answer(" YES "), ApprovalDecision::Allow);
        assert_eq!(parse_approval_answer("a"), ApprovalDecision::AllowAlways);
        assert_eq!(parse_approval_answer(""), ApprovalDecision::Deny);
        assert_eq!(parse_approval_answer("sure"), ApprovalDecision::Deny);
    }
}
