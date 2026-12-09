//! Minimal stderr rendering for streamed `ask` / `run` events.
//!
//! Rust prints only what a user needs to follow a run (tool calls, edits, advisor consults). Everything
//! else (telemetry, routing, child workers) is rendered by Lua hooks via `wisp.notify`.

use wisp_proto::AgentEvent;

use super::layout::truncate_display;
use super::{UiContext, style_ok, style_title, style_warn};

impl UiContext {
    /// Format a non-token streamed event for stderr, or `None` if it is not shown by default.
    #[must_use]
    pub fn format_stderr_event(&self, ev: &AgentEvent) -> Option<String> {
        let g = self.glyphs();
        let max_w = self.layout_width();
        match ev {
            // The advisor gets its own line (below); a consult can take a while.
            AgentEvent::ToolCallObserved { name, .. } if name == "ask_advisor" => None,
            AgentEvent::AdvisorStarted { trigger, model, .. } => {
                let why = if trigger == "stuck" { "stuck" } else { "asked" };
                let line = truncate_display(
                    &format!("{} advisor ({why}) {} {model}", g.arrow, g.bullet),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_warn(), &line))
            }
            AgentEvent::ToolCallObserved { name, .. } => {
                let line = truncate_display(&format!("{} {name}", g.arrow), max_w, g.ellipsis);
                Some(self.style(true, style_title(), &line))
            }
            AgentEvent::EditProposed { file, applied, .. } => {
                let (state, st) = if *applied {
                    ("edited", style_ok())
                } else {
                    ("proposed edit", style_warn())
                };
                let line = truncate_display(&format!("  {state} {file}"), max_w, g.ellipsis);
                Some(self.style(true, st, &line))
            }
            AgentEvent::Notice { text, .. } => Some(text.clone()),
            _ => None,
        }
    }
}
