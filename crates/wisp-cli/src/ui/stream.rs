//! Minimal stderr rendering for streamed `ask` / `run` events.
//!
//! Rust prints only what a user needs to follow a run (tool calls, edits, assistant consults). Everything
//! else (telemetry, routing, child workers) is rendered by Lua hooks via `wisp.notify`.

use wisp_proto::AgentEvent;

use super::layout::truncate_display;
use super::{UiContext, style_muted, style_ok, style_title, style_warn, visible};

impl UiContext {
    /// Format a non-token streamed event for stderr, or `None` if it is not shown by default.
    #[must_use]
    pub fn format_stderr_event(&self, ev: &AgentEvent) -> Option<String> {
        let g = self.glyphs();
        let max_w = self.layout_width();
        match ev {
            // The assistant gets its own line (below); a consult or a task can take a while.
            AgentEvent::ToolCallObserved { name, .. }
                if matches!(name.as_str(), "ask_assistant" | "delegate") =>
            {
                None
            }
            AgentEvent::AssistantStarted {
                works_as,
                trigger,
                model,
                ..
            } => {
                let why = match trigger.as_str() {
                    "stuck" => "stuck",
                    "delegate" => "task",
                    _ => "asked",
                };
                let line = truncate_display(
                    &format!(
                        "{} assistant ({works_as}, {why}) {} {model}",
                        g.arrow, g.bullet
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_warn(), &line))
            }
            AgentEvent::ToolCallObserved { name, .. } => {
                let line =
                    truncate_display(&format!("{} {}", g.arrow, visible(name)), max_w, g.ellipsis);
                Some(self.style(true, style_title(), &line))
            }
            AgentEvent::EditProposed { file, applied, .. } => {
                let (state, st) = if *applied {
                    ("edited", style_ok())
                } else {
                    ("proposed edit", style_warn())
                };
                let line =
                    truncate_display(&format!("  {state} {}", visible(file)), max_w, g.ellipsis);
                Some(self.style(true, st, &line))
            }
            // One muted line so it is clear which project rules the model was given.
            AgentEvent::InstructionsLoaded {
                files, truncated, ..
            } => {
                let cut = if *truncated { " (truncated)" } else { "" };
                let line = truncate_display(
                    &format!("  instructions {}{cut}", visible(&files.join(", "))),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::ContextCompacted {
                before_tokens,
                after_tokens,
                dropped_turns,
                summarizer,
                lua_summary,
                ..
            } if *dropped_turns > 0 => {
                let by = summarizer
                    .clone()
                    .unwrap_or_else(|| if *lua_summary { "lua" } else { "digest" }.to_string());
                let line = truncate_display(
                    &format!(
                        "  compacted {dropped_turns} messages (~{before_tokens} -> ~{after_tokens} tokens, {by})"
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::Notice { text, .. } => Some(text.clone()),
            _ => None,
        }
    }
}
