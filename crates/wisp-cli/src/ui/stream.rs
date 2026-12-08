//! Streaming stderr event formatting and telemetry footer rendering for `ask` / `run`.

use wisp_proto::{AgentEvent, InferenceStats};

use super::layout::{format_u64, truncate_display, wrap_plain};
use super::{UiContext, style_muted, style_ok, style_title, style_warn};

impl UiContext {
    /// Format a non-token streaming `AgentEvent` line for stderr, bounded to terminal width.
    #[must_use]
    pub fn format_stderr_event(&self, ev: &AgentEvent) -> Option<String> {
        let g = self.glyphs();
        let max_w = self.layout_width();
        match ev {
            AgentEvent::Delegated {
                role,
                model,
                reasoning,
                reason,
                ..
            } => {
                let body = format!(
                    "{role} {} {model} (reasoning={reasoning}) {reason}",
                    g.bullet
                );
                let line =
                    truncate_display(&format!("{} route  {body}", g.arrow), max_w, g.ellipsis);
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::ToolCallObserved { name, .. } => {
                let line =
                    truncate_display(&format!("{} tool   {name}", g.arrow), max_w, g.ellipsis);
                Some(format!("\n{}", self.style(true, style_title(), &line)))
            }
            AgentEvent::EditProposed {
                file,
                hunks,
                applied,
                ..
            } => {
                let state = if *applied { "applied" } else { "proposed" };
                let plain = truncate_display(
                    &format!("  edit   {file} ({hunks} hunks, {state})"),
                    max_w,
                    g.ellipsis,
                );
                let st = if *applied { style_ok() } else { style_warn() };
                Some(self.style(true, st, &plain))
            }
            AgentEvent::ToolResult {
                name,
                truncated,
                summary,
                ..
            } => {
                let tr = if *truncated { " (sliced)" } else { "" };
                let line = truncate_display(
                    &format!("  result {name}{tr} {} {summary}", g.bullet),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::ContextCompacted {
                before_tokens,
                after_tokens,
                dropped_turns,
                delegated_to_fast,
                ..
            } => {
                let via = if *delegated_to_fast { "fast" } else { "digest" };
                let line = truncate_display(
                    &format!(
                        "  compact {dropped_turns} turns via {via} {} {before_tokens} -> {after_tokens} tok",
                        g.bullet
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::MemoryPressure {
                available_ram_mib,
                action_taken,
                ..
            } => {
                let line = truncate_display(
                    &format!(
                        "  ! mem  {} MiB free {} {action_taken}",
                        format_u64(*available_ram_mib),
                        g.arrow
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_warn(), &line))
            }
            AgentEvent::ChildSpawned {
                child_id,
                model,
                managed_pid,
                ..
            } => {
                let pid_str = managed_pid.map_or_else(|| "-".to_string(), |p| p.to_string());
                let line = truncate_display(
                    &format!(
                        "  +child {child_id} {} {model} {} pid={pid_str}",
                        g.bullet, g.bullet
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::ChildWaiting {
                child_id,
                model,
                lifeline,
                ..
            } => {
                let line = truncate_display(
                    &format!(
                        "  ~child {child_id} {} {model} {} {lifeline}",
                        g.bullet, g.bullet
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            AgentEvent::ChildReleased {
                child_id,
                model,
                reason,
                ..
            } => {
                let line = truncate_display(
                    &format!(
                        "  -child {child_id} {} {model} {} {reason}",
                        g.bullet, g.bullet
                    ),
                    max_w,
                    g.ellipsis,
                );
                Some(self.style(true, style_muted(), &line))
            }
            _ => None,
        }
    }

    /// Format the closing divider and telemetry summary for `ask` / `run` on stderr.
    #[must_use]
    pub fn format_stats_footer(
        &self,
        stats: &InferenceStats,
        steps: Option<u32>,
        threads: usize,
        num_ctx: u32,
    ) -> String {
        let g = self.glyphs();
        let max_w = self.layout_width();
        let rule: String = std::iter::repeat_n(g.rule, max_w.min(72)).collect();
        let cache_str = stats
            .cache_hit_tokens
            .map_or_else(|| "-".to_string(), |c| format!("{c}"));
        let mut parts = vec![stats.model.clone()];
        if let Some(st) = steps {
            parts.push(format!("{st} steps"));
        }
        parts.push(format!("{threads}t"));
        parts.push(format!("ctx {}", format_u64(u64::from(num_ctx))));
        parts.push(format!("ttft {}ms", stats.ttft_ms));
        parts.push(format!("{:.1} tok/s", stats.decode_tok_per_sec()));
        parts.push(format!(
            "prompt {} ({}ms, cache {})",
            stats.prompt_tokens, stats.prompt_eval_ms, cache_str
        ));

        let joined = parts.join(&format!(" {} ", g.bullet));
        let wrapped = wrap_plain(&joined, max_w);
        let mut out = vec![self.style(true, style_muted(), &rule)];
        for line in wrapped {
            out.push(self.style(true, style_muted(), &line));
        }
        out.join("\n")
    }
}
