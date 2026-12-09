//! Unified human-readable view renderers across all `wisp` CLI commands.

use wisp_core::config::WispConfig;
use wisp_proto::{DoctorReport, SessionSummary};

use super::layout::{
    KvRow, TableCell, TableCol, TableRowSpec, format_u64, push_kv_block, render_table_or_cards,
    section_banner, status_lines, wrap_plain,
};
use super::{UiContext, style_err, style_muted, style_ok, style_title, style_warn};
use crate::output::{ConfigBackendView, ConfigShowReport, StatusReport, StatusTone};

/// Muted hint pointing at the full machine-readable view.
const JSON_HINT: &str = "full detail: add --json";

impl UiContext {
    /// Render a single status line (dot + text).
    #[must_use]
    pub fn render_line(&self, tone: StatusTone, text: &str) -> String {
        status_lines(self, tone, text).join("\n")
    }

    /// Render a status line followed by aligned key/value rows.
    #[must_use]
    pub fn render_action_block(
        &self,
        tone: StatusTone,
        headline: &str,
        rows: &[(&str, String)],
    ) -> String {
        let mut lines = status_lines(self, tone, headline);
        let kv_rows: Vec<KvRow<'_>> = rows
            .iter()
            .map(|(k, v)| KvRow::plain(k, v.as_str()))
            .collect();
        push_kv_block(self, &mut lines, &kv_rows);
        lines.join("\n")
    }

    /// Render `wisp doctor`: host, backend, and selected models in three rows.
    #[must_use]
    pub fn render_doctor(&self, config: &WispConfig, report: &DoctorReport) -> String {
        let g = self.glyphs();
        let h = &report.host;
        let p = &report.profile;
        let host = format!(
            "{}/{} {} {} cores {} {} / {} MiB free {} profile {}",
            h.os,
            h.arch,
            g.bullet,
            h.physical_cores,
            g.bullet,
            format_u64(h.available_ram_mib),
            format_u64(h.total_ram_mib),
            g.bullet,
            config.active_mode_name(),
        );

        let (reach_plain, reach_style) = if report.backend_reachable {
            ("reachable", style_ok())
        } else {
            ("unreachable", style_err())
        };
        let backend_plain = format!(
            "{} {} {} {reach_plain}",
            report.backend, report.backend_url, g.bullet
        );
        let backend_styled = format!(
            "{} {} {} {}",
            report.backend,
            report.backend_url,
            g.bullet,
            self.style(false, reach_style, reach_plain)
        );

        let think = p.selected_think_model.as_deref().unwrap_or("-");
        let fast = p.selected_fast_model.as_deref().unwrap_or("-");
        let models = if report.models.is_empty() && think == "-" {
            "none found".to_string()
        } else if fast == "-" || fast == think {
            format!("{think} ({} found)", report.models.len())
        } else {
            format!(
                "{think} {} fast {fast} ({} found)",
                g.bullet,
                report.models.len()
            )
        };

        let mut rows = vec![
            KvRow::plain("host", host),
            KvRow::styled("backend", backend_plain, backend_styled),
        ];
        if let Some(err) = &report.backend_error {
            rows.push(KvRow::styled(
                "error",
                err.clone(),
                self.style(false, style_err(), err),
            ));
        }
        rows.push(KvRow::plain("model", models));

        let mut lines = Vec::new();
        push_kv_block(self, &mut lines, &rows);
        lines.push(format!("  {}", self.style(false, style_muted(), JSON_HINT)));
        lines.join("\n")
    }

    /// Render `wisp status`: one daemon line plus one line per loaded child model.
    #[must_use]
    pub fn render_status(&self, report: &StatusReport) -> String {
        let g = self.glyphs();
        let Some(d) = report.daemon.as_ref().filter(|_| report.running) else {
            return self.render_line(StatusTone::Muted, "wispd not running");
        };
        let headline = format!(
            "wispd up {} pid {} {} {:.1} MiB {} up {}",
            g.bullet,
            d.pid,
            g.bullet,
            d.rss_mib,
            g.bullet,
            format_uptime(d.uptime_secs)
        );
        let mut lines = status_lines(self, StatusTone::Ok, &headline);
        if report.children.is_empty() {
            lines.push(format!(
                "  {}",
                self.style(false, style_muted(), "no child models loaded")
            ));
        }
        let wrap_w = self.layout_width().saturating_sub(4);
        for c in &report.children {
            let state = if c.waiting_for_user {
                "waiting"
            } else {
                "active"
            };
            let text = format!(
                "{} {} {} {state} ({})",
                c.child_id, c.model, g.bullet, c.lifeline
            );
            for (idx, chunk) in wrap_plain(&text, wrap_w).into_iter().enumerate() {
                let lead = if idx == 0 { g.arrow } else { " " };
                lines.push(format!("  {lead} {chunk}"));
            }
        }
        lines.join("\n")
    }

    /// Render `wisp sessions` list cleanly at any width.
    #[must_use]
    pub fn render_sessions(&self, sessions: &[SessionSummary]) -> String {
        let mut lines = vec![section_banner(
            self,
            &format!("wisp sessions ({})", sessions.len()),
        )];
        if sessions.is_empty() {
            lines.extend(status_lines(
                self,
                StatusTone::Muted,
                "no recorded sessions",
            ));
            return lines.join("\n");
        }

        let g = self.glyphs();
        let max_w = self.layout_width();
        let id_w = 8;
        let tier_w = 5;
        let model_w = if max_w >= 100 { 22 } else { 18 };
        let title_w = max_w
            .saturating_sub(2 + id_w + tier_w + model_w + 6)
            .max(12);

        let cols = [
            TableCol {
                header: "ID",
                width: id_w,
            },
            TableCol {
                header: "TIER",
                width: tier_w,
            },
            TableCol {
                header: "MODEL",
                width: model_w,
            },
            TableCol {
                header: "TITLE",
                width: title_w,
            },
        ];

        let rows: Vec<TableRowSpec> = sessions
            .iter()
            .map(|s| {
                let short_id = &s.id[..s.id.len().min(8)];
                let tier_text = s.tier.to_string();
                let tier_styled = if tier_text == "fast" {
                    self.style(false, style_warn(), &tier_text)
                } else {
                    self.style(false, style_ok(), &tier_text)
                };
                TableRowSpec {
                    card_title: format!(
                        "{short_id} {} {} {} {}",
                        g.bullet, s.tier, g.bullet, s.model
                    ),
                    card_meta: s.title.clone(),
                    cells: vec![
                        TableCell::styled(short_id, self.style(false, style_title(), short_id)),
                        TableCell::styled(tier_text, tier_styled),
                        TableCell::plain(&s.model),
                        TableCell::plain(&s.title),
                    ],
                }
            })
            .collect();

        render_table_or_cards(self, &mut lines, &cols, &rows);
        lines.join("\n")
    }

    /// Render `wisp sessions show <SESSION_ID>` transcript cleanly.
    #[must_use]
    pub fn render_session_transcript(&self, session_id: &str, lines_in: &[String]) -> String {
        let short_id = &session_id[..session_id.len().min(12)];
        let mut out = vec![section_banner(self, &format!("wisp session {short_id}"))];
        if lines_in.is_empty() {
            out.extend(status_lines(
                self,
                StatusTone::Muted,
                &format!("no transcript found for '{session_id}'"),
            ));
            return out.join("\n");
        }
        let wrap_w = self.layout_width().saturating_sub(2);
        for raw in lines_in {
            if raw.trim().is_empty() {
                out.push(String::new());
                continue;
            }
            let style = if raw.starts_with('#') {
                Some(style_muted())
            } else if raw.starts_with('[') {
                Some(style_title())
            } else {
                None
            };
            for chunk in wrap_plain(raw, wrap_w) {
                let line = match style {
                    Some(st) => self.style(false, st, &chunk),
                    None => chunk,
                };
                out.push(format!("  {line}"));
            }
        }
        out.join("\n")
    }

    /// Render aligned configuration paths for `wisp config path`.
    #[must_use]
    pub fn render_config_paths(&self, rows: &[(&str, String)]) -> String {
        let mut lines = Vec::new();
        let kv_rows: Vec<KvRow<'_>> = rows
            .iter()
            .map(|(k, v)| KvRow::plain(k, v.as_str()))
            .collect();
        push_kv_block(self, &mut lines, &kv_rows);
        lines.join("\n")
    }

    /// Render `wisp config show`: active profile, backends, and init path.
    #[must_use]
    pub fn render_config_show(&self, cfg: &ConfigShowReport) -> String {
        let g = self.glyphs();
        let mut rows = vec![
            KvRow::plain("profile", cfg.profile.as_str()),
            KvRow::plain("backend", format_backend_summary(&cfg.backend, g.bullet)),
        ];
        if let Some(ref fb) = cfg.fast_backend {
            rows.push(KvRow::plain("fast", format_backend_summary(fb, g.bullet)));
        }
        rows.push(KvRow::plain("init", cfg.init_lua.as_str()));
        let mut lines = Vec::new();
        push_kv_block(self, &mut lines, &rows);
        lines.push(format!("  {}", self.style(false, style_muted(), JSON_HINT)));
        lines.join("\n")
    }

    /// Render `wisp daemon reload` as one line.
    #[must_use]
    pub fn render_reload(&self, hooks: usize, tools: usize, harnesses: &[String]) -> String {
        let mut text = format!("reloaded {hooks} hooks, {tools} tools");
        if !harnesses.is_empty() {
            text.push_str(&format!(", harnesses: {}", harnesses.join(", ")));
        }
        self.render_line(StatusTone::Ok, &text)
    }
}

fn format_backend_summary(b: &ConfigBackendView, bullet: &str) -> String {
    let mut out = format!("{} {}", b.kind, b.url);
    if let Some(model) = b.model.as_deref().or(b.llama_model.as_deref()) {
        out.push_str(&format!(" {bullet} {model}"));
    }
    if b.auth != "none" {
        out.push_str(&format!(" {bullet} auth {}", b.auth));
    }
    out
}

fn format_uptime(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m", s / 60),
        s => format!("{}h{}m", s / 3600, (s % 3600) / 60),
    }
}
