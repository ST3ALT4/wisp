//! Unified human-readable view renderers across all `wisp` CLI commands.

use wisp_core::config::WispConfig;
use wisp_proto::{DoctorReport, KvPrefixState, KvPrefixStatus, SessionSummary};

use super::layout::{
    KvRow, TableCell, TableCol, TableRowSpec, format_u64, push_kv_block, render_table_or_cards,
    section_banner, status_lines, wrap_plain,
};
use super::{UiContext, strip_escapes, style_err, style_muted, style_ok, style_title, style_warn};
use crate::output::{
    ConfigBackendView, ConfigRoleView, ConfigShowReport, StatusReport, StatusTone,
};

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

        // wisp starts this server itself at the first request, so "not running" is no error.
        let on_demand = !report.backend_reachable
            && config.backend.is_wisp_managed()
            && !config.backend.llama.auto_start
            && !config.backend.exec.auto_start;
        let (reach_plain, reach_style) = if report.backend_reachable {
            ("reachable", style_ok())
        } else if on_demand {
            ("starts on first use", style_muted())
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

        let models = match p.selected_model.as_deref() {
            None if on_demand => config.role_keys.main.clone().unwrap_or_default(),
            None if report.models.is_empty() => "none found".to_string(),
            selected => format!(
                "{} ({} found)",
                selected.unwrap_or("-"),
                report.models.len()
            ),
        };

        let mut rows = vec![
            KvRow::plain("host", host),
            KvRow::styled("backend", backend_plain, backend_styled),
        ];
        if let Some(err) = report.backend_error.as_ref().filter(|_| !on_demand) {
            rows.push(KvRow::styled(
                "error",
                err.clone(),
                self.style(false, style_err(), err),
            ));
        }
        rows.push(KvRow::plain("model", models));
        for p in &report.placements {
            let state = if p.running { "" } else { " (not loaded)" };
            rows.push(KvRow::plain(
                "runs on",
                format!("{}: {}{state}", p.model, p.runs_on),
            ));
        }
        if let Some(kv) = report.kv_prefix.as_ref() {
            let plain = self.kv_prefix_text(kv);
            let styled = self.style(false, kv_prefix_style(kv.state), &plain);
            rows.push(KvRow::styled("kv prefix", plain, styled));
        }
        if let Some(log) = report.server_log.as_deref() {
            rows.push(KvRow::plain("server log", log.to_string()));
        }
        if !report.backend_reachable
            && let Some(hint) = config.missing_model_message()
        {
            rows.push(KvRow::plain("next", hint));
        }
        for warning in &report.warnings {
            rows.push(KvRow::styled(
                "warning",
                warning.clone(),
                self.style(false, style_warn(), warning),
            ));
        }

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
        let role_w = 8;
        let model_w = if max_w >= 100 { 22 } else { 18 };
        let title_w = max_w
            .saturating_sub(2 + id_w + role_w + model_w + 6)
            .max(12);

        let cols = [
            TableCol {
                header: "ID",
                width: id_w,
            },
            TableCol {
                header: "ROLE",
                width: role_w,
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
                let role_styled = if s.role == "main" {
                    self.style(false, style_ok(), &s.role)
                } else {
                    self.style(false, style_warn(), &s.role)
                };
                TableRowSpec {
                    card_title: format!(
                        "{short_id} {} {} {} {}",
                        g.bullet, s.role, g.bullet, s.model
                    ),
                    card_meta: s.title.clone(),
                    cells: vec![
                        TableCell::styled(short_id, self.style(false, style_title(), short_id)),
                        TableCell::styled(&s.role, role_styled),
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
        let wrap_w = self.layout_width().saturating_sub(2);
        for raw in lines_in {
            let raw = &strip_escapes(raw);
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
        let m = &cfg.machine;
        let gib = |mib: u64| format!("{:.1} GiB", mib as f64 / 1024.0);
        let mut budget = format!(
            "keeps {} core{} and {} MiB free {} models use up to {}% of RAM",
            cfg.reserve_cores,
            if cfg.reserve_cores == 1 { "" } else { "s" },
            cfg.keep_free_ram_mib,
            g.bullet,
            cfg.max_ram_pct
        );
        if let Some(t) = cfg.active_mode.max_threads {
            budget.push_str(&format!(" {} {t} threads max", g.bullet));
        }
        if let Some(c) = cfg.active_mode.max_ctx {
            budget.push_str(&format!(" {} ctx {c} max", g.bullet));
        }
        let mut rows = vec![
            KvRow::plain(
                "machine",
                format!(
                    "{} {} {} cores, {} ({} free)",
                    cfg.profile,
                    g.bullet,
                    m.physical_cores,
                    gib(m.total_ram_mib),
                    gib(m.available_ram_mib)
                ),
            ),
            KvRow::plain("budget", budget),
            KvRow::plain("main", format_role_summary(&cfg.roles.main, g.bullet)),
        ];
        if let Some(ref r) = cfg.roles.assistant {
            rows.push(KvRow::plain("assistant", format_role_summary(r, g.bullet)));
        }
        for (name, r) in &cfg.roles.custom {
            rows.push(KvRow::plain(
                name.as_str(),
                format_role_summary(r, g.bullet),
            ));
        }
        rows.push(KvRow::plain("init", cfg.init_lua.as_str()));
        let mut lines = Vec::new();
        push_kv_block(self, &mut lines, &rows);
        if !cfg.model_details.is_empty() {
            let key_w = cfg
                .model_details
                .iter()
                .map(|d| d.key.len())
                .max()
                .unwrap_or(0);
            lines.push(String::new());
            lines.push("  models".to_string());
            for d in &cfg.model_details {
                let roles = if d.roles.is_empty() {
                    "-".to_string()
                } else {
                    d.roles.join(", ")
                };
                let mut how = Vec::new();
                if let Some(c) = d.ctx {
                    how.push(format!("ctx {c}"));
                }
                if let Some(t) = d.threads {
                    how.push(format!("{t} threads"));
                }
                match d.preload {
                    Some(true) => how.push("loaded at start".to_string()),
                    Some(false) => how.push("started on demand".to_string()),
                    None => {}
                }
                lines.push(format!(
                    "    {:<key_w$}  {:<24} {}  {}",
                    d.key,
                    roles,
                    how.join(", "),
                    self.style(false, style_muted(), &d.source)
                ));
            }
        }
        lines.push(format!("  {}", self.style(false, style_muted(), JSON_HINT)));
        lines.join("\n")
    }

    /// Render `wisp server bench`: one row per measurement, then the settings to paste.
    #[must_use]
    pub fn render_bench(&self, r: &wisp_core::bench::BenchReport) -> String {
        let fmt = |v: Option<f64>| v.map_or_else(|| "-".to_string(), |x| format!("{x:.1}"));
        let mut lines = vec![format!(
            "  {} {}",
            r.model_key,
            self.style(false, style_muted(), &r.model_file)
        )];
        lines.push(String::new());
        lines.push(format!(
            "  {:<14} {:>10} {:>10}",
            "threads", "prefill", "decode"
        ));
        for t in &r.threads {
            let label = format!("{} ({})", t.candidate.label, t.candidate.threads);
            match t.error.as_deref() {
                Some(e) => lines.push(format!(
                    "  {label:<14} {}",
                    self.style(false, style_warn(), e)
                )),
                None => lines.push(format!(
                    "  {label:<14} {:>10} {:>10}",
                    fmt(t.prefill_tps),
                    fmt(t.decode_tps)
                )),
            }
        }
        lines.push(String::new());
        lines.push(format!(
            "  {:<14} {:>10} {:>10}",
            "speculative", "decode", "accepted"
        ));
        for s in &r.spec {
            match s.error.as_deref() {
                Some(e) => lines.push(format!(
                    "  {:<14} {}",
                    s.spec,
                    self.style(false, style_warn(), e)
                )),
                None => {
                    let acc = match (s.draft_n, s.draft_accepted) {
                        (Some(n), Some(a)) if n > 0 => format!("{}%", a * 100 / n),
                        _ => "-".to_string(),
                    };
                    lines.push(format!(
                        "  {:<14} {:>10} {:>10}",
                        s.spec,
                        fmt(s.decode_tps),
                        acc
                    ));
                }
            }
        }
        lines.push(String::new());
        if r.snippet.is_empty() {
            let measured = r.threads.iter().any(|t| t.decode_tps.is_some());
            let text = if measured {
                "nothing to change: the defaults were fastest"
            } else {
                "no usable measurements"
            };
            lines.push(format!("  {}", self.style(false, style_muted(), text)));
        } else {
            lines.push(format!("  paste into models.{}:", r.model_key));
            lines.push(format!("    {},", r.snippet));
        }
        lines.push(format!(
            "  {}",
            self.style(false, style_muted(), "tok/s; full detail: add --json")
        ));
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

fn format_role_summary(r: &ConfigRoleView, bullet: &str) -> String {
    let summary = format_backend_summary(&r.endpoint, bullet);
    match r.model.as_deref() {
        Some(key) => format!("{key} {bullet} {summary}"),
        None => summary,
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

impl UiContext {
    /// One line for main's KV prefix: `warm · 1,212 tok · 14m`, `warming · ~12s left`, `cold (why)`.
    #[must_use]
    pub fn kv_prefix_text(&self, kv: &KvPrefixStatus) -> String {
        let b = self.glyphs().bullet;
        match kv.state {
            KvPrefixState::Warm => {
                let mut s = String::from("warm");
                if kv.tokens > 0 {
                    s.push_str(&format!(" {b} {} tok", format_u64(u64::from(kv.tokens))));
                }
                s.push_str(&format!(" {b} {}", format_uptime(kv.age_secs)));
                if let Some(why) = kv.last_cold.as_deref().filter(|w| *w != "not warmed yet") {
                    s.push_str(&format!(" {b} last cold: {why}"));
                }
                s
            }
            KvPrefixState::Warming => match kv.eta_secs {
                Some(eta) if eta > 0 => format!("warming {b} ~{eta}s left"),
                _ => format!("warming {b} {}", format_uptime(kv.age_secs)),
            },
            KvPrefixState::Cold => match kv.last_cold.as_deref() {
                Some(why) => format!("cold ({why})"),
                None => "cold".to_string(),
            },
        }
    }
}

fn kv_prefix_style(state: KvPrefixState) -> anstyle::Style {
    match state {
        KvPrefixState::Warm => style_ok(),
        KvPrefixState::Warming => style_warn(),
        KvPrefixState::Cold => style_muted(),
    }
}

fn format_uptime(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m", s / 60),
        s => format!("{}h{}m", s / 3600, (s % 3600) / 60),
    }
}
