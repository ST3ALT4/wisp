//! Responsive, terminal-width-aware CLI formatting helpers for `wisp`.

use std::io::{self, IsTerminal};

use anstyle::{AnsiColor, Effects, Style};
use clap::ValueEnum;
use terminal_size::{Width, terminal_size_of};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};
use wisp_core::config::WispConfig;
use wisp_proto::{
    AgentEvent, ChildStatus, DaemonStatus, DoctorReport, InferenceStats, ModelProfile,
    SessionSummary,
};

/// Color output mode controlled by `--color` and `NO_COLOR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliColorMode {
    /// Enable ANSI styles automatically on interactive TTYs when `NO_COLOR` is unset.
    Auto,
    /// Always emit ANSI styles even when output is redirected.
    Always,
    /// Never emit ANSI escape codes.
    Never,
}

#[derive(Debug, Clone, Copy)]
struct Glyphs {
    rule: char,
    dot: &'static str,
    arrow: &'static str,
    bullet: &'static str,
    ellipsis: &'static str,
    fill: char,
    empty: char,
}

impl Glyphs {
    fn for_mode(unicode: bool) -> Self {
        if unicode {
            Self {
                rule: '─',
                dot: "●",
                arrow: "▸",
                bullet: "·",
                ellipsis: "…",
                fill: '█',
                empty: '░',
            }
        } else {
            Self {
                rule: '-',
                dot: "*",
                arrow: ">",
                bullet: "*",
                ellipsis: "...",
                fill: '#',
                empty: '.',
            }
        }
    }
}

/// Terminal sizing and ANSI styling configuration detected at CLI startup.
#[derive(Debug, Clone)]
pub(crate) struct UiContext {
    width: usize,
    stdout_color: bool,
    stderr_color: bool,
    unicode: bool,
}

impl UiContext {
    /// Probe terminal columns (`COLUMNS` -> `terminal_size` -> `80`), UTF-8 support, and TTY colors.
    #[must_use]
    pub fn detect(color_mode: CliColorMode) -> Self {
        let width = detect_terminal_width();
        let stdout_color = resolve_color(color_mode, io::stdout().is_terminal());
        let stderr_color = resolve_color(color_mode, io::stderr().is_terminal());
        let unicode = detect_unicode_support();
        Self {
            width,
            stdout_color,
            stderr_color,
            unicode,
        }
    }

    #[cfg(test)]
    fn with_dims(width: usize, color: bool, unicode: bool) -> Self {
        Self {
            width: width.max(36),
            stdout_color: color,
            stderr_color: color,
            unicode,
        }
    }

    /// Maximum content width targeted for tables, rules, and wrapped prose.
    #[must_use]
    pub fn layout_width(&self) -> usize {
        self.width.clamp(36, 120)
    }

    /// Whether stderr should emit ANSI color sequences.
    #[must_use]
    pub fn stderr_color(&self) -> bool {
        self.stderr_color
    }

    fn glyphs(&self) -> Glyphs {
        Glyphs::for_mode(self.unicode)
    }

    fn style(&self, to_stderr: bool, style: Style, text: &str) -> String {
        let enabled = if to_stderr {
            self.stderr_color
        } else {
            self.stdout_color
        };
        if !enabled {
            return text.to_string();
        }
        format!("{}{text}{}", style.render(), style.render_reset())
    }

    fn section_banner(&self, title: &str) -> String {
        let g = self.glyphs();
        let max_w = self.layout_width();
        let prefix = format!("{}{} {title} ", g.rule, g.rule);
        let prefix_w = display_width(&prefix);
        let tail_len = max_w.saturating_sub(prefix_w);
        let rule_tail: String = std::iter::repeat_n(g.rule, tail_len).collect();
        format!(
            "{}{}{}",
            self.style(false, style_muted(), &format!("{}{} ", g.rule, g.rule)),
            self.style(false, style_title(), title),
            self.style(false, style_muted(), &format!(" {rule_tail}"))
        )
    }

    fn label_col_width(&self) -> usize {
        if self.layout_width() < 60 { 9 } else { 10 }
    }

    fn push_kv(&self, out: &mut Vec<String>, key: &str, plain_val: &str, styled_val: Option<&str>) {
        let max_w = self.layout_width();
        let label_w = self.label_col_width();
        let key_padded = pad_plain(key, label_w, self.glyphs().ellipsis);
        let key_styled = self.style(false, style_muted(), &key_padded);
        let prefix_w = 2 + label_w + 2;
        let avail = max_w.saturating_sub(prefix_w);

        if let Some(sv) = styled_val
            && display_width(plain_val) <= avail
        {
            out.push(format!("  {key_styled}  {sv}"));
            return;
        }

        // On narrow screens, drop long unbroken values (paths/URLs) onto an indented line.
        let first_word_w = plain_val.split_whitespace().next().map_or(0, display_width);
        if first_word_w > avail && max_w > 6 {
            out.push(format!("  {key_styled}"));
            for line in wrap_plain(plain_val, max_w.saturating_sub(4)) {
                out.push(format!("    {line}"));
            }
            return;
        }

        let indent = " ".repeat(prefix_w);
        let wrapped = wrap_plain(plain_val, avail);
        for (idx, line) in wrapped.into_iter().enumerate() {
            let text_out = if styled_val.is_some() && idx == 0 && line == plain_val {
                styled_val.unwrap_or(&line).to_string()
            } else {
                line
            };
            if idx == 0 {
                out.push(format!("  {key_styled}  {text_out}"));
            } else {
                out.push(format!("{indent}{text_out}"));
            }
        }
    }

    /// Render the `wisp doctor` diagnostic report adapted to terminal width.
    #[must_use]
    pub fn render_doctor(&self, config: &WispConfig, report: &DoctorReport) -> String {
        let g = self.glyphs();
        let max_w = self.layout_width();
        let h = &report.host;
        let p = &report.profile;
        let eff_reserve = config.effective_min_avail_ram_mib(h.total_ram_mib);
        let reserved_os = config.effective_os_reserved_cores(h.physical_cores);
        let mut lines = Vec::new();

        lines.push(self.section_banner(&format!("wisp doctor {} System", g.bullet)));
        let platform = format!(
            "{}/{} {} {} physical ({} preferred) / {} logical {} load {:.2}",
            h.os,
            h.arch,
            g.bullet,
            h.physical_cores,
            h.preferred_inference_cores,
            h.logical_cpus,
            g.bullet,
            h.load_avg_1m
        );
        self.push_kv(&mut lines, "Platform", &platform, None);

        let pct = h
            .available_ram_mib
            .saturating_mul(100)
            .checked_div(h.total_ram_mib)
            .unwrap_or(0);
        let ram_bar = render_ratio_bar(pct, 10, g);
        let mem_plain = if max_w >= 58 {
            format!(
                "{} / {} MiB free ({pct}%)  [{ram_bar}]",
                format_u64(h.available_ram_mib),
                format_u64(h.total_ram_mib)
            )
        } else {
            format!(
                "{} / {} MiB free ({pct}%)",
                format_u64(h.available_ram_mib),
                format_u64(h.total_ram_mib)
            )
        };
        let mem_style = if pct < 15 {
            style_err()
        } else if pct < 35 {
            style_warn()
        } else {
            style_ok()
        };
        let mem_styled = format!(
            "{} / {} MiB free ({pct}%)  {}",
            format_u64(h.available_ram_mib),
            format_u64(h.total_ram_mib),
            self.style(false, mem_style, &format!("[{ram_bar}]"))
        );
        self.push_kv(
            &mut lines,
            "Memory",
            &mem_plain,
            (max_w >= 58).then_some(mem_styled.as_str()),
        );

        let mut cpu_parts = vec![format!(
            "compute [{}]",
            collapse_cpu_ids(&h.compute_cpu_ids)
        )];
        if !h.subagent_cpu_ids.is_empty() {
            cpu_parts.push(format!(
                "subagent [{}]",
                collapse_cpu_ids(&h.subagent_cpu_ids)
            ));
        }
        cpu_parts.push(format!(
            "harness [{}]",
            collapse_cpu_ids(&h.harness_cpu_ids)
        ));
        if !h.os_cpu_ids.is_empty() {
            cpu_parts.push(format!("os [{}]", collapse_cpu_ids(&h.os_cpu_ids)));
        }
        let cpu_summary = cpu_parts.join(&format!(" {} ", g.bullet));
        self.push_kv(&mut lines, "CPUs", &cpu_summary, None);

        let simd = if h.simd_features.is_empty() {
            "baseline".to_string()
        } else {
            h.simd_features.join(", ")
        };
        self.push_kv(&mut lines, "SIMD", &simd, None);

        lines.push(String::new());
        lines.push(self.section_banner("Backend & Harness"));

        let reach_plain = if report.backend_reachable {
            format!("{} reachable", g.dot)
        } else {
            format!("{} unreachable", g.dot)
        };
        let reach_styled = if report.backend_reachable {
            self.style(false, style_ok(), &reach_plain)
        } else {
            self.style(false, style_err(), &reach_plain)
        };
        let backend_plain = format!("{} ({})  {reach_plain}", report.backend, report.backend_url);
        let backend_styled = format!(
            "{} ({})  {reach_styled}",
            self.style(false, style_bold(), &report.backend.to_string()),
            report.backend_url
        );
        self.push_kv(&mut lines, "Primary", &backend_plain, Some(&backend_styled));

        let sidecar = config.fast_llamacpp_url.as_deref().unwrap_or("-");
        self.push_kv(&mut lines, "Sidecar", sidecar, None);

        if let Some(err) = &report.backend_error {
            let styled_err = self.style(false, style_err(), err);
            self.push_kv(&mut lines, "Error", err, Some(&styled_err));
        }

        let policy_summary = [
            format!(
                "profile={} (os_cores={reserved_os})",
                config.active_mode_name()
            ),
            format!("mode={}", config.orchestrator.mode),
            format!("lifeline={}", config.orchestrator.child_lifeline),
            format!("ide={}", config.ide.adapter),
            format!("slot={}", config.primary_slot),
            format!("warmup={}", config.warmup_mode),
            format!("lua={}", if config.lua_enabled { "on" } else { "off" }),
            format!("reserve={} MiB", format_u64(eff_reserve)),
            format!("swap_cap={} MiB", format_u64(config.max_swap_used_mib)),
        ]
        .join(&format!(" {} ", g.bullet));
        self.push_kv(&mut lines, "Policy", &policy_summary, None);

        let store_path = config.db_path.display().to_string();
        self.push_kv(&mut lines, "Store", &store_path, None);

        lines.push(String::new());
        lines.push(self.section_banner(&format!("Models ({})", report.models.len())));
        if report.models.is_empty() {
            lines.push(format!(
                "  {}",
                self.style(false, style_muted(), "none discovered")
            ));
        } else {
            self.render_models_section(&mut lines, &report.models, p);
        }

        lines.push(String::new());
        lines.push(self.section_banner("Adaptive Governor"));
        let threads = format!(
            "{} compute {} {} subagent ({}) {} {} build jobs",
            p.inference_threads,
            g.bullet,
            p.subagent_threads,
            p.subagent_mode,
            g.bullet,
            p.max_build_jobs
        );
        self.push_kv(&mut lines, "Threads", &threads, None);

        let window = format!(
            "{} ctx {} {} prompt tok {} {} max tools",
            format_u64(u64::from(p.max_num_ctx)),
            g.bullet,
            format_u64(u64::from(p.token_budget.total())),
            g.bullet,
            p.max_tools_exposed
        );
        self.push_kv(&mut lines, "Context", &window, None);

        let residency = format!(
            "residency={} {} gate={}",
            p.residency_policy, g.bullet, p.concurrency_gate
        );
        self.push_kv(&mut lines, "Memory", &residency, None);

        let fast_m = p.selected_fast_model.as_deref().unwrap_or("-");
        let think_m = p.selected_think_model.as_deref().unwrap_or("-");
        let routing_plain = format!("fast={fast_m} {} think={think_m}", g.bullet);
        let routing_styled = format!(
            "fast={} {} think={}",
            self.style(false, style_warn(), fast_m),
            g.bullet,
            self.style(false, style_ok(), think_m)
        );
        self.push_kv(&mut lines, "Routing", &routing_plain, Some(&routing_styled));

        for note in &p.notes {
            let wrap_w = max_w.saturating_sub(4);
            for (idx, chunk) in wrap_plain(note, wrap_w).into_iter().enumerate() {
                if idx == 0 {
                    lines.push(format!(
                        "  {} {chunk}",
                        self.style(false, style_muted(), g.bullet)
                    ));
                } else {
                    lines.push(format!("    {chunk}"));
                }
            }
        }

        lines.join("\n")
    }

    fn render_models_section(
        &self,
        lines: &mut Vec<String>,
        models: &[ModelProfile],
        profile: &wisp_proto::AdaptiveProfile,
    ) {
        let g = self.glyphs();
        let max_w = self.layout_width();
        if max_w < 76 {
            for m in models {
                let tag = model_role_badge(&m.name, profile);
                let header = format!("{} {}{}", g.dot, m.name, tag);
                let header_tr = truncate_display(&header, max_w.saturating_sub(2), g.ellipsis);
                let meta = format!(
                    "class={} {} {:.1}B {} {} MiB {} quant={} {} ctx={} {} tools={}",
                    m.class,
                    g.bullet,
                    m.param_billions,
                    g.bullet,
                    format_u64(m.size_mib),
                    g.bullet,
                    m.quantization.as_deref().unwrap_or("-"),
                    g.bullet,
                    m.max_ctx_trained
                        .map_or_else(|| "-".to_string(), |c| format_u64(u64::from(c))),
                    g.bullet,
                    if m.supports_tools { "yes" } else { "no" }
                );
                lines.push(format!("  {}", self.style(false, style_bold(), &header_tr)));
                for wl in wrap_plain(&meta, max_w.saturating_sub(4)) {
                    lines.push(format!("    {}", self.style(false, style_muted(), &wl)));
                }
            }
            return;
        }

        let class_w = 7;
        let size_w = 10;
        let quant_w = 8;
        let ctx_w = 7;
        let tools_w = 5;
        let gaps = 10;
        let model_w = max_w
            .saturating_sub(2 + class_w + size_w + quant_w + ctx_w + tools_w + gaps)
            .max(16);

        let hdr = format!(
            "  {}  {}  {}  {}  {}  {}",
            pad_plain("MODEL", model_w, g.ellipsis),
            pad_plain("CLASS", class_w, g.ellipsis),
            pad_plain("SIZE", size_w, g.ellipsis),
            pad_plain("QUANT", quant_w, g.ellipsis),
            pad_plain("CTX", ctx_w, g.ellipsis),
            pad_plain("TOOLS", tools_w, g.ellipsis),
        );
        lines.push(self.style(false, style_muted(), &hdr));

        for m in models {
            let name_with_badge = format!("{}{}", m.name, model_role_badge(&m.name, profile));
            let name_col = pad_plain(&name_with_badge, model_w, g.ellipsis);
            let class_col = pad_plain(&m.class.to_string(), class_w, g.ellipsis);
            let size_col = pad_plain(
                &format!("{} MiB", format_u64(m.size_mib)),
                size_w,
                g.ellipsis,
            );
            let quant_col = pad_plain(
                m.quantization.as_deref().unwrap_or("-"),
                quant_w,
                g.ellipsis,
            );
            let ctx_col = pad_plain(
                &m.max_ctx_trained
                    .map_or_else(|| "-".to_string(), |c| format_u64(u64::from(c))),
                ctx_w,
                g.ellipsis,
            );
            let tools_col = if m.supports_tools {
                self.style(false, style_ok(), &pad_plain("yes", tools_w, g.ellipsis))
            } else {
                self.style(false, style_muted(), &pad_plain("no", tools_w, g.ellipsis))
            };
            lines.push(format!(
                "  {}  {}  {}  {}  {}  {}",
                self.style(false, style_bold(), &name_col),
                class_col,
                size_col,
                quant_col,
                ctx_col,
                tools_col
            ));
        }
    }

    /// Render `wisp ping` status fitted to terminal width.
    #[must_use]
    pub fn render_ping(&self, status: &DaemonStatus, rtt_ms: f64) -> String {
        let g = self.glyphs();
        let mut lines = Vec::new();
        let head_plain = format!(
            "{} wispd alive {} rtt {rtt_ms:.2}ms {} pid {} {} rss {:.1} MiB {} up {}s",
            g.dot,
            g.bullet,
            g.bullet,
            status.pid,
            g.bullet,
            status.rss_mib,
            g.bullet,
            status.uptime_secs
        );
        let head_styled = format!(
            "{} {} {} rtt {rtt_ms:.2}ms {} pid {} {} rss {:.1} MiB {} up {}s",
            self.style(false, style_ok(), g.dot),
            self.style(false, style_bold(), "wispd alive"),
            g.bullet,
            g.bullet,
            status.pid,
            g.bullet,
            status.rss_mib,
            g.bullet,
            status.uptime_secs
        );
        if display_width(&head_plain) <= self.layout_width() {
            lines.push(head_styled);
        } else {
            for l in wrap_plain(&head_plain, self.layout_width()) {
                lines.push(l);
            }
        }

        self.push_kv(&mut lines, "Socket", &status.socket_path, None);
        let compute = format!(
            "{} threads {} {} subagent ({}) {} ctx {}",
            status.profile.inference_threads,
            g.bullet,
            status.profile.subagent_threads,
            status.profile.subagent_mode,
            g.bullet,
            format_u64(u64::from(status.profile.max_num_ctx)),
        );
        self.push_kv(&mut lines, "Compute", &compute, None);

        let policy = format!(
            "{} {} {} {} fast={} {} think={}",
            status.profile.residency_policy,
            g.bullet,
            status.profile.concurrency_gate,
            g.bullet,
            status.profile.selected_fast_model.as_deref().unwrap_or("-"),
            g.bullet,
            status
                .profile
                .selected_think_model
                .as_deref()
                .unwrap_or("-"),
        );
        self.push_kv(&mut lines, "Policy", &policy, None);
        lines.join("\n")
    }

    /// Render `wisp sessions` list cleanly at any width.
    #[must_use]
    pub fn render_sessions(&self, sessions: &[SessionSummary]) -> String {
        if sessions.is_empty() {
            return self.style(false, style_muted(), "No recorded sessions.");
        }
        let g = self.glyphs();
        let max_w = self.layout_width();
        let mut lines = Vec::new();

        if max_w < 72 {
            for s in sessions {
                let short_id = &s.id[..s.id.len().min(8)];
                let head = format!(
                    "{short_id} {} {} {} {}",
                    g.bullet, s.tier, g.bullet, s.model
                );
                lines.push(self.style(
                    false,
                    style_bold(),
                    &truncate_display(&head, max_w, g.ellipsis),
                ));
                let title_line = format!(
                    "  {}",
                    truncate_display(&s.title, max_w.saturating_sub(2), g.ellipsis)
                );
                lines.push(self.style(false, style_muted(), &title_line));
            }
            return lines.join("\n");
        }

        let id_w = 8;
        let tier_w = 5;
        let model_w = if max_w >= 100 { 22 } else { 18 };
        let title_w = max_w.saturating_sub(id_w + tier_w + model_w + 6).max(16);

        let hdr = format!(
            "{}  {}  {}  {}",
            pad_plain("ID", id_w, g.ellipsis),
            pad_plain("TIER", tier_w, g.ellipsis),
            pad_plain("MODEL", model_w, g.ellipsis),
            pad_plain("TITLE", title_w, g.ellipsis),
        );
        lines.push(self.style(false, style_muted(), &hdr));

        for s in sessions {
            let short_id = &s.id[..s.id.len().min(8)];
            let id_col = self.style(false, style_title(), &pad_plain(short_id, id_w, g.ellipsis));
            let tier_text = pad_plain(&s.tier.to_string(), tier_w, g.ellipsis);
            let tier_col = if tier_text.trim() == "fast" {
                self.style(false, style_warn(), &tier_text)
            } else {
                self.style(false, style_ok(), &tier_text)
            };
            let model_col = pad_plain(&s.model, model_w, g.ellipsis);
            let title_col = truncate_display(&s.title, title_w, g.ellipsis);
            lines.push(format!("{id_col}  {tier_col}  {model_col}  {title_col}"));
        }
        lines.join("\n")
    }

    /// Render `wisp child status` / `wisp child release` table or cards cleanly.
    #[must_use]
    pub fn render_children(&self, children: &[ChildStatus]) -> String {
        if children.is_empty() {
            return self.style(false, style_muted(), "No active or waiting child workers.");
        }
        let g = self.glyphs();
        let max_w = self.layout_width();
        let mut lines = Vec::new();

        if max_w < 88 {
            for c in children {
                let state = if c.waiting_for_user {
                    "waiting"
                } else {
                    "active"
                };
                let pid_str = c
                    .managed_pid
                    .map_or_else(|| "-".to_string(), |p| p.to_string());
                let head = format!(
                    "{} {} [{}] {} {}",
                    g.arrow, c.child_id, c.role, g.bullet, c.model
                );
                lines.push(self.style(
                    false,
                    style_bold(),
                    &truncate_display(&head, max_w, g.ellipsis),
                ));
                let meta = format!(
                    "state={state} {} lifeline={} {} pid={pid_str} {} idle={}s {} {}",
                    g.bullet, c.lifeline, g.bullet, g.bullet, c.idle_secs, g.bullet, c.endpoint
                );
                for wl in wrap_plain(&meta, max_w.saturating_sub(2)) {
                    lines.push(format!("  {}", self.style(false, style_muted(), &wl)));
                }
            }
            return lines.join("\n");
        }

        let id_w = 14;
        let role_w = 12;
        let model_w = 18;
        let state_w = 8;
        let life_w = 16;
        let pid_w = 7;
        let idle_w = 6;
        let ep_w = max_w
            .saturating_sub(id_w + role_w + model_w + state_w + life_w + pid_w + idle_w + 14)
            .max(12);

        let hdr = format!(
            "{}  {}  {}  {}  {}  {}  {}  {}",
            pad_plain("CHILD", id_w, g.ellipsis),
            pad_plain("ROLE", role_w, g.ellipsis),
            pad_plain("MODEL", model_w, g.ellipsis),
            pad_plain("STATE", state_w, g.ellipsis),
            pad_plain("LIFELINE", life_w, g.ellipsis),
            pad_plain("PID", pid_w, g.ellipsis),
            pad_plain("IDLE", idle_w, g.ellipsis),
            pad_plain("ENDPOINT", ep_w, g.ellipsis),
        );
        lines.push(self.style(false, style_muted(), &hdr));

        for c in children {
            let state = if c.waiting_for_user {
                "waiting"
            } else {
                "active"
            };
            let state_col = if c.waiting_for_user {
                self.style(false, style_warn(), &pad_plain(state, state_w, g.ellipsis))
            } else {
                self.style(false, style_ok(), &pad_plain(state, state_w, g.ellipsis))
            };
            let pid_str = c
                .managed_pid
                .map_or_else(|| "-".to_string(), |p| p.to_string());
            lines.push(format!(
                "{}  {}  {}  {}  {}  {}  {}  {}",
                self.style(
                    false,
                    style_bold(),
                    &pad_plain(&c.child_id, id_w, g.ellipsis)
                ),
                pad_plain(&c.role, role_w, g.ellipsis),
                pad_plain(&c.model, model_w, g.ellipsis),
                state_col,
                pad_plain(&c.lifeline.to_string(), life_w, g.ellipsis),
                pad_plain(&pid_str, pid_w, g.ellipsis),
                pad_plain(&format!("{}s", c.idle_secs), idle_w, g.ellipsis),
                truncate_display(&c.endpoint, ep_w, g.ellipsis),
            ));
        }
        lines.join("\n")
    }

    /// Render aligned configuration paths for `wisp config path`.
    #[must_use]
    pub fn render_config_paths(&self, rows: &[(&str, String)]) -> String {
        let mut lines = Vec::new();
        for (key, path) in rows {
            self.push_kv(&mut lines, key, path, None);
        }
        lines.join("\n")
    }

    /// Render `wisp reload` summary cleanly.
    #[must_use]
    pub fn render_reload(&self, hooks: usize, tools: usize, harnesses: &[String]) -> String {
        let g = self.glyphs();
        let harness_str = if harnesses.is_empty() {
            "-".to_string()
        } else {
            harnesses.join(", ")
        };
        let msg = format!(
            "{} reloaded config + Lua: hooks={hooks} {} tools={tools} {} harnesses={harness_str}",
            g.dot, g.bullet, g.bullet
        );
        let styled_dot = self.style(false, style_ok(), g.dot);
        let wrapped = wrap_plain(&msg, self.layout_width());
        if wrapped.len() == 1 {
            wrapped[0].replacen(g.dot, &styled_dot, 1)
        } else {
            wrapped.join("\n")
        }
    }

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

fn style_title() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Cyan.into()))
        .effects(Effects::BOLD)
}

fn style_bold() -> Style {
    Style::new().effects(Effects::BOLD)
}

fn style_muted() -> Style {
    Style::new().effects(Effects::DIMMED)
}

fn style_ok() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Green.into()))
        .effects(Effects::BOLD)
}

fn style_warn() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Yellow.into()))
        .effects(Effects::BOLD)
}

fn style_err() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Red.into()))
        .effects(Effects::BOLD)
}

fn detect_terminal_width() -> usize {
    if let Ok(cols_raw) = std::env::var("COLUMNS")
        && let Ok(cols) = cols_raw.trim().parse::<usize>()
        && cols >= 30
    {
        return cols;
    }
    if let Some((Width(w), _)) = terminal_size_of(io::stdout()) {
        return usize::from(w).max(36);
    }
    if let Some((Width(w), _)) = terminal_size_of(io::stderr()) {
        return usize::from(w).max(36);
    }
    80
}

fn resolve_color(mode: CliColorMode, is_tty: bool) -> bool {
    match mode {
        CliColorMode::Always => true,
        CliColorMode::Never => false,
        CliColorMode::Auto => is_tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()),
    }
}

fn detect_unicode_support() -> bool {
    if matches!(std::env::var("TERM").as_deref(), Ok("dumb")) {
        return false;
    }
    let locale = std::env::var("LC_ALL")
        .or_else(|_| std::env::var("LANG"))
        .unwrap_or_default();
    let lower = locale.to_ascii_lowercase();
    if lower == "c" || lower == "posix" {
        return false;
    }
    true
}

fn display_width(s: &str) -> usize {
    UnicodeWidthStr::width(s)
}

fn truncate_display(s: &str, max_cols: usize, ellipsis: &str) -> String {
    if display_width(s) <= max_cols {
        return s.to_string();
    }
    let ell_w = display_width(ellipsis);
    if max_cols <= ell_w {
        let mut out = String::new();
        let mut used = 0;
        for ch in ellipsis.chars() {
            let cw = ch.width().unwrap_or(0);
            if used + cw > max_cols {
                break;
            }
            used += cw;
            out.push(ch);
        }
        return out;
    }
    let target = max_cols - ell_w;
    let mut used = 0;
    let mut end_byte = 0;
    for (idx, ch) in s.char_indices() {
        let cw = ch.width().unwrap_or(0);
        if used + cw > target {
            break;
        }
        used += cw;
        end_byte = idx + ch.len_utf8();
    }
    let mut out = String::with_capacity(end_byte + ellipsis.len());
    out.push_str(&s[..end_byte]);
    out.push_str(ellipsis);
    out
}

fn pad_plain(s: &str, target_cols: usize, ellipsis: &str) -> String {
    let tr = truncate_display(s, target_cols, ellipsis);
    let w = display_width(&tr);
    if w >= target_cols {
        tr
    } else {
        let mut out = String::with_capacity(tr.len() + (target_cols - w));
        out.push_str(&tr);
        for _ in 0..(target_cols - w) {
            out.push(' ');
        }
        out
    }
}

fn wrap_plain(text: &str, max_cols: usize) -> Vec<String> {
    let cap = max_cols.max(12);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;

    for word in text.split_whitespace() {
        let word_w = display_width(word);
        if word_w > cap {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
                cur_w = 0;
            }
            for chunk in split_oversized_word(word, cap) {
                if display_width(&chunk) == cap {
                    out.push(chunk);
                } else {
                    cur_w = display_width(&chunk);
                    cur = chunk;
                }
            }
            continue;
        }

        let needed = if cur.is_empty() { word_w } else { 1 + word_w };
        if cur_w + needed <= cap {
            if !cur.is_empty() {
                cur.push(' ');
                cur_w += 1;
            }
            cur.push_str(word);
            cur_w += word_w;
        } else {
            out.push(std::mem::take(&mut cur));
            cur = word.to_string();
            cur_w = word_w;
        }
    }

    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    out
}

fn split_oversized_word(word: &str, max_cols: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for ch in word.chars() {
        let cw = ch.width().unwrap_or(0);
        if !cur.is_empty() && cur_w + cw > max_cols {
            chunks.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

/// Collapse contiguous sorted CPU indices into compact ranges (e.g., `2, 4-5, 12-15`).
#[must_use]
pub(crate) fn collapse_cpu_ids(ids: &[usize]) -> String {
    if ids.is_empty() {
        return "-".to_string();
    }
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut parts = Vec::new();
    let mut start = sorted[0];
    let mut end = sorted[0];
    for &id in &sorted[1..] {
        if id == end + 1 {
            end = id;
        } else {
            parts.push(format_cpu_range(start, end));
            start = id;
            end = id;
        }
    }
    parts.push(format_cpu_range(start, end));
    parts.join(", ")
}

fn format_cpu_range(start: usize, end: usize) -> String {
    if start == end {
        start.to_string()
    } else {
        format!("{start}-{end}")
    }
}

fn format_u64(n: u64) -> String {
    let s = n.to_string();
    if s.len() <= 3 {
        return s;
    }
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn render_ratio_bar(pct: u64, cells: usize, g: Glyphs) -> String {
    let clamped = pct.min(100);
    let filled = usize::try_from((clamped.saturating_mul(cells as u64) + 50) / 100)
        .unwrap_or(0)
        .min(cells);
    let mut out = String::with_capacity(cells * 3);
    for idx in 0..cells {
        out.push(if idx < filled { g.fill } else { g.empty });
    }
    out
}

fn model_role_badge(name: &str, profile: &wisp_proto::AdaptiveProfile) -> &'static str {
    let is_fast = profile.selected_fast_model.as_deref() == Some(name);
    let is_think = profile.selected_think_model.as_deref() == Some(name);
    match (is_fast, is_think) {
        (true, true) => " [fast+think]",
        (true, false) => " [fast]",
        (false, true) => " [think]",
        (false, false) => "",
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use wisp_proto::{
        AdaptiveProfile, BackendKind, ChildLifelinePolicy, ConcurrencyGate, HostCapabilities,
        ModelClass, ModelTier, ResidencyPolicy, SubagentSchedulingMode, TokenBudget,
    };

    use super::*;

    fn sample_doctor() -> (WispConfig, DoctorReport) {
        let cfg = WispConfig {
            db_path: PathBuf::from("/tmp/wisp-sessions/history"),
            fast_llamacpp_url: Some("http://100.64.0.9:8081".to_string()),
            ..Default::default()
        };
        let host = HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            physical_cores: 16,
            preferred_inference_cores: 6,
            logical_cpus: 22,
            compute_cpu_ids: vec![0, 1, 3, 6, 8],
            subagent_cpu_ids: vec![4],
            harness_cpu_ids: vec![2, 5, 7, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            os_cpu_ids: vec![10, 11],
            total_ram_mib: 15345,
            available_ram_mib: 7870,
            load_avg_1m: 1.42,
            simd_features: vec!["avx2".to_string(), "fma".to_string()],
        };
        let models = vec![
            ModelProfile {
                name: "qwen2.5-coder-0.5b-instruct-q4_k_m".to_string(),
                backend: BackendKind::LlamaCpp,
                param_billions: 0.5,
                quantization: Some("Q4_K_M".to_string()),
                size_mib: 420,
                max_ctx_trained: Some(32768),
                class: ModelClass::Micro,
                supports_tools: true,
            },
            ModelProfile {
                name: "qwen3-4b-thinking-q4_k_m".to_string(),
                backend: BackendKind::LlamaCpp,
                param_billions: 4.0,
                quantization: Some("Q4_K_M".to_string()),
                size_mib: 3180,
                max_ctx_trained: Some(32768),
                class: ModelClass::Small,
                supports_tools: true,
            },
        ];
        let profile = AdaptiveProfile {
            inference_threads: 5,
            subagent_threads: 1,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
            max_build_jobs: 2,
            max_num_ctx: 4096,
            max_tools_exposed: 5,
            residency_policy: ResidencyPolicy::SwapOnTierChange,
            concurrency_gate: ConcurrencyGate::MutualExclusion,
            token_budget: TokenBudget {
                system: 500,
                repo_map: 900,
                target_ast: 900,
                diagnostics: 370,
                history: 400,
            },
            selected_fast_model: Some("qwen2.5-coder-0.5b-instruct-q4_k_m".to_string()),
            selected_think_model: Some("qwen3-4b-thinking-q4_k_m".to_string()),
            notes: vec![
                "Long adaptive note explaining why SwapOnTierChange was picked for available system RAM on this machine."
                    .to_string(),
            ],
        };
        let report = DoctorReport {
            host,
            backend: BackendKind::LlamaCpp,
            backend_url: "http://100.64.0.9:8080".to_string(),
            backend_reachable: true,
            backend_error: None,
            models,
            profile,
        };
        (cfg, report)
    }

    #[test]
    fn collapses_cpu_ids_and_truncates_utf8_safely() {
        assert_eq!(
            collapse_cpu_ids(&[2, 4, 5, 7, 9, 12, 13, 14, 15]),
            "2, 4-5, 7, 9, 12-15"
        );
        assert_eq!(collapse_cpu_ids(&[]), "-");

        let s = "héllo_日本語_text";
        let tr = truncate_display(s, 9, "…");
        assert!(display_width(&tr) <= 9);
        assert!(tr.ends_with('…'));
    }

    #[test]
    fn doctor_and_tables_fit_narrow_standard_and_wide_terminals_without_ansi_when_disabled() {
        let (cfg, report) = sample_doctor();
        let sessions = vec![SessionSummary {
            id: "12345678-abcd-efgh".to_string(),
            cwd: "/home/ani/projects/wisp".to_string(),
            tier: ModelTier::Think,
            model: "qwen3-4b-thinking-q4_k_m".to_string(),
            title: "Refactor HTTP client to hyper and make CLI responsive across terminal sizes"
                .to_string(),
            created_at: 1000,
        }];
        let children = vec![ChildStatus {
            child_id: "fast_sidecar".to_string(),
            role: "fast_worker".to_string(),
            model: "qwen2.5-coder-0.5b".to_string(),
            lifeline: ChildLifelinePolicy::IdleTtl { secs: 30 },
            waiting_for_user: true,
            managed_pid: Some(4242),
            idle_secs: 12,
            endpoint: "http://100.64.0.9:8081".to_string(),
        }];

        for width in [48usize, 80, 120] {
            let ui = UiContext::with_dims(width, false, true);
            for rendered in [
                ui.render_doctor(&cfg, &report),
                ui.render_sessions(&sessions),
                ui.render_children(&children),
            ] {
                assert!(!rendered.contains('\x1b'));
                for line in rendered.lines() {
                    assert!(
                        display_width(line) <= width,
                        "width={width} exceeded by line ({} cols): {line}",
                        display_width(line)
                    );
                }
            }
        }
    }

    #[test]
    fn color_mode_and_ascii_fallback_behave_cleanly() {
        let (cfg, report) = sample_doctor();
        let plain = UiContext::with_dims(80, false, true).render_doctor(&cfg, &report);
        let colored = UiContext::with_dims(80, true, true).render_doctor(&cfg, &report);
        let ascii = UiContext::with_dims(48, false, false).render_doctor(&cfg, &report);
        assert!(!plain.contains('\x1b'));
        assert!(colored.contains("\x1b["));
        assert!(ascii.is_ascii());

        let paths = UiContext::with_dims(52, false, false).render_config_paths(&[(
            "wisp.conf",
            "/tmp/very-long-config-directory-prefix/wisp/wisp.conf".to_string(),
        )]);
        for line in paths.lines() {
            assert!(display_width(line) <= 52);
        }
        assert!(!paths.contains("wisp.conf/"));
    }
}
