//! Unified human-readable view renderers across all `wisp` CLI commands.

use wisp_core::config::WispConfig;
use wisp_proto::{ChildStatus, DaemonStatus, DoctorReport, ModelProfile, SessionSummary};

use super::layout::{
    KvRow, TableCell, TableCol, TableRowSpec, collapse_cpu_ids, format_u64, push_kv_block,
    render_ratio_bar, render_table_or_cards, section_banner, status_lines, tone_for_mem_pct,
    wrap_plain,
};
use super::{UiContext, style_bold, style_err, style_muted, style_ok, style_title, style_warn};
use crate::output::{ConfigBackendView, ConfigShowReport, StatusTone};

impl UiContext {
    /// Render a uniform action or status report with section banner, status dot, and aligned KV rows.
    #[must_use]
    pub fn render_action_block(
        &self,
        title: &str,
        tone: StatusTone,
        headline: &str,
        rows: &[(&str, String)],
    ) -> String {
        let mut lines = vec![section_banner(self, title)];
        lines.extend(status_lines(self, tone, headline));
        let kv_rows: Vec<KvRow<'_>> = rows
            .iter()
            .map(|(k, v)| KvRow::plain(k, v.as_str()))
            .collect();
        push_kv_block(self, &mut lines, &kv_rows);
        lines.join("\n")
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

        lines.push(section_banner(
            self,
            &format!("wisp doctor {} System", g.bullet),
        ));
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
        let mem_styled = format!(
            "{} / {} MiB free ({pct}%)  {}",
            format_u64(h.available_ram_mib),
            format_u64(h.total_ram_mib),
            self.style(false, tone_for_mem_pct(pct), &format!("[{ram_bar}]"))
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
        let simd = if h.simd_features.is_empty() {
            "baseline".to_string()
        } else {
            h.simd_features.join(", ")
        };

        let sys_rows = vec![
            KvRow::plain("Platform", platform),
            if max_w >= 58 {
                KvRow::styled("Memory", mem_plain, mem_styled)
            } else {
                KvRow::plain("Memory", mem_plain)
            },
            KvRow::plain("CPUs", cpu_summary),
            KvRow::plain("SIMD", simd),
        ];
        push_kv_block(self, &mut lines, &sys_rows);

        lines.push(String::new());
        lines.push(section_banner(self, "Backend & Harness"));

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
        let fast_url = config.fast_backend_url();
        let sidecar = fast_url.as_deref().unwrap_or("-");
        let policy_summary = [
            format!(
                "profile={} (os_cores={reserved_os})",
                config.active_mode_name()
            ),
            format!("mode={}", config.orchestrator.mode),
            format!("lifeline={}", config.orchestrator.child_lifeline),
            format!("ide={}", config.ide.adapter),
            format!("slot={}", config.models.primary_slot),
            format!("warmup={}", config.models.warmup),
            format!("reserve={} MiB", format_u64(eff_reserve)),
            format!(
                "swap_cap={} MiB",
                format_u64(config.resources.max_swap_used_mib)
            ),
        ]
        .join(&format!(" {} ", g.bullet));

        let mut backend_rows = vec![
            KvRow::styled("Primary", backend_plain, backend_styled),
            KvRow::plain("Sidecar", sidecar),
        ];
        if let Some(err) = &report.backend_error {
            backend_rows.push(KvRow::styled(
                "Error",
                err.clone(),
                self.style(false, style_err(), err),
            ));
        }
        backend_rows.push(KvRow::plain("Policy", policy_summary));
        backend_rows.push(KvRow::plain("Profile", config.active_profile_description()));
        backend_rows.push(KvRow::plain("Store", config.db_path.display().to_string()));
        push_kv_block(self, &mut lines, &backend_rows);

        lines.push(String::new());
        lines.push(section_banner(
            self,
            &format!("Models ({})", report.models.len()),
        ));
        if report.models.is_empty() {
            lines.extend(status_lines(self, StatusTone::Muted, "none discovered"));
        } else {
            self.render_models_section(&mut lines, &report.models, p);
        }

        lines.push(String::new());
        lines.push(section_banner(self, "Adaptive Governor"));
        let threads = format!(
            "{} compute {} {} subagent ({}) {} {} build jobs",
            p.inference_threads,
            g.bullet,
            p.subagent_threads,
            p.subagent_mode,
            g.bullet,
            p.max_build_jobs
        );
        let window = format!(
            "{} ctx {} {} prompt tok {} {} max tools",
            format_u64(u64::from(p.max_num_ctx)),
            g.bullet,
            format_u64(u64::from(p.token_budget.total())),
            g.bullet,
            p.max_tools_exposed
        );
        let residency = format!(
            "residency={} {} gate={}",
            p.residency_policy, g.bullet, p.concurrency_gate
        );
        let fast_m = p.selected_fast_model.as_deref().unwrap_or("-");
        let think_m = p.selected_think_model.as_deref().unwrap_or("-");
        let routing_plain = format!("fast={fast_m} {} think={think_m}", g.bullet);
        let routing_styled = format!(
            "fast={} {} think={}",
            self.style(false, style_warn(), fast_m),
            g.bullet,
            self.style(false, style_ok(), think_m)
        );

        let gov_rows = vec![
            KvRow::plain("Threads", threads),
            KvRow::plain("Context", window),
            KvRow::plain("Memory", residency),
            KvRow::styled("Routing", routing_plain, routing_styled),
        ];
        push_kv_block(self, &mut lines, &gov_rows);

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
        let class_w = 7;
        let size_w = 10;
        let quant_w = 8;
        let ctx_w = 7;
        let tools_w = 5;
        let gaps = 10;
        let model_w = max_w
            .saturating_sub(2 + class_w + size_w + quant_w + ctx_w + tools_w + gaps)
            .max(12);

        let cols = [
            TableCol {
                header: "MODEL",
                width: model_w,
            },
            TableCol {
                header: "CLASS",
                width: class_w,
            },
            TableCol {
                header: "SIZE",
                width: size_w,
            },
            TableCol {
                header: "QUANT",
                width: quant_w,
            },
            TableCol {
                header: "CTX",
                width: ctx_w,
            },
            TableCol {
                header: "TOOLS",
                width: tools_w,
            },
        ];

        let rows: Vec<TableRowSpec> = models
            .iter()
            .map(|m| {
                let badge = model_role_badge(&m.name, profile);
                let name_with_badge = format!("{}{}", m.name, badge);
                let quant = m.quantization.as_deref().unwrap_or("-");
                let ctx_str = m
                    .max_ctx_trained
                    .map_or_else(|| "-".to_string(), |c| format_u64(u64::from(c)));
                let size_str = format!("{} MiB", format_u64(m.size_mib));
                let tools_plain = if m.supports_tools { "yes" } else { "no" };
                let tools_styled = if m.supports_tools {
                    self.style(false, style_ok(), tools_plain)
                } else {
                    self.style(false, style_muted(), tools_plain)
                };
                TableRowSpec {
                    card_title: format!("{} {}{}", g.dot, m.name, badge),
                    card_meta: format!(
                        "class={} {} {:.1}B {} {size_str} {} quant={quant} {} ctx={ctx_str} {} tools={tools_plain}",
                        m.class, g.bullet, m.param_billions, g.bullet, g.bullet, g.bullet, g.bullet
                    ),
                    cells: vec![
                        TableCell::bold(name_with_badge),
                        TableCell::plain(m.class.to_string()),
                        TableCell::plain(size_str),
                        TableCell::plain(quant),
                        TableCell::plain(ctx_str),
                        TableCell::styled(tools_plain, tools_styled),
                    ],
                }
            })
            .collect();

        render_table_or_cards(self, lines, &cols, &rows);
    }

    /// Render `wisp ping` status fitted to terminal width.
    #[must_use]
    pub fn render_ping(&self, status: &DaemonStatus, rtt_ms: f64) -> String {
        let g = self.glyphs();
        let headline = format!(
            "wispd alive {} rtt {rtt_ms:.2}ms {} pid {} {} rss {:.1} MiB {} up {}s",
            g.bullet, g.bullet, status.pid, g.bullet, status.rss_mib, g.bullet, status.uptime_secs
        );
        let compute = format!(
            "{} threads {} {} subagent ({}) {} ctx {}",
            status.profile.inference_threads,
            g.bullet,
            status.profile.subagent_threads,
            status.profile.subagent_mode,
            g.bullet,
            format_u64(u64::from(status.profile.max_num_ctx)),
        );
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

        self.render_action_block(
            "wisp ping",
            StatusTone::Ok,
            &headline,
            &[
                ("Socket", status.socket_path.clone()),
                ("Compute", compute),
                ("Policy", policy),
            ],
        )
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

    /// Render `wisp child status` / `wisp child release` table or cards cleanly.
    #[must_use]
    pub fn render_children(&self, children: &[ChildStatus]) -> String {
        let mut lines = vec![section_banner(
            self,
            &format!("wisp child ({})", children.len()),
        )];
        if children.is_empty() {
            lines.extend(status_lines(
                self,
                StatusTone::Muted,
                "no active or waiting child workers",
            ));
            return lines.join("\n");
        }

        let g = self.glyphs();
        let max_w = self.layout_width();
        let compact_table = max_w < 96;

        let cols = if compact_table {
            let id_w = 12;
            let model_w = 14;
            let state_w = 7;
            let life_w = 12;
            let fixed = 2 + id_w + model_w + state_w + life_w + 8;
            let ep_w = max_w.saturating_sub(fixed).max(12);
            vec![
                TableCol {
                    header: "CHILD",
                    width: id_w,
                },
                TableCol {
                    header: "MODEL",
                    width: model_w,
                },
                TableCol {
                    header: "STATE",
                    width: state_w,
                },
                TableCol {
                    header: "LIFELINE",
                    width: life_w,
                },
                TableCol {
                    header: "ENDPOINT",
                    width: ep_w,
                },
            ]
        } else {
            let id_w = 13;
            let role_w = 11;
            let model_w = 18;
            let state_w = 7;
            let life_w = 16;
            let pid_w = 6;
            let idle_w = 5;
            let fixed = 2 + id_w + role_w + model_w + state_w + life_w + pid_w + idle_w + 14;
            let ep_w = max_w.saturating_sub(fixed).max(10);
            vec![
                TableCol {
                    header: "CHILD",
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
                    header: "STATE",
                    width: state_w,
                },
                TableCol {
                    header: "LIFELINE",
                    width: life_w,
                },
                TableCol {
                    header: "PID",
                    width: pid_w,
                },
                TableCol {
                    header: "IDLE",
                    width: idle_w,
                },
                TableCol {
                    header: "ENDPOINT",
                    width: ep_w,
                },
            ]
        };

        let rows: Vec<TableRowSpec> = children
            .iter()
            .map(|c| {
                let state = if c.waiting_for_user {
                    "waiting"
                } else {
                    "active"
                };
                let state_styled = if c.waiting_for_user {
                    self.style(false, style_warn(), state)
                } else {
                    self.style(false, style_ok(), state)
                };
                let pid_str = c
                    .managed_pid
                    .map_or_else(|| "-".to_string(), |p| p.to_string());
                let idle_str = format!("{}s", c.idle_secs);
                let cells = if compact_table {
                    vec![
                        TableCell::bold(&c.child_id),
                        TableCell::plain(&c.model),
                        TableCell::styled(state, state_styled),
                        TableCell::plain(c.lifeline.to_string()),
                        TableCell::plain(&c.endpoint),
                    ]
                } else {
                    vec![
                        TableCell::bold(&c.child_id),
                        TableCell::plain(&c.role),
                        TableCell::plain(&c.model),
                        TableCell::styled(state, state_styled),
                        TableCell::plain(c.lifeline.to_string()),
                        TableCell::plain(pid_str.clone()),
                        TableCell::plain(idle_str.clone()),
                        TableCell::plain(&c.endpoint),
                    ]
                };
                TableRowSpec {
                    card_title: format!(
                        "{} {} [{}] {} {}",
                        g.arrow, c.child_id, c.role, g.bullet, c.model
                    ),
                    card_meta: format!(
                        "state={state} {} lifeline={} {} pid={pid_str} {} idle={idle_str} {} {}",
                        g.bullet, c.lifeline, g.bullet, g.bullet, g.bullet, c.endpoint
                    ),
                    cells,
                }
            })
            .collect();

        render_table_or_cards(self, &mut lines, &cols, &rows);
        lines.join("\n")
    }

    /// Render aligned configuration paths for `wisp config path`.
    #[must_use]
    pub fn render_config_paths(&self, rows: &[(&str, String)]) -> String {
        let mut lines = vec![section_banner(self, "wisp config path")];
        let kv_rows: Vec<KvRow<'_>> = rows
            .iter()
            .map(|(k, v)| KvRow::plain(k, v.as_str()))
            .collect();
        push_kv_block(self, &mut lines, &kv_rows);
        lines.join("\n")
    }

    /// Render the complete explicit configuration report for `wisp config show`.
    #[must_use]
    pub fn render_config_show(&self, cfg: &ConfigShowReport) -> String {
        let g = self.glyphs();
        let mut lines = vec![section_banner(
            self,
            &format!("wisp config show {} Profile", g.bullet),
        )];
        let gate_str = cfg
            .active_mode
            .concurrency_gate
            .as_deref()
            .unwrap_or("auto");
        let mode_summary = format!(
            "os_cores={} {} min_ram={} MiB {} max_ram={}% {} max_threads={} {} max_ctx={} {} nice={} {} daemon_threads={} {} gate={gate_str}",
            cfg.active_mode
                .os_reserved_cores
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.active_mode
                .min_avail_ram_mib
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.active_mode.max_ram_pct.unwrap_or(cfg.max_ram_pct),
            g.bullet,
            cfg.active_mode
                .max_threads
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.active_mode
                .max_ctx_cap
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.active_mode.nice_level.unwrap_or(0),
            g.bullet,
            cfg.active_mode.daemon_worker_threads.unwrap_or(1),
            g.bullet,
        );
        push_kv_block(
            self,
            &mut lines,
            &[
                KvRow::plain("Active", cfg.profile.as_str()),
                KvRow::plain("Meaning", cfg.profile_description.as_str()),
                KvRow::plain("Resolved", mode_summary),
            ],
        );

        lines.push(String::new());
        lines.push(section_banner(self, "Backends"));
        let mut backend_rows = vec![
            KvRow::plain("Primary", format_backend_summary(&cfg.backend, g.bullet)),
            KvRow::plain(
                "Primary Paths",
                format!(
                    "chat={} {} models={} {} health={}",
                    cfg.backend.chat_path,
                    g.bullet,
                    cfg.backend.models_path,
                    g.bullet,
                    cfg.backend.health_path
                ),
            ),
        ];
        if let Some(ref fb) = cfg.fast_backend {
            backend_rows.push(KvRow::plain("Fast", format_backend_summary(fb, g.bullet)));
        } else {
            backend_rows.push(KvRow::plain("Fast", "- (not configured)"));
        }
        push_kv_block(self, &mut lines, &backend_rows);

        lines.push(String::new());
        lines.push(section_banner(self, "Models, Resources & Agent"));
        let models_line = format!(
            "tier={} {} think={} {} fast={} {} threads={} {} ctx={} {} warmup={} {} slot={}",
            cfg.default_tier,
            g.bullet,
            cfg.think_model.as_deref().unwrap_or("auto"),
            g.bullet,
            cfg.fast_model.as_deref().unwrap_or("auto"),
            g.bullet,
            cfg.threads
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.num_ctx
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.warmup,
            g.bullet,
            cfg.primary_slot,
        );
        let res_line = format!(
            "os_cores={} {} min_ram={} MiB {} max_ram={}% {} swap_cap={} MiB {} subagent={}",
            cfg.os_reserved_cores,
            g.bullet,
            cfg.min_avail_ram_mib,
            g.bullet,
            cfg.max_ram_pct,
            g.bullet,
            cfg.max_swap_used_mib,
            g.bullet,
            cfg.subagent_mode,
        );
        let agent_line = format!(
            "max_steps={} {} auto_approve={} {} compact_at={} {} harness={} {} orch={} {} lifeline={}",
            cfg.max_steps,
            g.bullet,
            cfg.auto_approve,
            g.bullet,
            cfg.compaction_trigger_tokens
                .map_or_else(|| "auto".to_string(), |v| v.to_string()),
            g.bullet,
            cfg.default_harness.as_deref().unwrap_or("-"),
            g.bullet,
            cfg.orchestration_mode,
            g.bullet,
            cfg.child_lifeline,
        );
        let policy_line = format!(
            "tools_timeout={}s {} auto_verify={} {} lsp_diag={} {} ide={} {} sandbox_caps=[{}]",
            cfg.command_timeout_secs,
            g.bullet,
            cfg.auto_verify,
            g.bullet,
            cfg.lsp_diagnostics,
            g.bullet,
            cfg.ide_adapter,
            g.bullet,
            cfg.sandbox_capabilities.join(", "),
        );
        push_kv_block(
            self,
            &mut lines,
            &[
                KvRow::plain("Models", models_line),
                KvRow::plain("Resources", res_line),
                KvRow::plain("Agent", agent_line),
                KvRow::plain("Policy", policy_line),
                KvRow::plain("Init Lua", cfg.init_lua.as_str()),
            ],
        );

        lines.push(String::new());
        lines.push(section_banner(
            self,
            &format!("Available Modes ({})", cfg.modes.len()),
        ));
        let mode_rows: Vec<KvRow<'_>> = cfg
            .modes
            .iter()
            .map(|(name, spec)| {
                let desc = spec
                    .description
                    .as_deref()
                    .unwrap_or("Custom mode without description");
                KvRow::plain(name.as_str(), desc)
            })
            .collect();
        push_kv_block(self, &mut lines, &mode_rows);

        lines.join("\n")
    }

    /// Render `wisp reload` summary cleanly.
    #[must_use]
    pub fn render_reload(&self, hooks: usize, tools: usize, harnesses: &[String]) -> String {
        let harness_str = if harnesses.is_empty() {
            "-".to_string()
        } else {
            harnesses.join(", ")
        };
        self.render_action_block(
            "wisp reload",
            StatusTone::Ok,
            "reloaded config + Lua",
            &[
                ("Hooks", hooks.to_string()),
                ("Tools", tools.to_string()),
                ("Harnesses", harness_str),
            ],
        )
    }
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

fn format_backend_summary(b: &ConfigBackendView, bullet: &str) -> String {
    let model = b.model.as_deref().unwrap_or("auto");
    format!(
        "{} ({}) {bullet} model={model} {bullet} auth={} {bullet} tools={}",
        b.kind, b.url, b.auth, b.supports_tools
    )
}
