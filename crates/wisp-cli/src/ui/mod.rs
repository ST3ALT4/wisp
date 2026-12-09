//! Responsive, terminal-width-aware CLI formatting helpers for `wisp`.

mod bootstrap;
mod layout;
mod stream;
mod views;

use anstyle::{AnsiColor, Effects, Style};
use clap::ValueEnum;

pub(crate) use self::bootstrap::run_interactive_bootstrap;
use self::layout::{detect_terminal_width, detect_unicode_support, resolve_stdout_stderr_color};

#[cfg(test)]
pub(crate) use self::layout::{collapse_cpu_ids, display_width, truncate_display};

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
pub(super) struct Glyphs {
    pub(super) rule: char,
    pub(super) dot: &'static str,
    pub(super) arrow: &'static str,
    pub(super) bullet: &'static str,
    pub(super) ellipsis: &'static str,
    pub(super) fill: char,
    pub(super) empty: char,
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
        let (stdout_color, stderr_color) = resolve_stdout_stderr_color(color_mode);
        let unicode = detect_unicode_support();
        Self {
            width,
            stdout_color,
            stderr_color,
            unicode,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_dims(width: usize, color: bool, unicode: bool) -> Self {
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

    pub(super) fn glyphs(&self) -> Glyphs {
        Glyphs::for_mode(self.unicode)
    }

    pub(super) fn style(&self, to_stderr: bool, style: Style, text: &str) -> String {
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
}

pub(super) fn style_title() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Cyan.into()))
        .effects(Effects::BOLD)
}

pub(super) fn style_bold() -> Style {
    Style::new().effects(Effects::BOLD)
}

pub(super) fn style_muted() -> Style {
    Style::new().effects(Effects::DIMMED)
}

pub(super) fn style_ok() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Green.into()))
        .effects(Effects::BOLD)
}

pub(super) fn style_warn() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Yellow.into()))
        .effects(Effects::BOLD)
}

pub(super) fn style_err() -> Style {
    Style::new()
        .fg_color(Some(AnsiColor::Red.into()))
        .effects(Effects::BOLD)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use wisp_core::config::WispConfig;
    use wisp_proto::{
        AdaptiveProfile, BackendKind, ChildLifelinePolicy, ChildStatus, ConcurrencyGate,
        DaemonStatus, DoctorReport, HostCapabilities, ModelClass, ModelProfile, ModelTier,
        PROTOCOL_VERSION, ResidencyPolicy, SessionSummary, SubagentSchedulingMode, TokenBudget,
    };

    use super::*;
    use crate::output::{
        ChildListReport, ConfigFileInitStatus, ConfigInitReport, ConfigPathsReport,
        DaemonDetachedReport, PingReport, ReloadReport, Renderable, ServerCmdReport,
        ServerLifecycleReport, SessionTranscriptReport, TrustReport,
    };

    fn sample_doctor() -> (WispConfig, DoctorReport) {
        let mut cfg = WispConfig {
            db_path: PathBuf::from("/tmp/wisp-sessions/history"),
            ..Default::default()
        };
        let mut fb = wisp_core::config::BackendConfig::fast_default();
        fb.url = Some("http://100.64.0.9:8081".to_string());
        cfg.fast_backend = Some(fb);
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
    fn all_views_fit_narrow_standard_and_wide_terminals_without_ansi_when_disabled() {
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
        let ping = PingReport {
            rtt_ms: 1.23,
            status: DaemonStatus {
                pid: 999,
                rss_mib: 14.5,
                socket_path: "/run/user/1000/wisp.sock".to_string(),
                protocol_version: PROTOCOL_VERSION,
                uptime_secs: 42,
                host: report.host.clone(),
                profile: report.profile.clone(),
            },
        };
        let reload = ReloadReport {
            hooks: 3,
            tools: 2,
            harnesses: vec!["quick_ask".to_string(), "tdd_loop".to_string()],
        };
        let srv_cmd = ServerCmdReport {
            target: "llama",
            endpoint: "unix:///run/user/1000/wisp-llama.sock".to_string(),
            program: "taskset".to_string(),
            args: vec!["-c".to_string(), "0-4".to_string()],
            command: "taskset -c 0-4 llama-server -m /very/long/path/to/models/qwen3-4b.gguf"
                .to_string(),
        };
        let transcript = SessionTranscriptReport {
            session_id: "12345678-abcd-efgh".to_string(),
            lines: vec![
                "# session=12345678".to_string(),
                "[prompt] Refactor CLI output format consistently".to_string(),
            ],
        };
        let trust = TrustReport {
            path: "/home/ani/projects/wisp/.wisp/init.lua".to_string(),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_string(),
        };

        for width in [48usize, 72, 80, 120] {
            let ui = UiContext::with_dims(width, false, true);
            for rendered in [
                ui.render_doctor(&cfg, &report),
                ui.render_sessions(&sessions),
                ui.render_children(&children),
                ping.render_human(&ui),
                reload.render_human(&ui),
                srv_cmd.render_human(&ui),
                transcript.render_human(&ui),
                trust.render_human(&ui),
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
            "init.lua",
            "/tmp/very-long-config-directory-prefix/wisp/init.lua".to_string(),
        )]);
        for line in paths.lines() {
            assert!(display_width(line) <= 52);
        }
        assert!(!paths.contains("init.lua/"));
    }

    #[test]
    fn all_report_types_serialize_clean_json() -> Result<(), Box<dyn std::error::Error>> {
        let items: Vec<serde_json::Value> = vec![
            serde_json::to_value(DaemonDetachedReport {
                status: "listening",
                socket: "/tmp/wisp.sock".to_string(),
            })?,
            serde_json::to_value(ConfigPathsReport {
                init_lua: "a".to_string(),
                lua_dir: "b".to_string(),
                profiles_lua: "c".to_string(),
                meta_lua: "d".to_string(),
                luarc_json: "e".to_string(),
                trust: "f".to_string(),
                sessions: "g".to_string(),
                socket: "h".to_string(),
            })?,
            serde_json::to_value(ConfigInitReport {
                files: vec![ConfigFileInitStatus {
                    name: "init.lua",
                    path: "a".to_string(),
                    status: "wrote",
                }],
            })?,
            serde_json::to_value(ServerLifecycleReport {
                action: "start",
                target: "llama",
                status: "started",
                pid: Some(100),
                endpoint: Some("unix:///tmp/l.sock".to_string()),
                pid_file: "/tmp/l.pid".to_string(),
            })?,
            serde_json::to_value(ChildListReport {
                daemon_running: false,
                children: Vec::new(),
            })?,
        ];
        assert_eq!(items.len(), 5);
        assert_eq!(items[4], serde_json::json!([]));
        Ok(())
    }

    #[test]
    fn config_show_report_renders_profile_description_and_redacts_api_keys()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = wisp_core::config::WispConfig::default();
        cfg.backend.kind = wisp_proto::BackendKind::OpenAi;
        cfg.backend.url = Some("https://api.openai.com/v1".to_string());
        cfg.backend.model = Some("gpt-4o-mini".to_string());
        cfg.backend.api_key = Some("sk-secret-literal".to_string());
        let report = crate::commands::config::build_config_show_report(
            &cfg,
            std::path::Path::new("/tmp/init.lua"),
        );
        let ui = UiContext::with_dims(100, false, false);
        let rendered = crate::output::Renderable::render_human(&report, &ui);
        assert!(rendered.contains("daily_driver"));
        assert!(rendered.contains("redacted"));
        assert!(!rendered.contains("sk-secret-literal"));
        let json = serde_json::to_value(&report)?;
        assert_eq!(json["profile"], "daily_driver");
        assert_eq!(json["backend"]["auth"], "literal (redacted)");
        Ok(())
    }
}
