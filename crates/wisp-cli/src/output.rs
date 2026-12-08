//! Unified JSON and human-readable CLI output pipeline for `wisp`.

use anyhow::Result;
use serde::Serialize;
use wisp_core::config::WispConfig;
use wisp_proto::{ChildStatus, DaemonStatus, DoctorReport, SessionSummary};

use crate::ui::UiContext;

/// Shared output sink routing every non-streaming command through `--json` or [`UiContext`].
pub(crate) struct CliOutput {
    pub(crate) as_json: bool,
    pub(crate) ui: UiContext,
}

impl CliOutput {
    /// Emit `item` as pretty JSON (when `--json` is set) or via its human [`Renderable`] view.
    pub(crate) fn emit<T: Serialize + Renderable>(&self, item: &T) -> Result<()> {
        if self.as_json {
            println!("{}", serde_json::to_string_pretty(item)?);
        } else {
            println!("{}", item.render_human(&self.ui));
        }
        Ok(())
    }
}

/// Trait implemented by all CLI response models so human and JSON output stay in lockstep.
pub(crate) trait Renderable {
    fn render_human(&self, ui: &UiContext) -> String;
}

/// Status tone for action headers and summary rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatusTone {
    Ok,
    Warn,
    Muted,
}

/// Report emitted by `wisp doctor`.
pub(crate) struct DoctorView<'a> {
    pub(crate) config: &'a WispConfig,
    pub(crate) report: &'a DoctorReport,
}

impl Serialize for DoctorView<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.report.serialize(serializer)
    }
}

impl Renderable for DoctorView<'_> {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_doctor(self.config, self.report)
    }
}

/// Report emitted by `wisp ping`.
#[derive(Debug, Serialize)]
pub(crate) struct PingReport {
    pub(crate) rtt_ms: f64,
    pub(crate) status: DaemonStatus,
}

impl Renderable for PingReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_ping(&self.status, self.rtt_ms)
    }
}

/// Report emitted by `wisp reload`.
#[derive(Debug, Serialize)]
pub(crate) struct ReloadReport {
    pub(crate) hooks: usize,
    pub(crate) tools: usize,
    pub(crate) harnesses: Vec<String>,
}

impl Renderable for ReloadReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_reload(self.hooks, self.tools, &self.harnesses)
    }
}

/// Report emitted by `wisp daemon --detach`.
#[derive(Debug, Serialize)]
pub(crate) struct DaemonDetachedReport {
    pub(crate) status: &'static str,
    pub(crate) socket: String,
}

impl Renderable for DaemonDetachedReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_action_block(
            "wisp daemon",
            StatusTone::Ok,
            "wispd listening",
            &[("Socket", self.socket.clone())],
        )
    }
}

/// Report emitted by `wisp config path`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigPathsReport {
    pub(crate) wisp_conf: String,
    pub(crate) init_lua: String,
    pub(crate) trust: String,
    pub(crate) sessions: String,
    pub(crate) socket: String,
}

impl Renderable for ConfigPathsReport {
    fn render_human(&self, ui: &UiContext) -> String {
        let rows = [
            ("wisp.conf", self.wisp_conf.clone()),
            ("init.lua", self.init_lua.clone()),
            ("trust", self.trust.clone()),
            ("sessions", self.sessions.clone()),
            ("socket", self.socket.clone()),
        ];
        ui.render_config_paths(&rows)
    }
}

/// Outcome for one generated starter config file in `wisp config init`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigFileInitStatus {
    pub(crate) name: &'static str,
    pub(crate) path: String,
    pub(crate) status: &'static str,
}

/// Report emitted by `wisp config init`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigInitReport {
    pub(crate) files: Vec<ConfigFileInitStatus>,
}

impl Renderable for ConfigInitReport {
    fn render_human(&self, ui: &UiContext) -> String {
        let mut any_existing = false;
        let rows: Vec<(&str, String)> = self
            .files
            .iter()
            .map(|f| {
                if f.status == "exists" {
                    any_existing = true;
                }
                (f.name, format!("{} ({})", f.path, f.status))
            })
            .collect();
        let tone = if any_existing {
            StatusTone::Warn
        } else {
            StatusTone::Ok
        };
        let summary = if any_existing {
            "starter config checked (pass --force to overwrite existing)"
        } else {
            "initialized starter config"
        };
        ui.render_action_block("wisp config init", tone, summary, &rows)
    }
}

/// Report emitted by `wisp server cmd`.
#[derive(Debug, Serialize)]
pub(crate) struct ServerCmdReport {
    pub(crate) target: &'static str,
    pub(crate) endpoint: String,
    pub(crate) program: String,
    pub(crate) args: Vec<String>,
    pub(crate) command: String,
}

impl Renderable for ServerCmdReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_action_block(
            "wisp server cmd",
            StatusTone::Ok,
            &format!("target {}", self.target),
            &[
                ("Endpoint", self.endpoint.clone()),
                ("Command", self.command.clone()),
            ],
        )
    }
}

/// Report emitted by `wisp server start` / `wisp server stop`.
#[derive(Debug, Serialize)]
pub(crate) struct ServerLifecycleReport {
    pub(crate) action: &'static str,
    pub(crate) target: &'static str,
    pub(crate) status: &'static str,
    pub(crate) pid: Option<u32>,
    pub(crate) endpoint: Option<String>,
    pub(crate) pid_file: String,
}

impl Renderable for ServerLifecycleReport {
    fn render_human(&self, ui: &UiContext) -> String {
        let (tone, headline) = match (self.action, self.status) {
            ("start", _) => (StatusTone::Ok, format!("started {}", self.target)),
            ("stop", "stopped") => (StatusTone::Ok, format!("stopped {}", self.target)),
            ("stop", "stale_cleared") => (
                StatusTone::Warn,
                format!("cleared stale {} pid file", self.target),
            ),
            _ => (
                StatusTone::Muted,
                format!("no managed {} server running", self.target),
            ),
        };
        let mut rows: Vec<(&str, String)> = Vec::new();
        if let Some(pid) = self.pid {
            rows.push(("PID", pid.to_string()));
        }
        if let Some(ref ep) = self.endpoint {
            rows.push(("Endpoint", ep.clone()));
        }
        rows.push(("PID file", self.pid_file.clone()));
        let title = format!("wisp server {}", self.action);
        ui.render_action_block(&title, tone, &headline, &rows)
    }
}

/// Report emitted by `wisp trust`.
#[derive(Debug, Serialize)]
pub(crate) struct TrustReport {
    pub(crate) path: String,
    pub(crate) sha256: String,
}

impl Renderable for TrustReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_action_block(
            "wisp trust",
            StatusTone::Ok,
            "trusted workspace Lua script",
            &[
                ("Path", self.path.clone()),
                ("SHA-256", self.sha256.clone()),
            ],
        )
    }
}

/// Report emitted by `wisp child status` / `wisp child release`.
pub(crate) struct ChildListReport {
    pub(crate) daemon_running: bool,
    pub(crate) children: Vec<ChildStatus>,
}

impl Serialize for ChildListReport {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.children.serialize(serializer)
    }
}

impl Renderable for ChildListReport {
    fn render_human(&self, ui: &UiContext) -> String {
        if !self.daemon_running {
            return ui.render_action_block(
                "wisp child",
                StatusTone::Muted,
                "no active or waiting child workers (daemon not running)",
                &[],
            );
        }
        ui.render_children(&self.children)
    }
}

/// Report emitted by `wisp sessions` / `wisp sessions list`.
pub(crate) struct SessionsListReport {
    pub(crate) sessions: Vec<SessionSummary>,
}

impl Serialize for SessionsListReport {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.sessions.serialize(serializer)
    }
}

impl Renderable for SessionsListReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_sessions(&self.sessions)
    }
}

/// Report emitted by `wisp sessions show <SESSION_ID>`.
pub(crate) struct SessionTranscriptReport {
    pub(crate) session_id: String,
    pub(crate) lines: Vec<String>,
}

impl Serialize for SessionTranscriptReport {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.lines.serialize(serializer)
    }
}

impl Renderable for SessionTranscriptReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_session_transcript(&self.session_id, &self.lines)
    }
}
