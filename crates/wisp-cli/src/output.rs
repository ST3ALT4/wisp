//! Unified JSON and human-readable CLI output pipeline for `wisp`.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Write};

use anyhow::Result;
use serde::Serialize;
use wisp_core::config::{BackendConfig, WispConfig};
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
            sayln!("{}", serde_json::to_string_pretty(item)?)
        } else {
            sayln!("{}", item.render_human(&self.ui))
        }
    }
}

/// Exit status of a program that `SIGPIPE` stopped, as shells report it.
const SIGPIPE_STATUS: i32 = 128 + 13;

/// Write to stdout and flush. A closed pipe ends the program, as it does for other commands.
pub(crate) fn write_stdout(text: fmt::Arguments<'_>) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match stdout.write_fmt(text).and_then(|()| stdout.flush()) {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => std::process::exit(SIGPIPE_STATUS),
        done => Ok(done?),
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
    Error,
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

/// Report emitted by `wisp status`.
#[derive(Debug, Serialize)]
pub(crate) struct StatusReport {
    pub(crate) running: bool,
    pub(crate) rtt_ms: Option<f64>,
    pub(crate) daemon: Option<DaemonStatus>,
    pub(crate) children: Vec<ChildStatus>,
}

impl StatusReport {
    /// Report for when no daemon is listening.
    pub(crate) const fn not_running() -> Self {
        Self {
            running: false,
            rtt_ms: None,
            daemon: None,
            children: Vec::new(),
        }
    }
}

impl Renderable for StatusReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_status(self)
    }
}

/// Report emitted by `wisp daemon stop`.
#[derive(Debug, Serialize)]
pub(crate) struct DaemonStopReport {
    pub(crate) stopped: bool,
}

impl Renderable for DaemonStopReport {
    fn render_human(&self, ui: &UiContext) -> String {
        if self.stopped {
            ui.render_line(StatusTone::Ok, "wispd stopped")
        } else {
            ui.render_line(StatusTone::Muted, "wispd not running")
        }
    }
}

/// Report emitted by `wisp daemon reload`.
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

/// Report emitted by `wisp daemon start --detach`.
#[derive(Debug, Serialize)]
pub(crate) struct DaemonDetachedReport {
    pub(crate) status: &'static str,
    pub(crate) socket: String,
}

impl Renderable for DaemonDetachedReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_line(
            StatusTone::Ok,
            &format!("wispd listening on {}", self.socket),
        )
    }
}

/// Report emitted by `wisp config path`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigPathsReport {
    pub(crate) init_lua: String,
    pub(crate) lua_dir: String,
    pub(crate) plugin_dir: String,
    pub(crate) meta_lua: String,
    pub(crate) luarc_json: String,
    pub(crate) trust: String,
    pub(crate) sessions: String,
    pub(crate) socket: String,
}

impl Renderable for ConfigPathsReport {
    fn render_human(&self, ui: &UiContext) -> String {
        let rows = [
            ("init.lua", self.init_lua.clone()),
            ("lua_dir", self.lua_dir.clone()),
            ("plugin", self.plugin_dir.clone()),
            ("wisp_meta.lua", self.meta_lua.clone()),
            (".luarc.json", self.luarc_json.clone()),
            ("trust", self.trust.clone()),
            ("sessions", self.sessions.clone()),
            ("socket", self.socket.clone()),
        ];
        ui.render_config_paths(&rows)
    }
}

/// Outcome for one generated starter config/LuaLS file in `wisp config init`.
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
        let any_wrote = self.files.iter().any(|f| f.status == "wrote");
        let (tone, summary) = if any_wrote {
            (StatusTone::Ok, "config ready")
        } else {
            (
                StatusTone::Warn,
                "config already exists (--force to overwrite)",
            )
        };
        let dir = self
            .files
            .first()
            .and_then(|f| std::path::Path::new(&f.path).parent())
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let mut rows: Vec<(&str, String)> = vec![("dir", dir)];
        rows.extend(self.files.iter().map(|f| (f.name, f.status.to_string())));
        ui.render_action_block(tone, summary, &rows)
    }
}

/// Secret-redacted summary of a configured backend in `wisp config show`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigBackendView {
    pub(crate) kind: String,
    pub(crate) url: String,
    pub(crate) model: Option<String>,
    pub(crate) auth: String,
    pub(crate) headers: Vec<String>,
    pub(crate) chat_path: String,
    pub(crate) models_path: String,
    pub(crate) health_path: String,
    pub(crate) supports_tools: bool,
    pub(crate) llama_model: Option<String>,
    pub(crate) llama_auto_start: bool,
    pub(crate) exec_cmd: Option<String>,
    pub(crate) exec_auto_start: bool,
}

impl ConfigBackendView {
    pub(crate) fn from_config(cfg: &BackendConfig) -> Self {
        Self {
            kind: cfg.kind.to_string(),
            url: cfg.effective_url(),
            model: cfg.model.clone(),
            auth: cfg.auth_summary(),
            headers: cfg.headers.keys().cloned().collect(),
            chat_path: cfg.effective_chat_path(),
            models_path: cfg.effective_models_path(),
            health_path: cfg.effective_health_path(),
            supports_tools: cfg.capabilities.supports_tools,
            llama_model: cfg.llama.model.clone(),
            llama_auto_start: cfg.llama.auto_start,
            exec_cmd: cfg.exec.cmd.clone(),
            exec_auto_start: cfg.exec.auto_start,
        }
    }
}

/// Resolved mode parameters and description shown by `wisp config show`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigModeView {
    pub(crate) description: Option<String>,
    pub(crate) reserve_cores: Option<usize>,
    pub(crate) keep_free_ram_mib: Option<u64>,
    pub(crate) max_ram_pct: Option<u64>,
    pub(crate) max_threads: Option<usize>,
    pub(crate) max_ctx: Option<u32>,
    pub(crate) nice_level: Option<i8>,
    pub(crate) daemon_worker_threads: Option<usize>,
    pub(crate) build_jobs: Option<usize>,
}

/// One role binding in `wisp config show`: the `models` key and its resolved endpoint.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigRoleView {
    /// `models` key (`None` when no `models` are declared and the baseline endpoint is used).
    pub(crate) model: Option<String>,
    pub(crate) endpoint: ConfigBackendView,
}

/// Role bindings in `wisp config show`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigRolesView {
    pub(crate) main: ConfigRoleView,
    /// `roles.assistant`.
    pub(crate) assistant: Option<ConfigRoleView>,
    /// Lua-defined roles (`roles.<name>`), by name.
    pub(crate) custom: std::collections::BTreeMap<String, ConfigRoleView>,
}

/// Detected hardware next to the budget wisp will use, for `wisp config show`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigMachineView {
    /// Physical cores detected.
    pub(crate) physical_cores: usize,
    /// Cores wisp prefers for inference (e.g. performance cores).
    pub(crate) preferred_cores: usize,
    /// Total RAM detected (MiB).
    pub(crate) total_ram_mib: u64,
    /// RAM available right now (MiB).
    pub(crate) available_ram_mib: u64,
}

/// One model in `wisp config show`: where it comes from, how it runs, and who uses it.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigModelView {
    /// `models` key (also how roles and `--model` refer to it).
    pub(crate) key: String,
    /// GGUF path for models wisp runs, otherwise `<url> <served name>`.
    pub(crate) source: String,
    /// Context window, when set.
    pub(crate) ctx: Option<u32>,
    /// Decode threads, when set.
    pub(crate) threads: Option<usize>,
    /// Roles that use this model.
    pub(crate) roles: Vec<String>,
    /// Whether wisp starts it with the daemon (`None` for models a server already runs).
    pub(crate) preload: Option<bool>,
}

/// Full resolved configuration emitted by `wisp config show` (`--json` prints every field).
#[derive(Debug, Serialize)]
pub(crate) struct ConfigShowReport {
    pub(crate) profile: String,
    pub(crate) profile_description: String,
    pub(crate) active_mode: ConfigModeView,
    pub(crate) machine: ConfigMachineView,
    pub(crate) roles: ConfigRolesView,
    pub(crate) models: Vec<String>,
    pub(crate) model_details: Vec<ConfigModelView>,
    pub(crate) threads: Option<usize>,
    pub(crate) num_ctx: Option<u32>,
    pub(crate) warmup: bool,
    pub(crate) reserve_cores: usize,
    pub(crate) keep_free_ram_mib: u64,
    pub(crate) max_ram_pct: u64,
    pub(crate) max_swap_used_mib: u64,
    pub(crate) max_mem_stall_pct: u8,
    pub(crate) idle_unload_secs: u64,
    pub(crate) harness_cpus: Option<Vec<usize>>,
    pub(crate) max_steps: Option<u32>,
    pub(crate) auto_approve: bool,
    pub(crate) stop_repeats: bool,
    pub(crate) compaction_trigger_tokens: Option<u32>,
    pub(crate) compaction_trigger_pct: u32,
    pub(crate) compaction_keep_recent: usize,
    pub(crate) compaction_summarizer_on_main: bool,
    pub(crate) continue_with: &'static str,
    pub(crate) default_harness: Option<String>,
    pub(crate) tools_max: Option<usize>,
    pub(crate) tools_enabled: Option<Vec<String>>,
    pub(crate) tools_disabled: Vec<String>,
    pub(crate) command_timeout_secs: u64,
    pub(crate) find_ignore: Vec<String>,
    pub(crate) git_diff_context: u32,
    pub(crate) tool_output_max_pct: f64,
    pub(crate) tool_output_max_kib: usize,
    pub(crate) tool_read_max_kib: usize,
    pub(crate) auto_verify: bool,
    pub(crate) lsp_diagnostics: bool,
    pub(crate) verify_command: Option<String>,
    pub(crate) verify_timeout_secs: u64,
    pub(crate) ide_enabled: bool,
    pub(crate) ide_socket: Option<String>,
    pub(crate) ide_max_diagnostics: usize,
    pub(crate) ide_interactive_approval: bool,
    pub(crate) prompt_system_custom: bool,
    pub(crate) assistant_prompt_custom: bool,
    pub(crate) compaction_prompt_custom: bool,
    pub(crate) prompt_append: Option<String>,
    pub(crate) prompt_user_prefix: Option<String>,
    pub(crate) prompt_user_suffix: Option<String>,
    pub(crate) prompt_stop: Vec<String>,
    pub(crate) lua_capabilities: Vec<String>,
    pub(crate) lua_max_instructions: u32,
    pub(crate) lua_max_memory_kib: usize,
    pub(crate) init_lua: String,
    pub(crate) socket: String,
    pub(crate) sessions: String,
    pub(crate) modes: BTreeMap<String, ConfigModeView>,
}

impl Renderable for ConfigShowReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_config_show(self)
    }
}

/// Report emitted by `wisp server cmd`.
#[derive(Debug, Serialize)]
pub(crate) struct ServerCmdReport {
    pub(crate) target: String,
    pub(crate) endpoint: String,
    pub(crate) program: String,
    pub(crate) args: Vec<String>,
    pub(crate) command: String,
}

impl Renderable for ServerCmdReport {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_action_block(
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
    pub(crate) target: String,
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
        ui.render_action_block(tone, &headline, &rows)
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
            StatusTone::Ok,
            "trusted workspace Lua script",
            &[
                ("Path", self.path.clone()),
                ("SHA-256", self.sha256.clone()),
            ],
        )
    }
}

/// Report emitted by `wisp config check`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigCheckReport {
    /// Whether every checked file is valid.
    pub(crate) ok: bool,
    pub(crate) files: Vec<ConfigFileCheck>,
}

/// Result for one file of `wisp config check`.
#[derive(Debug, Serialize)]
pub(crate) struct ConfigFileCheck {
    pub(crate) file: String,
    /// Why wisp cannot use the file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    /// `models` key that `main` runs on.
    pub(crate) main: Option<String>,
    /// Things that will stop it from working on this machine.
    pub(crate) warnings: Vec<String>,
    /// Settings with consequences the user should agree to before installing the file.
    pub(crate) review: Vec<String>,
}

impl ConfigFileCheck {
    pub(crate) fn rejected(file: String, err: &anyhow::Error) -> Self {
        Self {
            file,
            error: Some(format!("{err:#}")),
            main: None,
            warnings: Vec::new(),
            review: Vec::new(),
        }
    }
}

impl Renderable for ConfigCheckReport {
    fn render_human(&self, ui: &UiContext) -> String {
        let blocks: Vec<String> = self
            .files
            .iter()
            .map(|f| {
                let (tone, headline) = if f.error.is_some() {
                    (StatusTone::Error, "config was rejected")
                } else if f.warnings.is_empty() {
                    (StatusTone::Ok, "config is valid")
                } else {
                    (StatusTone::Warn, "config is valid")
                };
                let mut rows = vec![("File", f.file.clone())];
                rows.extend(f.error.iter().map(|e| ("Error", e.clone())));
                rows.extend(f.main.iter().map(|m| ("Main", m.clone())));
                rows.extend(f.warnings.iter().map(|w| ("Warning", w.clone())));
                rows.extend(f.review.iter().map(|r| ("Review", r.clone())));
                ui.render_action_block(tone, headline, &rows)
            })
            .collect();
        blocks.join("\n\n")
    }
}

/// Report emitted by `wisp undo`.
#[derive(Debug, Serialize)]
pub(crate) struct UndoView {
    pub(crate) session_id: String,
    pub(crate) dry_run: bool,
    #[serde(flatten)]
    pub(crate) report: wisp_core::store::journal::UndoReport,
}

impl UndoView {
    /// Whether nothing had to be left as it was.
    pub(crate) fn complete(&self) -> bool {
        self.report.conflicts.is_empty() && self.report.unrecoverable.is_empty()
    }
}

impl Renderable for UndoView {
    fn render_human(&self, ui: &UiContext) -> String {
        let r = &self.report;
        let (tone, headline) = match (self.dry_run, self.complete()) {
            (true, _) => (StatusTone::Muted, "would undo (dry run)"),
            (false, true) => (StatusTone::Ok, "undone"),
            (false, false) => (StatusTone::Warn, "partly undone"),
        };
        let mut rows = vec![("Session", self.session_id.clone())];
        let list = |v: &[String]| v.join(", ");
        if !r.restored.is_empty() {
            rows.push(("Restored", list(&r.restored)));
        }
        if !r.removed.is_empty() {
            rows.push(("Removed", list(&r.removed)));
        }
        if !r.conflicts.is_empty() {
            rows.push((
                "Changed since",
                format!("{} (kept; --force reverts anyway)", list(&r.conflicts)),
            ));
        }
        if !r.unrecoverable.is_empty() {
            rows.push(("Not kept", list(&r.unrecoverable)));
        }
        ui.render_action_block(tone, headline, &rows)
    }
}

/// Report emitted by `wisp sessions` / `wisp sessions list`.
#[derive(Debug)]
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
#[derive(Debug)]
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

/// Report emitted by `wisp server bench` (`--json` prints every measurement).
#[derive(Debug, Serialize)]
#[serde(transparent)]
pub(crate) struct BenchView(pub(crate) wisp_core::bench::BenchReport);

impl Renderable for BenchView {
    fn render_human(&self, ui: &UiContext) -> String {
        ui.render_bench(&self.0)
    }
}
