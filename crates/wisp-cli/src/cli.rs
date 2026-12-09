//! Command-line argument definitions and value enums for `wisp`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use wisp_proto::{ChildLifelinePolicy, ModelTier, OrchestrationMode, ReasoningEffort};

use crate::ui::CliColorMode;

/// `wisp` — hardware-adaptive CPU-first coding agent harness.
#[derive(Debug, Parser)]
#[command(
    name = "wisp",
    version,
    about = "Hardware-adaptive CPU-first coding agent harness"
)]
pub(crate) struct Cli {
    /// Emit structured JSON output instead of human-readable formatting.
    #[arg(long, global = true)]
    pub(crate) json: bool,

    /// Control ANSI colors in terminal output.
    #[arg(long, global = true, value_enum, default_value_t = CliColorMode::Auto)]
    pub(crate) color: CliColorMode,

    #[command(subcommand)]
    pub(crate) command: Option<Commands>,
}

/// Top-level `wisp` subcommands.
#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Run the headless Unix-socket daemon (`wispd`).
    Daemon {
        /// Spawn daemon detached in the background and exit immediately.
        #[arg(long)]
        detach: bool,
    },
    /// Probe host CPU/RAM, discover local models, and inspect computed adaptive limits.
    Doctor {
        /// Run diagnostic probe directly without connecting to or spawning the daemon.
        #[arg(long)]
        no_daemon: bool,
    },
    /// Ping the daemon to measure UDS round-trip latency and RSS.
    Ping {
        /// Do not auto-spawn the daemon if it is not already running.
        #[arg(long)]
        no_spawn: bool,
    },
    /// Stream a single-turn prompt (and optional piped stdin context) to the local model.
    Ask {
        #[command(flatten)]
        exec: PromptExecArgs,
    },
    /// Run the multi-turn, tool-using CPU-first agent loop.
    Run {
        #[command(flatten)]
        exec: PromptExecArgs,
        /// Override dynamic reasoning effort (`off`, `low`, `high`).
        #[arg(long, value_enum)]
        reasoning: Option<CliReasoning>,
        /// Named Lua harness (`wisp.register_harness`) or standalone `.lua` script path.
        #[arg(long)]
        harness: Option<String>,
        /// Optional IDE RPC socket path.
        #[arg(long)]
        ide_socket: Option<String>,
        /// Orchestration mode override (`auto`, `single-model`, `orchestrator`).
        #[arg(long, value_enum)]
        mode: Option<CliOrchestrationMode>,
        /// Child model/server lifeline after completion (`free-immediately`, `idle-ttl`, `wait-for-user`).
        #[arg(long, value_enum)]
        child_lifeline: Option<CliChildLifeline>,
        /// Idle timeout in seconds when `--child-lifeline idle-ttl` is selected.
        #[arg(long, default_value_t = 30)]
        idle_ttl_secs: u64,
        /// Automatically apply diff edits and safe commands without confirmation.
        #[arg(long)]
        auto_approve: bool,
        /// Maximum agent tool-loop steps before terminating (defaults to `max_steps_default`).
        #[arg(long)]
        max_steps: Option<u32>,
    },
    /// Inspect or release warm orchestrator child models/servers inside `wispd`.
    Child {
        #[command(subcommand)]
        action: ChildAction,
    },
    /// Manage `~/.config/wisp/init.lua` and inspect active wisp paths.
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Inspect command or start/stop managed `llama-server` instance(s) configured in `init.lua`.
    Server {
        #[command(subcommand)]
        action: ServerAction,
    },
    /// Trust a project-local `.wisp/*.lua` script by recording its SHA-256 digest.
    Trust {
        /// Path to `.wisp/init.lua` or custom `.lua` module.
        path: PathBuf,
    },
    /// Hot-reload Lua configuration and scripts inside the running `wispd` daemon.
    Reload,
    /// List, search, or inspect recorded plain-text sessions.
    #[command(args_conflicts_with_subcommands = true)]
    Sessions {
        #[command(subcommand)]
        action: Option<SessionsAction>,
        #[command(flatten)]
        list: SessionsListArgs,
    },
}

/// Prompt execution arguments shared by `wisp ask` and `wisp run`.
#[derive(Debug, Args)]
pub(crate) struct PromptExecArgs {
    /// Prompt text; if omitted, stdin must supply input.
    #[arg(trailing_var_arg = true)]
    pub(crate) prompt: Vec<String>,
    /// Routing tier (`fast` or `think`).
    #[arg(long, value_enum)]
    pub(crate) tier: Option<CliTier>,
    /// Explicit model identifier overriding adaptive tier selection.
    #[arg(long)]
    pub(crate) model: Option<String>,
    /// Ignore piped stdin even if present.
    #[arg(long)]
    pub(crate) no_stdin: bool,
    /// Run directly in-process without auto-spawning the daemon.
    #[arg(long)]
    pub(crate) no_daemon: bool,
}

/// Subcommands for `wisp config`.
#[derive(Debug, Subcommand)]
pub(crate) enum ConfigAction {
    /// Interactively configure (or write starter) `~/.config/wisp/` (`init.lua`, `lua/profiles.lua`, `lua/wisp_meta.lua`, `.luarc.json`).
    Init {
        /// Overwrite existing config and LuaLS files if they already exist.
        #[arg(long)]
        force: bool,
        /// Write minimal default config + LuaLS bundle non-interactively without launching the setup prompt.
        #[arg(long)]
        defaults: bool,
    },
    /// Show the complete resolved configuration, active profile description, and mode definitions.
    Show,
    /// Print active paths for `init.lua`, `lua/`, LuaLS files, trust store, sessions, and socket.
    Path,
}

/// Subcommands for `wisp child`.
#[derive(Debug, Subcommand)]
pub(crate) enum ChildAction {
    /// List active or waiting child models/servers inside `wispd`.
    Status,
    /// Release one or all warm/waiting child models and managed child servers.
    Release {
        /// Optional child ID (`fast_sidecar`, role name); omit to release all.
        child_id: Option<String>,
    },
}

/// Subcommands for `wisp server`.
#[derive(Debug, Subcommand)]
pub(crate) enum ServerAction {
    /// Print hardware-pinned `taskset` + `llama-server` command derived from `init.lua` + `sysprobe`.
    Cmd {
        /// Override `llama.model` GGUF path.
        #[arg(long)]
        model: Option<String>,
        /// Target `fast_llama` sidecar instead of primary `Think` server.
        #[arg(long)]
        fast: bool,
        /// Print only the raw shell command line without UI headers.
        #[arg(long)]
        raw: bool,
    },
    /// Launch `llama-server` pinned to `sysprobe` compute/subagent cores.
    Start {
        /// Start the `fast_llama` sidecar instead of `llama`.
        #[arg(long)]
        fast: bool,
    },
    /// Stop managed `llama-server` process(es).
    Stop {
        /// Stop the `fast_llama` sidecar instead of `llama`.
        #[arg(long)]
        fast: bool,
    },
}

/// Filter options for listing recorded sessions.
#[derive(Debug, Args, Default)]
pub(crate) struct SessionsListArgs {
    /// Optional substring search query.
    #[arg(long)]
    pub(crate) search: Option<String>,
    /// Maximum number of sessions to display.
    #[arg(long, default_value_t = 20)]
    pub(crate) limit: usize,
}

/// Subcommands for `wisp sessions`.
#[derive(Debug, Subcommand)]
pub(crate) enum SessionsAction {
    /// List or search recorded plain-text sessions.
    List(SessionsListArgs),
    /// Show the chronological plain-text transcript for a specific session ID.
    Show {
        /// Session ID (or UUID) to inspect.
        session_id: String,
    },
}

/// CLI `--mode` value enum accepting both `kebab-case` and `snake_case`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliOrchestrationMode {
    Auto,
    #[value(alias = "single_model")]
    SingleModel,
    Orchestrator,
}

impl From<CliOrchestrationMode> for OrchestrationMode {
    fn from(value: CliOrchestrationMode) -> Self {
        match value {
            CliOrchestrationMode::Auto => Self::Auto,
            CliOrchestrationMode::SingleModel => Self::SingleModel,
            CliOrchestrationMode::Orchestrator => Self::Orchestrator,
        }
    }
}

/// CLI `--child-lifeline` value enum accepting both `kebab-case` and `snake_case`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliChildLifeline {
    #[value(alias = "free_immediately")]
    FreeImmediately,
    #[value(alias = "idle_ttl")]
    IdleTtl,
    #[value(alias = "wait_for_user")]
    WaitForUser,
}

impl CliChildLifeline {
    pub(crate) fn into_policy(self, idle_ttl_secs: u64) -> ChildLifelinePolicy {
        match self {
            Self::FreeImmediately => ChildLifelinePolicy::FreeImmediately,
            Self::IdleTtl => ChildLifelinePolicy::IdleTtl {
                secs: idle_ttl_secs.max(1),
            },
            Self::WaitForUser => ChildLifelinePolicy::WaitForUser,
        }
    }
}

/// CLI `--tier` value enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliTier {
    Fast,
    Think,
}

impl From<CliTier> for ModelTier {
    fn from(value: CliTier) -> Self {
        match value {
            CliTier::Fast => Self::Fast,
            CliTier::Think => Self::Think,
        }
    }
}

/// CLI `--reasoning` value enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliReasoning {
    Off,
    Low,
    High,
}

impl From<CliReasoning> for ReasoningEffort {
    fn from(value: CliReasoning) -> Self {
        match value {
            CliReasoning::Off => Self::Off,
            CliReasoning::Low => Self::Low,
            CliReasoning::High => Self::High,
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[test]
    fn parses_streamlined_server_sessions_and_enum_aliases()
    -> Result<(), Box<dyn std::error::Error>> {
        let bare = Cli::try_parse_from(["wisp"])?;
        assert!(bare.command.is_none());

        let cfg_init = Cli::try_parse_from(["wisp", "config", "init", "--defaults", "--force"])?;
        assert!(matches!(
            cfg_init.command,
            Some(Commands::Config {
                action: ConfigAction::Init {
                    force: true,
                    defaults: true
                }
            })
        ));
        let cfg_show = Cli::try_parse_from(["wisp", "config", "show"])?;
        assert!(matches!(
            cfg_show.command,
            Some(Commands::Config {
                action: ConfigAction::Show
            })
        ));

        let srv = Cli::try_parse_from(["wisp", "server", "cmd", "--fast", "--model", "m.gguf"])?;
        assert!(matches!(
            srv.command,
            Some(Commands::Server {
                action: ServerAction::Cmd {
                    fast: true,
                    raw: false,
                    ..
                }
            })
        ));

        let sess_show = Cli::try_parse_from(["wisp", "sessions", "show", "abc-123"])?;
        assert!(matches!(
            sess_show.command,
            Some(Commands::Sessions {
                action: Some(SessionsAction::Show { .. }),
                ..
            })
        ));

        let sess_bare =
            Cli::try_parse_from(["wisp", "sessions", "--search", "foo", "--limit", "5"])?;
        match sess_bare.command {
            Some(Commands::Sessions { action: None, list }) => {
                assert_eq!(list.search.as_deref(), Some("foo"));
                assert_eq!(list.limit, 5);
            }
            other => return Err(format!("unexpected sessions parse: {other:?}").into()),
        }

        // Accepts both kebab-case and snake_case enum spellings.
        let run_snake = Cli::try_parse_from([
            "wisp",
            "run",
            "--mode",
            "single_model",
            "--child-lifeline",
            "wait_for_user",
            "hello",
        ])?;
        assert!(matches!(
            run_snake.command,
            Some(Commands::Run {
                mode: Some(CliOrchestrationMode::SingleModel),
                child_lifeline: Some(CliChildLifeline::WaitForUser),
                ..
            })
        ));

        // Legacy `server-cmd` and `--show` are cleanly removed.
        assert!(Cli::try_parse_from(["wisp", "server-cmd"]).is_err());
        assert!(Cli::try_parse_from(["wisp", "sessions", "--show", "abc"]).is_err());
        Ok(())
    }
}
