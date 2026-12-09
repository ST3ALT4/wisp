//! Command-line argument definitions and value enums for `wisp`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::ui::CliColorMode;

/// `wisp` — a small, Lua-extensible coding agent for local models.
#[derive(Debug, Parser)]
#[command(
    name = "wisp",
    version,
    about = "Local coding agent. Configure and extend it in ~/.config/wisp/init.lua"
)]
pub(crate) struct Cli {
    /// Print machine-readable JSON (full detail) instead of the short human view.
    #[arg(long, global = true)]
    pub(crate) json: bool,

    /// When to use colors.
    #[arg(long, global = true, value_enum, default_value_t = CliColorMode::Auto)]
    pub(crate) color: CliColorMode,

    #[command(subcommand)]
    pub(crate) command: Option<Commands>,
}

/// Top-level `wisp` subcommands.
#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Ask a one-shot question (pipe context in on stdin).
    Ask {
        #[command(flatten)]
        exec: PromptExecArgs,
    },
    /// Run the coding agent on a task.
    Run {
        #[command(flatten)]
        exec: PromptExecArgs,
        /// Use a Lua harness (`wisp.register_harness` name or `.lua` path).
        #[arg(long)]
        harness: Option<String>,
        /// Connect to an editor over this Unix socket.
        #[arg(long)]
        ide_socket: Option<String>,
        /// Apply edits and safe commands without asking.
        #[arg(long)]
        auto_approve: bool,
        /// Stop after this many agent steps (1-24).
        #[arg(long)]
        max_steps: Option<u32>,
    },
    /// Show whether the daemon is up and which child models are loaded.
    Status {
        /// Unload child models (all, or the given child ID).
        #[arg(long, value_name = "CHILD_ID", num_args = 0..=1, default_missing_value = "")]
        release: Option<String>,
    },
    /// Check hardware, backend, and models.
    Doctor {
        /// Probe in-process instead of asking the daemon.
        #[arg(long)]
        no_daemon: bool,
    },
    /// Create, show, or locate the config.
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// List or show past sessions.
    #[command(args_conflicts_with_subcommands = true)]
    Sessions {
        #[command(subcommand)]
        action: Option<SessionsAction>,
        #[command(flatten)]
        list: SessionsListArgs,
    },
    /// Manage a local llama-server.
    Server {
        #[command(subcommand)]
        action: ServerAction,
    },
    /// Allow a project's `.wisp/*.lua` script to run.
    Trust {
        /// Path to the `.lua` file.
        path: PathBuf,
    },
    /// Start, stop, or reload the background daemon.
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
}

/// Prompt arguments shared by `wisp ask` and `wisp run`.
#[derive(Debug, Args)]
pub(crate) struct PromptExecArgs {
    /// The prompt; if omitted, read from stdin.
    #[arg(trailing_var_arg = true)]
    pub(crate) prompt: Vec<String>,
    /// Run with this `models` key (or a model name main's backend serves).
    #[arg(long)]
    pub(crate) model: Option<String>,
    /// Ignore piped stdin.
    #[arg(long)]
    pub(crate) no_stdin: bool,
    /// Run in-process without the daemon.
    #[arg(long)]
    pub(crate) no_daemon: bool,
}

/// Subcommands for `wisp daemon`.
#[derive(Debug, Subcommand)]
pub(crate) enum DaemonAction {
    /// Start the daemon (in the foreground unless `--detach`).
    Start {
        /// Run in the background and return immediately.
        #[arg(long)]
        detach: bool,
    },
    /// Stop the running daemon.
    Stop,
    /// Reload Lua config and scripts in the running daemon.
    Reload,
}

/// Subcommands for `wisp config`.
#[derive(Debug, Subcommand)]
pub(crate) enum ConfigAction {
    /// Create ~/.config/wisp (interactive in a terminal).
    Init {
        /// Overwrite existing files.
        #[arg(long)]
        force: bool,
        /// Skip the prompts and write defaults.
        #[arg(long)]
        defaults: bool,
    },
    /// Show the active profile and backend (`--json` for everything).
    Show,
    /// Print config, session, and socket paths.
    Path,
}

/// Subcommands for `wisp server`.
#[derive(Debug, Subcommand)]
pub(crate) enum ServerAction {
    /// Print the llama-server command wisp would run.
    Cmd {
        /// `models` key (default: `roles.main`).
        model: Option<String>,
        /// Print only the shell command.
        #[arg(long)]
        raw: bool,
    },
    /// Start a model's llama-server in the background.
    Start {
        /// `models` key (default: `roles.main`).
        model: Option<String>,
    },
    /// Stop a model's llama-server started with `wisp server start`.
    Stop {
        /// `models` key (default: `roles.main`).
        model: Option<String>,
    },
    /// Measure threads and speculative decoding for a model; prints settings to paste.
    Bench {
        /// `models` key (default: `roles.main`).
        model: Option<String>,
        /// Fewer repetitions (faster, noisier).
        #[arg(long)]
        quick: bool,
    },
}

/// Filter options for listing recorded sessions.
#[derive(Debug, Args, Default)]
pub(crate) struct SessionsListArgs {
    /// Only sessions containing this text.
    #[arg(long)]
    pub(crate) search: Option<String>,
    /// How many sessions to list.
    #[arg(long, default_value_t = 20)]
    pub(crate) limit: usize,
}

/// Subcommands for `wisp sessions`.
#[derive(Debug, Subcommand)]
pub(crate) enum SessionsAction {
    /// List sessions.
    List(SessionsListArgs),
    /// Print one session's transcript.
    Show {
        /// Session ID (a unique prefix is enough).
        session_id: String,
    },
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, Parser};

    use super::*;

    #[test]
    fn parses_minimal_command_tree() -> Result<(), Box<dyn std::error::Error>> {
        Cli::command().debug_assert();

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

        let srv = Cli::try_parse_from(["wisp", "server", "cmd", "small", "--raw"])?;
        assert!(matches!(
            srv.command,
            Some(Commands::Server {
                action: ServerAction::Cmd {
                    model: Some(ref key),
                    raw: true,
                }
            }) if key == "small"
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

        let status = Cli::try_parse_from(["wisp", "status"])?;
        assert!(matches!(
            status.command,
            Some(Commands::Status { release: None })
        ));
        let release_all = Cli::try_parse_from(["wisp", "status", "--release"])?;
        assert!(matches!(
            release_all.command,
            Some(Commands::Status { release: Some(ref id) }) if id.is_empty()
        ));
        let release_one = Cli::try_parse_from(["wisp", "status", "--release", "role:fast"])?;
        assert!(matches!(
            release_one.command,
            Some(Commands::Status { release: Some(ref id) }) if id == "role:fast"
        ));

        for (args, expected) in [
            (vec!["wisp", "daemon", "start", "--detach"], "start"),
            (vec!["wisp", "daemon", "stop"], "stop"),
            (vec!["wisp", "daemon", "reload"], "reload"),
        ] {
            let parsed = Cli::try_parse_from(args)?;
            let got = match parsed.command {
                Some(Commands::Daemon {
                    action: DaemonAction::Start { detach: true },
                }) => "start",
                Some(Commands::Daemon {
                    action: DaemonAction::Stop,
                }) => "stop",
                Some(Commands::Daemon {
                    action: DaemonAction::Reload,
                }) => "reload",
                other => return Err(format!("unexpected daemon parse: {other:?}").into()),
            };
            assert_eq!(got, expected);
        }

        // Flags used by wisp.nvim keep working.
        let nvim_run = Cli::try_parse_from([
            "wisp",
            "--json",
            "run",
            "--no-stdin",
            "--ide-socket",
            "/tmp/s.sock",
            "--auto-approve",
            "fix it",
        ])?;
        assert!(nvim_run.json);
        assert!(matches!(
            nvim_run.command,
            Some(Commands::Run {
                auto_approve: true,
                ..
            })
        ));
        assert!(Cli::try_parse_from(["wisp", "--json", "ask", "--no-stdin", "hi"]).is_ok());

        // Removed commands and config-duplicating flags are rejected.
        for removed in [
            vec!["wisp", "ping"],
            vec!["wisp", "reload"],
            vec!["wisp", "child", "status"],
            vec!["wisp", "daemon", "--detach"],
            vec!["wisp", "run", "--mode", "auto", "x"],
            vec!["wisp", "run", "--child-lifeline", "idle-ttl", "x"],
            vec!["wisp", "run", "--reasoning", "high", "x"],
            vec!["wisp", "ask", "--tier", "fast", "x"],
            vec!["wisp", "server-cmd"],
        ] {
            assert!(
                Cli::try_parse_from(removed.clone()).is_err(),
                "expected {removed:?} to be rejected"
            );
        }
        Ok(())
    }
}
