//! Command-line argument definitions and value enums for `wisp`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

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

    /// Open the full-screen terminal UI.
    #[arg(short = 't', long)]
    pub(crate) tui: bool,

    #[command(flatten)]
    pub(crate) tui_args: TuiArgs,

    #[command(subcommand)]
    pub(crate) command: Option<Commands>,
}

/// Options for `wisp -t`, with the same meaning as in `wisp chat`.
#[derive(Debug, Default, Args)]
pub(crate) struct TuiArgs {
    /// With -t: pick up the chat of this session.
    #[arg(long = "continue", value_name = "SESSION_ID", requires = "tui")]
    pub(crate) continue_session: Option<String>,
    /// With -t: start in plan mode (toggle with /plan).
    #[arg(long, requires = "tui", conflicts_with = "auto_approve")]
    pub(crate) plan: bool,
    /// With -t: apply every edit and run every shell command without asking.
    #[arg(long, requires = "tui")]
    pub(crate) auto_approve: bool,
    /// With -t: stop each reply after this many agent steps (1-24).
    #[arg(long, requires = "tui", value_parser = max_steps_parser())]
    pub(crate) max_steps: Option<u32>,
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
        /// Apply every edit and run every shell command without asking (`tools.deny_commands` still refuses).
        #[arg(long)]
        auto_approve: bool,
        /// Stop after this many agent steps (1-24).
        #[arg(long, value_parser = max_steps_parser())]
        max_steps: Option<u32>,
        /// Continue the chat of this session (its id is in `session_started` / `wisp sessions`).
        #[arg(long = "continue", value_name = "SESSION_ID")]
        continue_session: Option<String>,
        /// Fold the continued chat into one summary first (e.g. after switching models).
        #[arg(long, requires = "continue_session")]
        compact: bool,
        /// Run a role on another model: `main=<model>` or `assistant=<model>` (repeatable).
        /// The role's previous model is unloaded and the new one loaded.
        #[arg(long = "role", value_name = "ROLE=MODEL", value_parser = parse_role_model)]
        roles: Vec<(String, String)>,
        /// Run the assistant as `thinker` (main asks it) or `worker` (main hands it tasks).
        #[arg(long = "assistant", value_name = "thinker|worker", value_parser = parse_works_as)]
        assistant: Option<wisp_proto::WorksAs>,
        /// Plan mode: read and explain only. No edits; only `tools.allow_commands` may run.
        #[arg(long, conflicts_with = "auto_approve")]
        plan: bool,
    },
    /// Chat with the agent in the terminal; each message continues the conversation.
    Chat {
        /// Apply every edit and run every shell command without asking.
        #[arg(long)]
        auto_approve: bool,
        /// Stop each reply after this many agent steps (1-24).
        #[arg(long, value_parser = max_steps_parser())]
        max_steps: Option<u32>,
        /// Run in-process without the daemon (Ctrl-C then quits instead of stopping a reply).
        #[arg(long)]
        no_daemon: bool,
        /// Pick up the chat of this session.
        #[arg(long = "continue", value_name = "SESSION_ID")]
        continue_session: Option<String>,
        /// Start in plan mode (toggle with /plan).
        #[arg(long, conflicts_with = "auto_approve")]
        plan: bool,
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
    /// Prefill main's prompt cache for this directory so the first reply starts fast.
    ///
    /// Returns at once; the warm-up runs in the daemon. A message sent meanwhile waits for it.
    Warm {
        /// Only report whether the cache is warm.
        #[arg(long)]
        status: bool,
        /// Warm the tool list of plan mode.
        #[arg(long)]
        plan: bool,
        /// The role overrides your runs use: `main=<model>` (repeatable). Never switches models.
        #[arg(long = "role", value_name = "ROLE=MODEL", value_parser = parse_role_model)]
        roles: Vec<(String, String)>,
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
    /// Revert the files the last `wisp run` here changed (or a given session's).
    Undo {
        /// Session to undo (default: the newest run in this directory with edits left).
        session_id: Option<String>,
        /// Revert files even if they changed after wisp wrote them.
        #[arg(long)]
        force: bool,
        /// Show what would be reverted without touching any file.
        #[arg(long)]
        dry_run: bool,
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
    /// Print a prompt that lets your own cloud AI write init.lua (nothing is sent).
    Prompt,
    /// Validate the config, or one init.lua before installing it.
    Check {
        /// File to check, or `-` for stdin (default: this project's .wisp/init.lua and the
        /// installed init.lua, whichever exist).
        file: Option<PathBuf>,
    },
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

/// Parse `--assistant thinker|worker`.
fn parse_works_as(raw: &str) -> Result<wisp_proto::WorksAs, String> {
    wisp_proto::WorksAs::parse(raw)
        .ok_or_else(|| format!("expected thinker or worker, got `{raw}`"))
}

/// `--max-steps`: 1 to [`MAX_RUN_STEPS`](wisp_core::config::MAX_RUN_STEPS).
fn max_steps_parser() -> clap::builder::RangedI64ValueParser<u32> {
    clap::value_parser!(u32).range(1..=i64::from(wisp_core::config::MAX_RUN_STEPS))
}

/// Parse `--role main=<model>` / `--role assistant=<model>`.
fn parse_role_model(raw: &str) -> Result<(String, String), String> {
    let (role, model) = raw
        .split_once('=')
        .ok_or_else(|| format!("expected ROLE=MODEL (e.g. main=27b), got `{raw}`"))?;
    let role = role.trim().to_ascii_lowercase();
    if !matches!(role.as_str(), "main" | "assistant") {
        return Err(format!(
            "role `{role}` cannot be switched (use main or assistant)"
        ));
    }
    let model = model.trim();
    if model.is_empty() {
        return Err(format!("no model given for `{role}`"));
    }
    Ok((role, model.to_string()))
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

        let tui = Cli::try_parse_from(["wisp", "-t", "--plan", "--continue", "s1"])?;
        assert!(tui.tui && tui.tui_args.plan && tui.command.is_none());
        assert_eq!(tui.tui_args.continue_session.as_deref(), Some("s1"));
        assert!(Cli::try_parse_from(["wisp", "--plan"]).is_err());
        let run_plan = Cli::try_parse_from(["wisp", "run", "--plan", "x"])?;
        assert!(!run_plan.tui && !run_plan.tui_args.plan);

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
            vec!["wisp", "run", "--max-steps", "99", "x"],
            vec!["wisp", "run", "--role", "advisor=x", "y"],
        ] {
            assert!(
                Cli::try_parse_from(removed.clone()).is_err(),
                "expected {removed:?} to be rejected"
            );
        }
        Ok(())
    }
}
