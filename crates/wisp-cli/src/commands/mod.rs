//! Top-level CLI command dispatcher.

pub(crate) mod chat;
pub(crate) mod config;
pub(crate) mod daemon;
pub(crate) mod doctor;
pub(crate) mod exec;
pub(crate) mod server;
pub(crate) mod sessions;
pub(crate) mod setup_ai;
pub(crate) mod status;
pub(crate) mod trust;
pub(crate) mod tui;
pub(crate) mod undo;
pub(crate) mod warm;

use std::io::{self, IsTerminal};
use std::process::ExitCode;

use anyhow::{Result, bail};
use clap::CommandFactory;
use wisp_core::config::{WispConfig, default_lua_init_path, ensure_support_files_for_init};

use crate::cli::{Cli, Commands, DaemonAction};
use crate::client::require_user_config;
use crate::output::CliOutput;
use crate::ui::{BootstrapOutcome, run_interactive_bootstrap};

/// Dispatch parsed CLI arguments to the matching subcommand handler. Returns the exit status of a
/// command that did not fail; `main` turns an error into status 1.
pub(crate) fn dispatch(cli: Cli, config: WispConfig, out: &CliOutput) -> Result<ExitCode> {
    if cli.tui {
        if cli.command.is_some() {
            bail!("-t opens the terminal UI on its own; run it without a command");
        }
        tui::require_terminal(out)?;
        if ensure_first_run_init_lua(&config, out)? == FirstRun::Stop {
            return Ok(ExitCode::SUCCESS);
        }
        return tui::cmd_tui(&config, cli.tui_args).map(|()| ExitCode::SUCCESS);
    }
    let Some(command) = cli.command else {
        let init_path = config
            .sandbox
            .init_path
            .clone()
            .unwrap_or_else(default_lua_init_path);
        if !init_path.exists() && is_interactive_tty(out) {
            ensure_first_run_init_lua(&config, out)?;
            return Ok(ExitCode::SUCCESS);
        }
        Cli::command().print_help()?;
        sayln!()?;
        return Ok(ExitCode::SUCCESS);
    };

    if matches!(
        command,
        Commands::Daemon {
            action: DaemonAction::Start { .. }
        } | Commands::Doctor { .. }
            | Commands::Ask { .. }
            | Commands::Run { .. }
            | Commands::Chat { .. }
            | Commands::Server { .. }
    ) && ensure_first_run_init_lua(&config, out)? == FirstRun::Stop
    {
        return Ok(ExitCode::SUCCESS);
    }

    let done = match command {
        Commands::Ask { exec } => exec::cmd_ask(&config, exec, out),
        Commands::Run {
            exec,
            harness,
            ide_socket,
            max_steps,
            continue_session,
            compact,
            roles,
            assistant,
            plan,
        } => {
            return exec::cmd_run(
                &config,
                exec::RunArgs {
                    exec,
                    harness,
                    ide_socket,
                    max_steps,
                    continue_session,
                    compact,
                    roles,
                    assistant,
                    plan,
                },
                out,
            );
        }
        Commands::Status { release } => status::cmd_status(&config, release, out),
        Commands::Doctor { no_daemon } => doctor::cmd_doctor(&config, no_daemon, out),
        Commands::Warm {
            status,
            plan,
            roles,
        } => warm::cmd_warm(&config, status, plan, roles, out),
        Commands::Config { action } => config::cmd_config(&config, action, out),
        Commands::Sessions { action, list } => sessions::cmd_sessions(&config, action, list, out),
        Commands::Server { action } => {
            server::cmd_server(&require_user_config(&config)?, action, out)
        }
        Commands::Trust { path } => trust::cmd_trust(&path, out),
        Commands::Chat {
            max_steps,
            no_daemon,
            continue_session,
            plan,
        } => chat::cmd_chat(
            &config,
            chat::ChatArgs {
                max_steps,
                no_daemon,
                continue_session,
                plan,
            },
            out,
        ),
        Commands::Undo {
            session_id,
            force,
            dry_run,
        } => return undo::cmd_undo(&config, session_id, force, dry_run, out),
        Commands::Daemon { action } => match action {
            DaemonAction::Start { detach } => daemon::cmd_daemon_start(config, detach, out),
            DaemonAction::Stop => daemon::cmd_daemon_stop(&config, out),
            DaemonAction::Reload => daemon::cmd_reload(&config, out),
        },
    };
    done.map(|()| ExitCode::SUCCESS)
}

/// Whether the command should go on after first-run setup.
#[derive(Debug, PartialEq, Eq)]
enum FirstRun {
    Continue,
    /// The user took the cloud-AI route (or cancelled): there is no config to run on yet.
    Stop,
}

fn ensure_first_run_init_lua(config: &WispConfig, out: &CliOutput) -> Result<FirstRun> {
    let init_path = config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);
    if init_path.exists() {
        return Ok(FirstRun::Continue);
    }
    // Without a terminal there is nobody to ask: run on the built-in defaults instead of
    // writing a file the user never saw. `wisp config init` writes one on request.
    if is_interactive_tty(out) {
        match run_interactive_bootstrap(&out.ui, config, &init_path)? {
            BootstrapOutcome::Written(_) => {
                let _ = ensure_support_files_for_init(&init_path, false);
            }
            BootstrapOutcome::CloudAi => {
                setup_ai::cmd_prompt(config, out)?;
                return Ok(FirstRun::Stop);
            }
            BootstrapOutcome::Cancelled => return Ok(FirstRun::Stop),
        }
    }
    Ok(FirstRun::Continue)
}

fn is_interactive_tty(out: &CliOutput) -> bool {
    !out.as_json && io::stdin().is_terminal() && io::stdout().is_terminal()
}
