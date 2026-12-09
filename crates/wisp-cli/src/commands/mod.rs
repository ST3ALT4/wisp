//! Top-level CLI command dispatcher.

pub(crate) mod child;
pub(crate) mod config;
pub(crate) mod daemon;
pub(crate) mod doctor;
pub(crate) mod exec;
pub(crate) mod server;
pub(crate) mod sessions;
pub(crate) mod trust;

use std::io::{self, IsTerminal};

use anyhow::Result;
use clap::CommandFactory;
use wisp_core::config::{
    WispConfig, default_lua_init_path, ensure_default_config_bundle, ensure_support_files_for_init,
};

use crate::cli::{Cli, Commands};
use crate::client::apply_user_lua_setup_for_cli;
use crate::output::CliOutput;
use crate::ui::run_interactive_bootstrap;

/// Dispatch parsed CLI arguments to the matching subcommand handler.
pub(crate) fn dispatch(cli: Cli, mut config: WispConfig, out: &CliOutput) -> Result<()> {
    let Some(command) = cli.command else {
        let init_path = config
            .sandbox
            .init_path
            .clone()
            .unwrap_or_else(default_lua_init_path);
        if !init_path.exists() && is_interactive_tty(out) {
            if run_interactive_bootstrap(&out.ui, &config, &init_path)?.is_some() {
                let _ = ensure_support_files_for_init(&init_path, false);
            }
            return Ok(());
        }
        Cli::command().print_help()?;
        println!();
        return Ok(());
    };

    if matches!(
        command,
        Commands::Daemon { .. }
            | Commands::Doctor { .. }
            | Commands::Ask { .. }
            | Commands::Run { .. }
            | Commands::Server { .. }
    ) {
        ensure_first_run_init_lua(&config, out)?;
    }

    match command {
        Commands::Daemon { detach } => daemon::cmd_daemon(config, detach, out),
        Commands::Doctor { no_daemon } => doctor::cmd_doctor(&config, no_daemon, out),
        Commands::Ping { no_spawn } => daemon::cmd_ping(&config, no_spawn, out),
        Commands::Ask { exec } => exec::cmd_ask(&config, exec, out),
        Commands::Run {
            exec,
            reasoning,
            harness,
            ide_socket,
            mode,
            child_lifeline,
            idle_ttl_secs,
            auto_approve,
            max_steps,
        } => exec::cmd_run(
            &config,
            exec::RunArgs {
                exec,
                reasoning,
                harness,
                ide_socket,
                mode,
                child_lifeline,
                idle_ttl_secs,
                auto_approve,
                max_steps,
            },
            out,
        ),
        Commands::Child { action } => child::cmd_child(&config, action, out),
        Commands::Config { action } => config::cmd_config(&config, action, out),
        Commands::Server { action } => {
            apply_user_lua_setup_for_cli(&mut config)?;
            server::cmd_server(&config, action, out)
        }
        Commands::Trust { path } => trust::cmd_trust(&path, out),
        Commands::Reload => daemon::cmd_reload(&config, out),
        Commands::Sessions { action, list } => sessions::cmd_sessions(&config, action, list, out),
    }
}

fn ensure_first_run_init_lua(config: &WispConfig, out: &CliOutput) -> Result<()> {
    let init_path = config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);
    if init_path.exists() {
        return Ok(());
    }
    if is_interactive_tty(out) {
        if run_interactive_bootstrap(&out.ui, config, &init_path)?.is_some() {
            let _ = ensure_support_files_for_init(&init_path, false);
        }
    } else {
        let _ = ensure_default_config_bundle(&init_path, false);
    }
    Ok(())
}

fn is_interactive_tty(out: &CliOutput) -> bool {
    !out.as_json && io::stdin().is_terminal() && io::stdout().is_terminal()
}
