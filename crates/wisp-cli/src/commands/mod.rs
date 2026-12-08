//! Top-level CLI command dispatcher.

pub(crate) mod child;
pub(crate) mod config;
pub(crate) mod daemon;
pub(crate) mod doctor;
pub(crate) mod exec;
pub(crate) mod server;
pub(crate) mod sessions;
pub(crate) mod trust;

use anyhow::Result;
use wisp_core::config::WispConfig;

use crate::cli::{Cli, Commands};
use crate::client::apply_user_lua_setup_for_cli;
use crate::output::CliOutput;

/// Dispatch parsed CLI arguments to the matching subcommand handler.
pub(crate) fn dispatch(cli: Cli, mut config: WispConfig, out: &CliOutput) -> Result<()> {
    match cli.command {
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
