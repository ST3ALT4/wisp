//! Unified `wisp` CLI client, config/server manager, and headless daemon entrypoint.

mod cli;
mod client;
mod commands;
mod output;
mod ui;

use anyhow::Result;
use clap::Parser;
use wisp_core::config::WispConfig;

use cli::Cli;
use output::CliOutput;
use ui::UiContext;

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = WispConfig::from_env();
    let out = CliOutput {
        as_json: cli.json,
        ui: UiContext::detect(cli.json),
    };

    commands::dispatch(cli, config, &out)
}
