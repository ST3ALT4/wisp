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
use ui::{CliColorMode, UiContext};

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = WispConfig::from_env();
    let color_mode = if cli.json {
        CliColorMode::Never
    } else {
        cli.color
    };
    let out = CliOutput {
        as_json: cli.json,
        ui: UiContext::detect(color_mode),
    };

    commands::dispatch(cli, config, &out)
}
