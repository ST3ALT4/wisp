//! Unified `wisp` CLI client, config/server manager, and headless daemon entrypoint.

mod cli;
mod client;
mod commands;
mod output;
mod ui;

use anyhow::{Context, Result};
use clap::Parser;
use wisp_core::conf::ensure_default_init_lua;
use wisp_core::config::{WispConfig, default_lua_init_path};

use cli::Cli;
use output::CliOutput;
use ui::{CliColorMode, UiContext};

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = WispConfig::load().context("failed loading wisp.conf configuration")?;
    if config.lua_enabled {
        let init_path = config
            .lua_init_path
            .clone()
            .unwrap_or_else(default_lua_init_path);
        let _ = ensure_default_init_lua(&init_path);
    }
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
