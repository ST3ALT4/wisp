//! Unified `wisp` CLI client, config/server manager, and headless daemon entrypoint.

/// `print!` that ends the program quietly once the reader of stdout is gone (`wisp ... | head`).
/// Other write errors are returned.
macro_rules! say {
    ($($arg:tt)*) => { $crate::output::write_stdout(format_args!($($arg)*)) };
}

/// [`say!`] with a newline.
macro_rules! sayln {
    () => { say!("\n") };
    ($($arg:tt)*) => { say!("{}\n", format_args!($($arg)*)) };
}

/// `eprint!` that does not panic when stderr is closed; there is nowhere left to report that.
macro_rules! noted {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = write!(std::io::stderr(), $($arg)*);
    }};
}

/// [`noted!`] with a newline.
macro_rules! notedln {
    () => { noted!("\n") };
    ($($arg:tt)*) => { noted!("{}\n", format_args!($($arg)*)) };
}

mod cli;
mod client;
mod commands;
mod output;
mod started;
mod ui;

use std::process::ExitCode;

use anyhow::Result;
use clap::Parser;
use wisp_core::config::WispConfig;

use cli::Cli;
use output::CliOutput;
use ui::UiContext;

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();
    let config = WispConfig::from_env();
    let out = CliOutput {
        as_json: cli.json,
        ui: UiContext::detect(cli.json),
    };

    commands::dispatch(cli, config, &out)
}
