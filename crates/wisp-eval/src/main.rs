//! `wisp-eval`: measures how often the agent completes coding tasks, and compares two results.

mod report;
mod runner;
mod task;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use crate::report::Report;

#[derive(Debug, Parser)]
#[command(
    name = "wisp-eval",
    version,
    about = "Measure task success of the wisp agent"
)]
struct Cli {
    /// Folder with one subfolder per task.
    #[arg(long, global = true, default_value = "evals/tasks")]
    tasks: PathBuf,
    /// Only tasks whose name or category contains this text.
    #[arg(long, global = true)]
    filter: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the agent on every task and grade the results.
    Run {
        /// The `wisp` binary to test.
        #[arg(long, default_value = "target/release/wisp")]
        wisp: PathBuf,
        /// Attempts per task; models are random, so more attempts give a steadier score.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=50))]
        runs: u32,
        /// Longest time for one attempt, in seconds.
        #[arg(long, default_value_t = 600)]
        timeout: u64,
        /// Stop each attempt after this many agent steps (default: `agent.max_steps`).
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        max_steps: Option<u32>,
        /// Name stored in the result, e.g. the change being tested.
        #[arg(long, default_value = "run")]
        label: String,
        /// Result file (default: `target/evals/<label>.json`).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Check the tasks themselves: each must fail as given and pass with its solution.
    Validate,
    /// Compare two result files.
    Compare {
        /// The earlier result.
        before: PathBuf,
        /// The later result.
        after: PathBuf,
    },
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    match cli.command {
        Command::Run {
            wisp,
            runs,
            timeout,
            max_steps,
            label,
            out,
        } => {
            let tasks = task::load(&cli.tasks, cli.filter.as_deref())?;
            let out = out.unwrap_or_else(|| PathBuf::from(format!("target/evals/{label}.json")));
            let wisp = wisp.canonicalize().with_context(|| {
                format!(
                    "no wisp binary at {} (build it with `cargo build --release`)",
                    wisp.display()
                )
            })?;
            let report = rt.block_on(runner::run_all(
                &tasks,
                &runner::Options {
                    wisp,
                    user_init: std::env::var_os("WISP_LUA_INIT")
                        .filter(|v| !v.is_empty())
                        .map_or_else(wisp_config::default_lua_init_path, PathBuf::from),
                    runs,
                    timeout_secs: timeout,
                    max_steps,
                    label,
                    out: out.clone(),
                },
            ))?;
            print!("{}", report.summary());
            println!("result: {}", out.display());
            Ok(ExitCode::SUCCESS)
        }
        Command::Validate => {
            let tasks = task::load(&cli.tasks, cli.filter.as_deref())?;
            let problems = rt.block_on(runner::validate(&tasks))?;
            for p in &problems {
                println!("{p}");
            }
            println!("{} tasks, {} problems", tasks.len(), problems.len());
            Ok(if problems.is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Command::Compare { before, after } => {
            print!(
                "{}",
                report::compare(&Report::load(&before)?, &Report::load(&after)?)
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}
