//! Managed `llama-server` command generation and lifecycle controls.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use clap::Subcommand;
use wisp_core::config::WispConfig;
use wisp_core::inference::llamacpp::{build_llama_server_argv, format_launch_command};
use wisp_core::sysprobe::{compute_adaptive_profile, probe_host_for_config};

/// Subcommands for starting and stopping managed `llama-server` processes.
#[derive(Debug, Subcommand)]
pub(crate) enum ServerAction {
    /// Launch `llama-server` pinned to `sysprobe` compute/subagent cores.
    Start {
        /// Start the `[fast_llama]` sidecar instead of `[llama]`.
        #[arg(long)]
        fast: bool,
    },
    /// Stop managed `llama-server` process(es).
    Stop {
        /// Stop the `[fast_llama]` sidecar instead of `[llama]`.
        #[arg(long)]
        fast: bool,
    },
}

fn resolve_llama_command(
    config: &WispConfig,
    fast: bool,
    model_override: Option<String>,
) -> Result<(String, Vec<String>, String, u16)> {
    let host = probe_host_for_config(config);
    let profile = compute_adaptive_profile(&host, &[], config, None);
    let mut server_cfg = if fast {
        config.fast_llama.clone()
    } else {
        config.llama.clone()
    };
    if let Some(model) = model_override {
        server_cfg.model = Some(model);
    }

    let (cpus, default_threads, default_ctx) = if fast {
        let cpus = if host.subagent_cpu_ids.is_empty() {
            host.compute_cpu_ids.clone()
        } else {
            host.subagent_cpu_ids.clone()
        };
        (cpus, profile.subagent_threads.max(1), 2048)
    } else {
        (
            host.compute_cpu_ids.clone(),
            profile.inference_threads.max(1),
            profile.max_num_ctx,
        )
    };

    let (prog, args) = build_llama_server_argv(&server_cfg, &cpus, default_threads, default_ctx)?;
    Ok((prog, args, server_cfg.host, server_cfg.port))
}

/// Print the `taskset`-pinned `llama-server` launch command derived from `wisp.conf` and `sysprobe`.
pub(crate) fn cmd_server_cmd(
    config: &WispConfig,
    model_override: Option<String>,
    fast: bool,
) -> Result<()> {
    let (prog, args, _, _) = resolve_llama_command(config, fast, model_override)?;
    println!("{}", format_launch_command(&prog, &args));
    Ok(())
}

/// Start or stop a managed `llama-server` instance.
pub(crate) fn cmd_server(config: &WispConfig, action: ServerAction) -> Result<()> {
    match action {
        ServerAction::Start { fast } => {
            let (prog, args, host, port) = resolve_llama_command(config, fast, None)?;
            let child = Command::new(&prog)
                .args(&args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .with_context(|| format!("failed spawning {prog}"))?;

            let pid_file = server_pid_path(fast);
            if let Some(parent) = pid_file.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&pid_file, child.id().to_string())?;
            println!(
                "started {} (pid={}, endpoint=http://{}:{})",
                if fast { "fast_llama" } else { "llama" },
                child.id(),
                host,
                port
            );
        }
        ServerAction::Stop { fast } => {
            let pid_file = server_pid_path(fast);
            if !pid_file.exists() {
                println!(
                    "no managed {} pid file at {}",
                    if fast { "fast_llama" } else { "llama" },
                    pid_file.display()
                );
                return Ok(());
            }
            let pid_str = fs::read_to_string(&pid_file)?;
            let pid = pid_str.trim();
            let status = Command::new("kill")
                .args(["-TERM", pid])
                .status()
                .context("failed invoking kill")?;
            let _ = fs::remove_file(&pid_file);
            if status.success() {
                println!("stopped llama-server pid={pid}");
            } else {
                println!("cleared stale pid={pid}");
            }
        }
    }
    Ok(())
}

fn server_pid_path(fast: bool) -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    if fast {
        base.join("wisp-fast-llama.pid")
    } else {
        base.join("wisp-llama.pid")
    }
}
