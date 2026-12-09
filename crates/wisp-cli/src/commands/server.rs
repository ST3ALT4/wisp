//! `wisp server <cmd|start|stop>` managed backend command handlers.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use wisp_core::config::WispConfig;
use wisp_core::inference::llamacpp::{format_launch_command, resolve_backend_launch_spec};

use crate::cli::ServerAction;
use crate::output::{CliOutput, ServerCmdReport, ServerLifecycleReport};

pub(crate) fn cmd_server(config: &WispConfig, action: ServerAction, out: &CliOutput) -> Result<()> {
    match action {
        ServerAction::Cmd { model, fast, raw } => {
            let spec = resolve_backend_launch_spec(config, fast, model.as_deref())?;
            let command = format_launch_command(&spec.program, &spec.args);
            if raw && !out.as_json {
                println!("{command}");
                return Ok(());
            }
            out.emit(&ServerCmdReport {
                target: target_label(fast),
                endpoint: spec.endpoint,
                program: spec.program,
                args: spec.args,
                command,
            })
        }
        ServerAction::Start { fast } => {
            let spec = resolve_backend_launch_spec(config, fast, None)?;
            let mut cmd = Command::new(&spec.program);
            cmd.args(&spec.args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let exec_cfg = if fast {
                config.fast_backend.as_ref().map(|b| &b.exec)
            } else {
                Some(&config.backend.exec)
            };
            if let Some(exec) = exec_cfg {
                if let Some(ref cwd) = exec.cwd {
                    cmd.current_dir(cwd);
                }
                if !exec.env.is_empty() {
                    cmd.envs(&exec.env);
                }
            }
            let child = cmd
                .spawn()
                .with_context(|| format!("failed spawning {}", spec.program))?;

            let pid_file = server_pid_path(fast);
            if let Some(parent) = pid_file.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&pid_file, child.id().to_string())?;
            out.emit(&ServerLifecycleReport {
                action: "start",
                target: target_label(fast),
                status: "started",
                pid: Some(child.id()),
                endpoint: Some(spec.endpoint),
                pid_file: pid_file.display().to_string(),
            })
        }
        ServerAction::Stop { fast } => {
            let pid_file = server_pid_path(fast);
            if !pid_file.exists() {
                return out.emit(&ServerLifecycleReport {
                    action: "stop",
                    target: target_label(fast),
                    status: "not_running",
                    pid: None,
                    endpoint: None,
                    pid_file: pid_file.display().to_string(),
                });
            }
            let pid_str = fs::read_to_string(&pid_file)?;
            let pid_trim = pid_str.trim();
            let pid_num = pid_trim.parse::<u32>().ok();
            let status = Command::new("kill")
                .args(["-TERM", pid_trim])
                .status()
                .context("failed invoking kill")?;
            let _ = fs::remove_file(&pid_file);
            let state = if status.success() {
                "stopped"
            } else {
                "stale_cleared"
            };
            out.emit(&ServerLifecycleReport {
                action: "stop",
                target: target_label(fast),
                status: state,
                pid: pid_num,
                endpoint: None,
                pid_file: pid_file.display().to_string(),
            })
        }
    }
}

const fn target_label(fast: bool) -> &'static str {
    if fast { "fast_backend" } else { "backend" }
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
