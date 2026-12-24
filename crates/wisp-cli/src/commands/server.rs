//! `wisp server <cmd|start|stop>` managed backend command handlers.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use wisp_core::config::WispConfig;
use wisp_core::inference::llamacpp::{
    LlamaLaunchSpec, ServerTarget, format_launch_command, server_log_stdio, tuned_launch_spec,
};
use wisp_core::lua_bridge::LuaServerTuner;

use crate::cli::ServerAction;
use crate::output::{BenchView, CliOutput, ServerCmdReport, ServerLifecycleReport};

pub(crate) fn cmd_server(config: &WispConfig, action: ServerAction, out: &CliOutput) -> Result<()> {
    match action {
        ServerAction::Cmd { model, raw } => {
            let label = target_label(config, model.as_deref());
            let spec = launch_spec(config, model.as_deref())?;
            let command = format_launch_command(&spec.program, &spec.args);
            if raw && !out.as_json {
                println!("{command}");
                return Ok(());
            }
            out.emit(&ServerCmdReport {
                target: label,
                endpoint: spec.endpoint,
                program: spec.program,
                args: spec.args,
                command,
            })
        }
        ServerAction::Start { model } => {
            let label = target_label(config, model.as_deref());
            let spec = launch_spec(config, model.as_deref())?;
            let (stdout, stderr) = server_log_stdio(spec.log_path.as_deref());
            let mut cmd = Command::new(&spec.program);
            cmd.args(&spec.args)
                .stdin(Stdio::null())
                .stdout(stdout)
                .stderr(stderr);
            let exec_cfg = model
                .as_deref()
                .and_then(|k| config.model_endpoints.get(k))
                .map_or(Some(&config.backend.exec), |b| Some(&b.exec));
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

            let pid_file = server_pid_path(&label);
            if let Some(parent) = pid_file.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&pid_file, child.id().to_string())?;
            out.emit(&ServerLifecycleReport {
                action: "start",
                target: label.clone(),
                status: "started",
                pid: Some(child.id()),
                endpoint: Some(spec.endpoint),
                pid_file: pid_file.display().to_string(),
            })
        }
        ServerAction::Bench { model, quick } => {
            let rt = crate::client::build_tokio_runtime(1)?;
            let show_progress = !out.as_json;
            let report = rt.block_on(wisp_core::bench::run_bench(
                config,
                model.as_deref(),
                wisp_core::bench::BenchOptions { quick },
                &mut |line| {
                    if show_progress {
                        eprintln!("bench: {line}");
                    }
                },
            ))?;
            out.emit(&BenchView(report))
        }
        ServerAction::Stop { model } => {
            let label = target_label(config, model.as_deref());
            let pid_file = server_pid_path(&label);
            if !pid_file.exists() {
                return out.emit(&ServerLifecycleReport {
                    action: "stop",
                    target: label.clone(),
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
                target: label.clone(),
                status: state,
                pid: pid_num,
                endpoint: None,
                pid_file: pid_file.display().to_string(),
            })
        }
    }
}

/// The command wisp would start the server with, `on_server_start` included.
fn launch_spec(config: &WispConfig, model: Option<&str>) -> Result<LlamaLaunchSpec> {
    let rt = crate::client::build_tokio_runtime(1)?;
    let tuner = LuaServerTuner::new(config);
    let (spec, warning) = rt.block_on(tuned_launch_spec(config, target(model), &tuner))?;
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    Ok(spec)
}

fn target(model: Option<&str>) -> ServerTarget<'_> {
    model.map_or(ServerTarget::Main, ServerTarget::Model)
}

/// `models` key being targeted (`roles.main` when omitted; `"main"` without any models).
fn target_label(config: &WispConfig, model: Option<&str>) -> String {
    model
        .map(str::to_string)
        .or_else(|| config.role_keys.main.clone())
        .unwrap_or_else(|| "main".to_string())
}

fn server_pid_path(label: &str) -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let safe: String = label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    base.join(format!("wisp-{safe}-llama.pid"))
}
