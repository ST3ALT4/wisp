//! `wisp server <cmd|start|stop>` managed backend command handlers.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use wisp_core::config::{WispConfig, default_state_dir};
use wisp_core::inference::llamacpp::{
    LlamaLaunchSpec, ServerTarget, backend_healthy, format_launch_command, remove_dead_socket,
    server_log_stdio, tuned_launch_spec,
};
use wisp_core::lua_bridge::LuaServerTuner;

use crate::cli::ServerAction;
use crate::client::last_lines;
use crate::output::{BenchView, CliOutput, ServerCmdReport, ServerLifecycleReport};
use crate::started::{Started, signal};

pub(crate) fn cmd_server(config: &WispConfig, action: ServerAction, out: &CliOutput) -> Result<()> {
    match action {
        ServerAction::Cmd { model, raw } => {
            let label = target_label(config, model.as_deref());
            let spec = launch_spec(config, model.as_deref())?;
            let command = format_launch_command(&spec.program, &spec.args);
            if raw && !out.as_json {
                return sayln!("{command}");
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
            let pid_file = server_pid_path(&label);
            if let Some(server) = Started::read(&pid_file).filter(Started::is_running) {
                bail!(
                    "{label} is already running (pid {}); `wisp server stop {label}` stops it",
                    server.pid
                );
            }
            let backend = model
                .as_deref()
                .and_then(|k| config.model_endpoints.get(k))
                .unwrap_or(&config.backend);
            let spec = launch_spec(config, model.as_deref())?;
            let rt = crate::client::build_tokio_runtime(1)?;
            if rt.block_on(backend_healthy(backend)) {
                bail!("a server already answers at {}", spec.endpoint);
            }
            rt.block_on(remove_dead_socket(backend));
            let (stdout, stderr) = server_log_stdio(spec.log_path.as_deref());
            let mut cmd = Command::new(&spec.program);
            cmd.args(&spec.args)
                .stdin(Stdio::null())
                .stdout(stdout)
                .stderr(stderr)
                .envs(&backend.exec.env);
            if let Some(ref cwd) = backend.exec.cwd {
                cmd.current_dir(cwd);
            }
            let pid = start_server(&mut cmd, &pid_file, spec.log_path.as_deref(), START_CHECK)?;
            out.emit(&ServerLifecycleReport {
                action: "start",
                target: label.clone(),
                status: "started",
                pid: Some(pid),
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
                        notedln!("bench: {line}");
                    }
                },
            ))?;
            out.emit(&BenchView(report))
        }
        ServerAction::Stop { model } => {
            let label = target_label(config, model.as_deref());
            let pid_file = server_pid_path(&label);
            let (status, pid) = stop_server(&pid_file, STOP_TIMEOUT)?;
            out.emit(&ServerLifecycleReport {
                action: "stop",
                target: label,
                status,
                pid,
                endpoint: None,
                pid_file: pid_file.display().to_string(),
            })
        }
    }
}

/// How long a new server is watched: one that cannot use its options or port stops within this.
const START_CHECK: Duration = Duration::from_millis(1500);
/// How long a server may take to stop.
const STOP_TIMEOUT: Duration = Duration::from_secs(15);

/// Start `cmd`, note it in `pid_file` and make sure that it stays up for `check`.
fn start_server(
    cmd: &mut Command,
    pid_file: &Path,
    log: Option<&Path>,
    check: Duration,
) -> Result<u32> {
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning {}", cmd.get_program().display()))?;
    let server = Started::now(child.id());
    if let Err(e) = server.write(pid_file) {
        // Without the note `wisp server stop` could not find it.
        child.kill()?;
        child.wait()?;
        return Err(e);
    }
    let deadline = Instant::now() + check;
    while Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            fs::remove_file(pid_file)?;
            let tail = log.and_then(last_lines);
            let said = tail.map_or(String::new(), |t| format!(":\n{t}"));
            let log = log.map_or(String::new(), |l| format!("\n(log: {})", l.display()));
            bail!("the server stopped right after its start ({status}){said}{log}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(server.pid)
}

/// Stop the server noted in `pid_file` and wait until it is gone. Returns what happened and its pid.
fn stop_server(pid_file: &Path, patience: Duration) -> Result<(&'static str, Option<u32>)> {
    if !pid_file.exists() {
        return Ok(("not_running", None));
    }
    let server = Started::read(pid_file);
    let Some(running) = server.filter(Started::is_running) else {
        fs::remove_file(pid_file)?;
        return Ok(("stale_cleared", server.map(|s| s.pid)));
    };
    signal("TERM", running.pid);
    let deadline = Instant::now() + patience;
    while running.is_running() {
        if Instant::now() >= deadline {
            bail!(
                "the server (pid {}) did not stop within {} s",
                running.pid,
                patience.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    fs::remove_file(pid_file)?;
    Ok(("stopped", Some(running.pid)))
}

/// The command wisp would start the server with, `on_server_start` included.
fn launch_spec(config: &WispConfig, model: Option<&str>) -> Result<LlamaLaunchSpec> {
    let rt = crate::client::build_tokio_runtime(1)?;
    let tuner = LuaServerTuner::new(config);
    let (spec, warning) = rt.block_on(tuned_launch_spec(config, target(model), &tuner))?;
    if let Some(warning) = warning {
        notedln!("{warning}");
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
    // Not in the runtime folder: without one that would be the shared `/tmp`.
    default_state_dir()
        .join("started")
        .join(format!("{safe}.pid"))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use wisp_core::inference::llamacpp::process_start_time;

    use super::*;

    const SOON: Duration = Duration::from_millis(100);

    fn sleeper() -> Command {
        let mut cmd = Command::new("sleep");
        cmd.arg("60");
        cmd
    }

    #[test]
    fn a_started_server_is_found_again_and_stopped() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let pid_file = dir.path().join("new/main.pid");
        let pid = start_server(&mut sleeper(), &pid_file, None, SOON)?;
        assert!(Started::read(&pid_file).is_some_and(|s| s.pid == pid && s.is_running()));
        assert_eq!(
            stop_server(&pid_file, STOP_TIMEOUT)?,
            ("stopped", Some(pid))
        );
        assert_eq!(process_start_time(pid), None);
        assert_eq!(stop_server(&pid_file, STOP_TIMEOUT)?, ("not_running", None));
        Ok(())
    }

    #[test]
    fn a_server_that_stops_at_once_is_an_error() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let (pid_file, log) = (dir.path().join("main.pid"), dir.path().join("log"));
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo 'port in use' >&2; exit 1"])
            .stderr(fs::File::create(&log)?);
        let Err(err) = start_server(&mut cmd, &pid_file, Some(&log), STOP_TIMEOUT) else {
            bail!("reported as started");
        };
        assert!(err.to_string().contains("port in use"), "{err}");
        assert!(!pid_file.exists());
        Ok(())
    }

    #[test]
    fn stop_never_signals_a_process_it_did_not_start() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let pid_file = dir.path().join("main.pid");
        let mut other = sleeper().spawn()?;
        // The pid was used again, and contents that `kill` would read as "every process".
        for text in [
            format!("{} 1", other.id()),
            "-1".to_string(),
            "1".to_string(),
        ] {
            fs::write(&pid_file, &text)?;
            assert_eq!(
                stop_server(&pid_file, STOP_TIMEOUT)?.0,
                "stale_cleared",
                "{text}"
            );
        }
        assert!(other.try_wait()?.is_none(), "it still runs");
        other.kill()?;
        other.wait()?;
        Ok(())
    }
}
