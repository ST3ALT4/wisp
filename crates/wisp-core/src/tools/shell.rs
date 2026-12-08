//! CPU-pinned and nice-throttled shell command execution tool.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::time::timeout;
use wisp_ide::IdeBridge;
use wisp_proto::ConcurrencyGate;

use super::{ToolExecutionOutcome, ToolExecutor};
use crate::error::CoreError;
use crate::sysprobe::build_pinned_command_with_nice;

#[derive(Debug, Deserialize)]
struct RunCommandArgs {
    command: String,
    timeout_secs: Option<u64>,
}

impl ToolExecutor {
    pub(super) async fn exec_command(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: RunCommandArgs = serde_json::from_str(args_json)?;
        if !self.auto_approve {
            let approved = if self.interactive_approval
                && let Some(bridge) = ide
                && bridge.capabilities().approval_prompt
            {
                bridge
                    .request_approval(
                        "shell",
                        &format!("Allow command `{}`?", args.command),
                        &args.command,
                    )
                    .await
                    .unwrap_or(false)
            } else {
                false
            };
            if !approved {
                return Err(CoreError::Config(
                    "run_command requires auto_approve=true or IDE approval".to_string(),
                ));
            }
        }

        let jobs = match self.concurrency_gate {
            ConcurrencyGate::MutualExclusion => 1,
            ConcurrencyGate::ThrottledConcurrent | ConcurrencyGate::ParallelBudgeted => {
                self.max_build_jobs
            }
        };
        let secs = args
            .timeout_secs
            .unwrap_or(self.command_timeout_secs)
            .clamp(1, 300);
        let (code, combined) = run_bounded_shell(
            &self.cwd,
            &args.command,
            &self.harness_cpus,
            self.nice_level,
            jobs,
            secs,
        )
        .await?;

        Ok(ToolExecutionOutcome {
            output: combined,
            truncated: false,
            summary: format!("sh '{}' -> exit {code}", args.command),
            edit_info: None,
        })
    }
}

/// Run a bounded shell command pinned to `harness_cpus` with `nice` and parallel job caps.
pub async fn run_bounded_shell(
    cwd: &Path,
    command: &str,
    harness_cpus: &[usize],
    nice_level: Option<i8>,
    build_jobs: usize,
    timeout_secs: u64,
) -> Result<(i32, String), CoreError> {
    let jobs = build_jobs.max(1);
    let mut std_cmd =
        build_pinned_command_with_nice(std::ffi::OsStr::new("sh"), harness_cpus, nice_level);
    std_cmd
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .env("CARGO_BUILD_JOBS", jobs.to_string())
        .env("MAKEFLAGS", format!("-j{jobs}"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut cmd = tokio::process::Command::from(std_cmd);
    let secs = timeout_secs.clamp(1, 300);
    let out = timeout(Duration::from_secs(secs), cmd.output())
        .await
        .map_err(|_| CoreError::Inference(format!("command timed out after {secs}s")))??;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let code = out.status.code().unwrap_or(-1);
    let combined = if stderr.trim().is_empty() {
        format!("exit={code}\n{stdout}")
    } else {
        format!("exit={code}\n{stdout}\n--- stderr ---\n{stderr}")
    };
    Ok((code, combined))
}
