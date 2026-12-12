//! Compact git status and unified diff tools.

use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::time::timeout;

use super::shell::run_bounded_shell;
use super::{ToolExecutionOutcome, ToolExecutor};
use crate::error::CoreError;
use crate::sysprobe::build_pinned_command_with_nice;

#[derive(Debug, Deserialize)]
struct GitStatusArgs {
    short: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct GitDiffArgs {
    path: Option<String>,
    staged: Option<bool>,
}

impl ToolExecutor {
    pub(super) async fn exec_git_status(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: GitStatusArgs = if args_json.trim().is_empty() {
            GitStatusArgs { short: Some(true) }
        } else {
            serde_json::from_str(args_json)?
        };
        let cmd_str = if args.short.unwrap_or(true) {
            "git status --short --branch"
        } else {
            "git status"
        };
        let (_code, output) = run_bounded_shell(
            &self.cwd,
            cmd_str,
            &self.harness_cpus,
            self.nice_level,
            self.max_build_jobs,
            10,
            &self.keep_env,
        )
        .await?;
        Ok(ToolExecutionOutcome {
            output,
            truncated: false,
            summary: "git_status".to_string(),
            edit_info: None,
        })
    }

    pub(super) async fn exec_git_diff(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: GitDiffArgs = if args_json.trim().is_empty() {
            GitDiffArgs {
                path: None,
                staged: None,
            }
        } else {
            serde_json::from_str(args_json)?
        };
        let mut std_cmd = build_pinned_command_with_nice(
            std::ffi::OsStr::new("git"),
            &self.harness_cpus,
            self.nice_level,
        );
        std_cmd
            .arg("diff")
            .arg(format!("--unified={}", self.git_diff_context));
        if args.staged.unwrap_or(false) {
            std_cmd.arg("--staged");
        }
        if let Some(ref path) = args.path {
            std_cmd.arg("--").arg(path);
        }
        std_cmd
            .current_dir(&self.cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut cmd = tokio::process::Command::from(std_cmd);
        // A timed-out `git diff` must not outlive the call.
        cmd.kill_on_drop(true);
        let out = timeout(Duration::from_secs(10), cmd.output())
            .await
            .map_err(|_| CoreError::Inference("git_diff timed out".to_string()))??;
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let output = if stdout.trim().is_empty() && stderr.trim().is_empty() {
            "[no diff]".to_string()
        } else if stderr.trim().is_empty() {
            stdout
        } else {
            format!("{stdout}\n--- stderr ---\n{stderr}")
        };
        Ok(ToolExecutionOutcome {
            output,
            truncated: false,
            summary: "git_diff".to_string(),
            edit_info: None,
        })
    }
}
