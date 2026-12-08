//! Compact, diff-first tool registry and CPU-isolated tool execution.

pub mod edit;
mod fs;
mod git;
mod lsp;
mod schemas;
mod shell;

use std::path::{Path, PathBuf};

use wisp_ide::IdeBridge;
use wisp_proto::{AdaptiveProfile, ConcurrencyGate};

pub use schemas::{tool_schemas, tool_schemas_filtered};
pub use shell::run_bounded_shell;

use crate::config::WispConfig;
use crate::context::budget::{
    DEFAULT_HEAD_LINES, DEFAULT_MAX_TOOL_BYTES, DEFAULT_TAIL_LINES, truncate_tool_output,
};
use crate::error::CoreError;
use crate::inference::ToolCall;

/// Result of executing one tool call.
#[derive(Debug, Clone)]
pub struct ToolExecutionOutcome {
    /// Possibly truncated output text fed back into the conversation.
    pub output: String,
    /// Whether head+tail truncation occurred.
    pub truncated: bool,
    /// Concise 1-line summary for logs/events.
    pub summary: String,
    /// Optional edit proposal metadata if `edit_file` ran.
    pub edit_info: Option<(String, usize, bool)>,
}

/// Execution policy overrides governing built-in tool availability and approvals.
#[derive(Debug, Clone)]
pub struct ToolPolicy {
    /// Optional explicit allowlist of built-in tool names.
    pub enabled_tools: Option<Vec<String>>,
    /// Built-in tool names excluded from schemas and execution.
    pub disabled_tools: Vec<String>,
    /// Default timeout in seconds for `run_command`.
    pub command_timeout_secs: u64,
    /// Prompt connected IDE interactively before destructive commands when `!auto_approve`.
    pub interactive_approval: bool,
    /// Directory/file names ignored by `find_files`.
    pub find_ignore: Vec<String>,
    /// Unified context lines returned by `git_diff`.
    pub git_diff_context: u32,
}

impl Default for ToolPolicy {
    fn default() -> Self {
        Self {
            enabled_tools: None,
            disabled_tools: Vec::new(),
            command_timeout_secs: 30,
            interactive_approval: true,
            find_ignore: vec![
                ".git".to_string(),
                "target".to_string(),
                "node_modules".to_string(),
            ],
            git_diff_context: 3,
        }
    }
}

/// Shared factory constructing a [`ToolExecutor`] from layered [`WispConfig`] and [`AdaptiveProfile`].
#[must_use]
pub fn build_tool_executor(
    cwd: impl Into<PathBuf>,
    config: &WispConfig,
    profile: &AdaptiveProfile,
    harness_cpus: &[usize],
    auto_approve: bool,
    nice_level: Option<i8>,
) -> ToolExecutor {
    ToolExecutor::with_policy(
        cwd,
        harness_cpus.to_vec(),
        profile.max_build_jobs,
        profile.concurrency_gate,
        auto_approve,
        nice_level,
        ToolPolicy {
            enabled_tools: config.tools.enabled.clone(),
            disabled_tools: config.tools.disabled.clone(),
            command_timeout_secs: config.tools.command_timeout_secs,
            interactive_approval: config.ide.interactive_approval,
            find_ignore: config.tools.find_ignore.clone(),
            git_diff_context: config.tools.git_diff_context,
        },
    )
}

/// Executes tool calls inside a workspace directory with CPU pinning, optional `nice`, and output compaction.
#[derive(Debug, Clone)]
pub struct ToolExecutor {
    cwd: PathBuf,
    harness_cpus: Vec<usize>,
    max_build_jobs: usize,
    concurrency_gate: ConcurrencyGate,
    auto_approve: bool,
    nice_level: Option<i8>,
    enabled_tools: Option<Vec<String>>,
    disabled_tools: Vec<String>,
    command_timeout_secs: u64,
    interactive_approval: bool,
    find_ignore: Vec<String>,
    git_diff_context: u32,
}

impl ToolExecutor {
    /// Construct a new tool executor scoped to `cwd`.
    #[must_use]
    pub fn new(
        cwd: impl Into<PathBuf>,
        harness_cpus: Vec<usize>,
        max_build_jobs: usize,
        concurrency_gate: ConcurrencyGate,
        auto_approve: bool,
    ) -> Self {
        Self::with_nice(
            cwd,
            harness_cpus,
            max_build_jobs,
            concurrency_gate,
            auto_approve,
            Some(10),
        )
    }

    /// Construct a new tool executor with explicit `nice` priority for background spawns.
    #[must_use]
    pub fn with_nice(
        cwd: impl Into<PathBuf>,
        harness_cpus: Vec<usize>,
        max_build_jobs: usize,
        concurrency_gate: ConcurrencyGate,
        auto_approve: bool,
        nice_level: Option<i8>,
    ) -> Self {
        Self::with_policy(
            cwd,
            harness_cpus,
            max_build_jobs,
            concurrency_gate,
            auto_approve,
            nice_level,
            ToolPolicy::default(),
        )
    }

    /// Construct a tool executor honoring full [`ToolPolicy`] settings.
    #[must_use]
    pub fn with_policy(
        cwd: impl Into<PathBuf>,
        harness_cpus: Vec<usize>,
        max_build_jobs: usize,
        concurrency_gate: ConcurrencyGate,
        auto_approve: bool,
        nice_level: Option<i8>,
        policy: ToolPolicy,
    ) -> Self {
        Self {
            cwd: cwd.into(),
            harness_cpus,
            max_build_jobs: max_build_jobs.max(1),
            concurrency_gate,
            auto_approve,
            nice_level,
            enabled_tools: policy.enabled_tools,
            disabled_tools: policy.disabled_tools,
            command_timeout_secs: policy.command_timeout_secs.clamp(1, 300),
            interactive_approval: policy.interactive_approval,
            find_ignore: policy.find_ignore,
            git_diff_context: policy.git_diff_context.min(20),
        }
    }

    fn is_tool_allowed(&self, name: &str) -> bool {
        let allowed = self
            .enabled_tools
            .as_ref()
            .is_none_or(|list| list.iter().any(|item| item == name));
        allowed && !self.disabled_tools.iter().any(|item| item == name)
    }

    pub(super) fn resolve_workspace_path(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.cwd.join(p)
        }
    }

    /// Execute `call`, routing edits and approvals through an optional [`IdeBridge`], compacting verbose outputs.
    pub async fn execute(
        &self,
        call: &ToolCall,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> ToolExecutionOutcome {
        if !self.is_tool_allowed(&call.name) {
            return ToolExecutionOutcome {
                output: format!("tool_denied: '{}' is disabled by policy", call.name),
                truncated: false,
                summary: format!("{} blocked by tool policy", call.name),
                edit_info: None,
            };
        }

        let result = match call.name.as_str() {
            "read_file" => self.exec_read_file(&call.arguments),
            "grep_search" => self.exec_grep(&call.arguments).await,
            "edit_file" => self.exec_edit_file(&call.arguments, ide).await,
            "write_file" => self.exec_write_file(&call.arguments, ide).await,
            "run_command" => self.exec_command(&call.arguments, ide).await,
            "find_files" => self.exec_find_files(&call.arguments),
            "lsp_query" => self.exec_lsp_query(&call.arguments, ide).await,
            "git_status" => self.exec_git_status(&call.arguments).await,
            "git_diff" => self.exec_git_diff(&call.arguments).await,
            other => Err(CoreError::Inference(format!("unknown tool '{other}'"))),
        };

        match result {
            Ok(mut outcome) => {
                let (sliced, truncated) = truncate_tool_output(
                    &outcome.output,
                    DEFAULT_HEAD_LINES,
                    DEFAULT_TAIL_LINES,
                    DEFAULT_MAX_TOOL_BYTES,
                );
                outcome.output = sliced;
                outcome.truncated = truncated;
                outcome
            }
            Err(err) => ToolExecutionOutcome {
                output: format!("tool_error: {err}"),
                truncated: false,
                summary: format!("{} failed: {err}", call.name),
                edit_info: None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    #[tokio::test]
    async fn tool_executor_reads_greps_and_edits_via_search_replace()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let file = dir.path().join("demo.rs");
        fs::write(&file, "fn greet() {\n    println!(\"old\");\n}\n")?;

        let exec = ToolExecutor::new(
            dir.path(),
            Vec::new(),
            2,
            ConcurrencyGate::ThrottledConcurrent,
            true,
        );

        let read_res = exec
            .execute(
                &ToolCall {
                    id: "1".to_string(),
                    name: "read_file".to_string(),
                    arguments: r#"{"path":"demo.rs","start_line":1,"end_line":3}"#.to_string(),
                },
                None,
            )
            .await;
        assert!(read_res.output.contains("println!(\"old\")"));

        let edit_res = exec
            .execute(
                &ToolCall {
                    id: "2".to_string(),
                    name: "edit_file".to_string(),
                    arguments: r#"{"path":"demo.rs","blocks":[{"search":"println!(\"old\");","replace":"println!(\"new\");"}]}"#.to_string(),
                },
                None,
            )
            .await;
        assert!(edit_res.output.contains("wrote 1 hunk(s)"));
        assert!(fs::read_to_string(&file)?.contains("println!(\"new\")"));

        let write_res = exec
            .execute(
                &ToolCall {
                    id: "3".to_string(),
                    name: "write_file".to_string(),
                    arguments:
                        r#"{"path":"created.rs","content":"pub fn ok() -> bool { true }\n"}"#
                            .to_string(),
                },
                None,
            )
            .await;
        assert!(write_res.output.contains("wrote 1 hunk(s)"));
        assert_eq!(
            fs::read_to_string(dir.path().join("created.rs"))?,
            "pub fn ok() -> bool { true }\n"
        );
        Ok(())
    }

    #[tokio::test]
    async fn dev_env_tools_find_files_and_lsp_fallback() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::create_dir_all(dir.path().join("src"))?;
        fs::create_dir_all(dir.path().join("target/debug"))?;
        fs::write(dir.path().join("src/main.rs"), "fn main() {}\n")?;
        fs::write(dir.path().join("target/debug/bin"), "ignored")?;

        let exec = ToolExecutor::new(
            dir.path(),
            Vec::new(),
            1,
            ConcurrencyGate::ThrottledConcurrent,
            true,
        );

        let found = exec
            .execute(
                &ToolCall {
                    id: "f1".to_string(),
                    name: "find_files".to_string(),
                    arguments: "{}".to_string(),
                },
                None,
            )
            .await;
        assert!(found.output.contains("src/main.rs"));
        assert!(!found.output.contains("target/debug/bin"));

        let lsp = exec
            .execute(
                &ToolCall {
                    id: "l1".to_string(),
                    name: "lsp_query".to_string(),
                    arguments: r#"{"action":"diagnostics"}"#.to_string(),
                },
                None,
            )
            .await;
        assert!(lsp.output.contains("unavailable"));
        Ok(())
    }
}
