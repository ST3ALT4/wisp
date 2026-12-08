//! Compact, diff-first tool registry and CPU-isolated tool execution.

pub mod edit;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::time::timeout;
use wisp_ide::{IdeBridge, LspQuery, LspQueryKind};
use wisp_proto::{AdaptiveProfile, ConcurrencyGate, DiffHunk};

use self::edit::{SearchReplaceBlock, apply_search_replace_text, write_file_atomic};
use crate::config::WispConfig;
use crate::context::budget::{
    DEFAULT_HEAD_LINES, DEFAULT_MAX_TOOL_BYTES, DEFAULT_TAIL_LINES, truncate_tool_output,
};
use crate::error::CoreError;
use crate::inference::ToolCall;
use crate::sysprobe::build_pinned_command_with_nice;

/// Default maximum lines returned by `read_file` in a single call.
const MAX_READ_LINES: usize = 120;

/// Default maximum matches returned by `grep_search`.
const DEFAULT_MAX_GREP_MATCHES: usize = 40;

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

/// Return canonically sorted tool JSON schemas capped to `max_tools`.
#[must_use]
pub fn tool_schemas(max_tools: usize) -> Vec<serde_json::Value> {
    tool_schemas_filtered(max_tools, None, &[])
}

/// Return filtered tool JSON schemas respecting optional allowlist, denylist, and `max_tools`.
#[must_use]
pub fn tool_schemas_filtered(
    max_tools: usize,
    enabled: Option<&[String]>,
    disabled: &[String],
) -> Vec<serde_json::Value> {
    let mut all = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Apply targeted SEARCH/REPLACE diff blocks to an existing file.",
                "parameters": {
                    "type": "object",
                    "required": ["path", "blocks"],
                    "properties": {
                        "path": { "type": "string", "description": "Workspace-relative or absolute file path." },
                        "blocks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["search", "replace"],
                                "properties": {
                                    "search": { "type": "string" },
                                    "replace": { "type": "string" }
                                }
                            }
                        }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace files for a substring or pattern.",
                "parameters": {
                    "type": "object",
                    "required": ["pattern"],
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "max_matches": { "type": "integer" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a bounded line range from a file (max 120 lines per call).",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer", "minimum": 1 },
                        "end_line": { "type": "integer", "minimum": 1 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a short bounded shell command pinned to harness CPUs.",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": { "type": "string" },
                        "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 120 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "find_files",
                "description": "List workspace files (ignoring build/VCS dirs) without running shell commands.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "pattern": { "type": "string", "description": "Optional case-insensitive substring filter." },
                        "max_results": { "type": "integer", "minimum": 1, "maximum": 200 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "lsp_query",
                "description": "Query the connected IDE's LSP for diagnostics, definition, references, hover, or symbols.",
                "parameters": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": { "type": "string", "enum": ["diagnostics", "definition", "references", "hover", "symbols"] },
                        "path": { "type": "string" },
                        "line": { "type": "integer", "minimum": 1 },
                        "col": { "type": "integer", "minimum": 1 },
                        "max_results": { "type": "integer", "minimum": 1, "maximum": 50 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "git_status",
                "description": "Show compact git branch and working tree status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "short": { "type": "boolean" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "git_diff",
                "description": "Show compact unified git diff for unstaged or staged changes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "staged": { "type": "boolean" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create a new file or overwrite an existing file atomically.",
                "parameters": {
                    "type": "object",
                    "required": ["path", "content"],
                    "properties": {
                        "path": { "type": "string", "description": "Workspace-relative or absolute file path." },
                        "content": { "type": "string", "description": "Full file contents to write." }
                    }
                }
            }
        }),
    ];
    all.retain(|schema| {
        let name = schema["function"]["name"].as_str().unwrap_or("");
        let allowed = enabled.is_none_or(|list| list.iter().any(|item| item == name));
        let not_denied = !disabled.iter().any(|item| item == name);
        allowed && not_denied
    });
    all.truncate(max_tools.max(1));
    all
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

    fn resolve_workspace_path(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.cwd.join(p)
        }
    }

    fn exec_read_file(&self, args_json: &str) -> Result<ToolExecutionOutcome, CoreError> {
        let args: ReadFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path);
        let raw = fs::read_to_string(&path)?;
        let lines: Vec<&str> = raw.lines().collect();
        let start = args.start_line.unwrap_or(1).max(1);
        let end = args
            .end_line
            .unwrap_or(start + MAX_READ_LINES - 1)
            .min(start + MAX_READ_LINES - 1)
            .min(lines.len().max(1));

        if lines.is_empty() || start > lines.len() {
            return Ok(ToolExecutionOutcome {
                output: format!("[empty or EOF after line {}]", lines.len()),
                truncated: false,
                summary: format!("read {} (0 lines)", args.path),
                edit_info: None,
            });
        }

        let mut out = String::new();
        for idx in start..=end {
            out.push_str(&format!("{idx:>4} | {}\n", lines[idx - 1]));
        }
        Ok(ToolExecutionOutcome {
            output: out,
            truncated: end < lines.len(),
            summary: format!("read {}:{start}-{end}", args.path),
            edit_info: None,
        })
    }

    async fn exec_grep(&self, args_json: &str) -> Result<ToolExecutionOutcome, CoreError> {
        let args: GrepArgs = serde_json::from_str(args_json)?;
        let target = args
            .path
            .as_deref()
            .map(|p| self.resolve_workspace_path(p))
            .unwrap_or_else(|| self.cwd.clone());
        let max_matches = args
            .max_matches
            .unwrap_or(DEFAULT_MAX_GREP_MATCHES)
            .clamp(1, 100);

        let mut cmd = build_pinned_command_with_nice(
            std::ffi::OsStr::new("rg"),
            &self.harness_cpus,
            self.nice_level,
        );
        cmd.arg("--line-number")
            .arg("--no-heading")
            .arg("--max-count")
            .arg("5")
            .arg(&args.pattern)
            .arg(&target)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut async_cmd = tokio::process::Command::from(cmd);
        let output = match timeout(Duration::from_secs(10), async_cmd.output()).await {
            Ok(Ok(out)) => String::from_utf8_lossy(&out.stdout).into_owned(),
            _ => simple_walk_grep(&target, &args.pattern, max_matches)?,
        };

        let mut lines: Vec<&str> = output.lines().take(max_matches).collect();
        if lines.is_empty() {
            lines.push("[no matches]");
        }
        let joined = lines.join("\n");
        Ok(ToolExecutionOutcome {
            output: joined,
            truncated: false,
            summary: format!("grep '{}' ({} hits)", args.pattern, lines.len()),
            edit_info: None,
        })
    }

    async fn exec_edit_file(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: EditFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path);
        let original = fs::read_to_string(&path)?;
        let (updated, hunks): (String, Vec<DiffHunk>) =
            apply_search_replace_text(&original, &args.blocks, &args.path)?;
        self.apply_or_propose_file_change(&args.path, &path, &updated, &hunks, "edit_file", ide)
            .await
    }

    async fn exec_write_file(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: WriteFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path);
        let old_lines = if path.is_file() {
            fs::read_to_string(&path)
                .map(|s| s.lines().map(ToString::to_string).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let hunks = vec![DiffHunk {
            file: args.path.clone(),
            start_line: 1,
            old_lines,
            new_lines: args.content.lines().map(ToString::to_string).collect(),
            rationale: "write_file".to_string(),
        }];
        self.apply_or_propose_file_change(
            &args.path,
            &path,
            &args.content,
            &hunks,
            "write_file",
            ide,
        )
        .await
    }

    async fn apply_or_propose_file_change(
        &self,
        display_path: &str,
        abs_path: &Path,
        updated: &str,
        hunks: &[DiffHunk],
        tool_name: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let hunk_count = hunks.len();
        if let Some(bridge) = ide {
            let abs_str = abs_path.display().to_string();
            let ide_label = bridge.ide_name().to_string();
            if let Ok(true) = bridge
                .propose_diff(&abs_str, hunks, self.auto_approve)
                .await
            {
                return Ok(ToolExecutionOutcome {
                    output: format!("applied {hunk_count} hunk(s) in {ide_label}: {display_path}"),
                    truncated: false,
                    summary: format!("updated {display_path} via {ide_label} ({hunk_count} hunks)"),
                    edit_info: Some((display_path.to_string(), hunk_count, true)),
                });
            }
            if !self.auto_approve {
                return Ok(ToolExecutionOutcome {
                    output: format!(
                        "proposed {hunk_count} hunk(s) in {ide_label} for {display_path} (awaiting user acceptance)"
                    ),
                    truncated: false,
                    summary: format!("proposed {display_path} ({hunk_count} hunks)"),
                    edit_info: Some((display_path.to_string(), hunk_count, false)),
                });
            }
        }

        if !self.auto_approve {
            return Ok(ToolExecutionOutcome {
                output: format!(
                    "{tool_name} skipped (auto_approve=false and no interactive confirmation): {display_path} ({hunk_count} hunks)"
                ),
                truncated: false,
                summary: format!("pending approval: {display_path}"),
                edit_info: Some((display_path.to_string(), hunk_count, false)),
            });
        }

        let _ = write_file_atomic(abs_path, updated)?;
        Ok(ToolExecutionOutcome {
            output: format!("wrote {hunk_count} hunk(s) to {display_path}"),
            truncated: false,
            summary: format!("wrote {display_path} ({hunk_count} hunks)"),
            edit_info: Some((display_path.to_string(), hunk_count, true)),
        })
    }

    async fn exec_command(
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

fn simple_walk_grep(root: &Path, pattern: &str, max_matches: usize) -> Result<String, CoreError> {
    let mut hits = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if hits.len() >= max_matches {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str())
                && (name == ".git" || name == "target" || name == "node_modules")
            {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file()
                && let Ok(text) = fs::read_to_string(&p)
            {
                for (idx, line) in text.lines().enumerate() {
                    if line.contains(pattern) {
                        hits.push(format!("{}:{}:{}", p.display(), idx + 1, line.trim()));
                        if hits.len() >= max_matches {
                            break;
                        }
                    }
                }
            }
        }
    }
    Ok(hits.join("\n"))
}

#[derive(Debug, Deserialize)]
struct ReadFileArgs {
    path: String,
    start_line: Option<usize>,
    end_line: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GrepArgs {
    pattern: String,
    path: Option<String>,
    max_matches: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct EditFileArgs {
    path: String,
    blocks: Vec<SearchReplaceBlock>,
}

#[derive(Debug, Deserialize)]
struct RunCommandArgs {
    command: String,
    timeout_secs: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct FindFilesArgs {
    path: Option<String>,
    pattern: Option<String>,
    max_results: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct LspQueryArgs {
    action: String,
    path: Option<String>,
    line: Option<u32>,
    col: Option<u32>,
    max_results: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GitStatusArgs {
    short: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct GitDiffArgs {
    path: Option<String>,
    staged: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct WriteFileArgs {
    path: String,
    content: String,
}

impl ToolExecutor {
    fn exec_find_files(&self, args_json: &str) -> Result<ToolExecutionOutcome, CoreError> {
        let args: FindFilesArgs = if args_json.trim().is_empty() {
            FindFilesArgs {
                path: None,
                pattern: None,
                max_results: None,
            }
        } else {
            serde_json::from_str(args_json)?
        };
        let target = args
            .path
            .as_deref()
            .map(|p| self.resolve_workspace_path(p))
            .unwrap_or_else(|| self.cwd.clone());
        let max_results = args.max_results.unwrap_or(60).clamp(1, 200);
        let needle = args
            .pattern
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let mut files = Vec::new();
        let mut stack = vec![target];
        while let Some(dir) = stack.pop() {
            if files.len() >= max_results {
                break;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(name) = p.file_name().and_then(|n| n.to_str())
                    && self.find_ignore.iter().any(|ig| ig == name)
                {
                    continue;
                }
                if p.is_dir() {
                    stack.push(p);
                } else if p.is_file() {
                    let rel = p
                        .strip_prefix(&self.cwd)
                        .map(|r| r.display().to_string())
                        .unwrap_or_else(|_| p.display().to_string());
                    if let Some(ref pat) = needle
                        && !rel.to_ascii_lowercase().contains(pat)
                    {
                        continue;
                    }
                    files.push(rel);
                    if files.len() >= max_results {
                        break;
                    }
                }
            }
        }
        files.sort();
        let count = files.len();
        let output = if files.is_empty() {
            "[no files]".to_string()
        } else {
            files.join("\n")
        };
        Ok(ToolExecutionOutcome {
            output,
            truncated: false,
            summary: format!("find_files ({count} files)"),
            edit_info: None,
        })
    }

    async fn exec_lsp_query(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: LspQueryArgs = serde_json::from_str(args_json)?;
        let action = match args.action.trim().to_ascii_lowercase().as_str() {
            "diagnostics" => LspQueryKind::Diagnostics,
            "definition" => LspQueryKind::Definition,
            "references" => LspQueryKind::References,
            "hover" => LspQueryKind::Hover,
            "symbols" => LspQueryKind::Symbols,
            other => {
                return Err(CoreError::Inference(format!(
                    "unknown lsp_query action '{other}'"
                )));
            }
        };
        let Some(bridge) = ide else {
            return Ok(ToolExecutionOutcome {
                output: "lsp unavailable: no active IDE bridge connected".to_string(),
                truncated: false,
                summary: format!("lsp_query {} (unavailable)", args.action),
                edit_info: None,
            });
        };

        let query = LspQuery {
            action,
            path: args.path,
            line: args.line,
            col: args.col,
            max_results: args.max_results.unwrap_or(20).clamp(1, 50),
        };
        let output = match bridge.lsp_query(&query).await {
            Ok(res) => res,
            Err(err) => format!("lsp_query unavailable: {err}"),
        };
        Ok(ToolExecutionOutcome {
            output,
            truncated: false,
            summary: format!("lsp_query {}", args.action),
            edit_info: None,
        })
    }

    async fn exec_git_status(&self, args_json: &str) -> Result<ToolExecutionOutcome, CoreError> {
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
        )
        .await?;
        Ok(ToolExecutionOutcome {
            output,
            truncated: false,
            summary: "git_status".to_string(),
            edit_info: None,
        })
    }

    async fn exec_git_diff(&self, args_json: &str) -> Result<ToolExecutionOutcome, CoreError> {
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

#[cfg(test)]
mod tests {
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
