//! Compact, diff-first tool registry and CPU-isolated tool execution.

pub mod approval;
pub mod context;
pub mod edit;
pub mod error;
mod fs;
mod git;
mod git_guard;
mod lsp;
mod sandbox;
mod schemas;
mod shell;

use std::path::{Path, PathBuf};

use wisp_ide::IdeBridge;
use wisp_proto::AdaptiveProfile;

pub use git_guard::take_sandbox_notices;
pub use sandbox::{sandbox_available, sandbox_warning};
pub use schemas::{tool_schemas, tool_schemas_filtered};
pub use shell::{MAX_COMMAND_TIMEOUT_SECS, run_bounded_shell};

use crate::context::budget::{
    DEFAULT_HEAD_LINES, DEFAULT_MAX_TOOL_BYTES, DEFAULT_TAIL_LINES, read_cap_for,
    tool_output_cap_for, truncate_tool_output,
};
pub use error::ToolError;
use wisp_config::{ShellPolicy, ToolOutputLimits, WispConfig};
use wisp_inference::ToolCall;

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
    /// Let file tools reach paths outside the workspace.
    pub allow_outside_workspace: bool,
    /// What shell commands may see and touch.
    pub shell: ShellPolicy,
    /// Command globs that run without asking.
    pub allow_commands: Vec<String>,
    /// Command globs that are always refused.
    pub deny_commands: Vec<String>,
    /// Size limits of tool results.
    pub output: ToolOutputLimits,
}

impl Default for ToolPolicy {
    fn default() -> Self {
        Self {
            enabled_tools: None,
            disabled_tools: Vec::new(),
            command_timeout_secs: 30,
            interactive_approval: true,
            find_ignore: Vec::new(),
            git_diff_context: 3,
            allow_outside_workspace: false,
            shell: ShellPolicy::default(),
            allow_commands: Vec::new(),
            deny_commands: Vec::new(),
            output: ToolOutputLimits::default(),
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
        auto_approve,
        nice_level,
        ToolPolicy {
            enabled_tools: config.tools.enabled.clone(),
            disabled_tools: config.tools.disabled.clone(),
            command_timeout_secs: config.tools.command_timeout_secs,
            interactive_approval: config.ide.interactive_approval,
            find_ignore: config.tools.find_ignore.clone(),
            git_diff_context: config.tools.git_diff_context,
            allow_outside_workspace: config.tools.allow_outside_workspace,
            shell: config.tools.shell.clone(),
            allow_commands: config.tools.allow_commands.clone(),
            deny_commands: config.tools.deny_commands.clone(),
            output: config.tools.output,
        },
    )
}

/// Executes tool calls inside a workspace directory with CPU pinning, optional `nice`, and output compaction.
#[derive(Debug, Clone)]
pub struct ToolExecutor {
    cwd: PathBuf,
    harness_cpus: Vec<usize>,
    max_build_jobs: usize,
    auto_approve: bool,
    nice_level: Option<i8>,
    enabled_tools: Option<Vec<String>>,
    disabled_tools: Vec<String>,
    command_timeout_secs: u64,
    interactive_approval: bool,
    find_ignore: Vec<String>,
    git_diff_context: u32,
    allow_outside_workspace: bool,
    shell: ShellPolicy,
    allow_commands: Vec<String>,
    deny_commands: Vec<String>,
    read_only: bool,
    approver: Option<approval::SharedApprover>,
    approval_hook: Option<approval::ApprovalHook>,
    journal: Option<wisp_store::journal::EditJournal>,
    output: ToolOutputLimits,
    max_output_bytes: usize,
    max_read_bytes: usize,
}

impl ToolExecutor {
    /// Size tool results for a context window of `max_num_ctx` tokens; see
    /// [`crate::context::budget::tool_output_cap_for`] and
    /// [`crate::context::budget::read_cap_for`].
    #[must_use]
    pub fn with_context_window(mut self, max_num_ctx: u32) -> Self {
        self.max_output_bytes = tool_output_cap_for(max_num_ctx, self.output);
        self.max_read_bytes = read_cap_for(max_num_ctx, self.output);
        self
    }

    /// Plan mode: refuse edits and every command that is not in `tools.allow_commands`.
    #[must_use]
    pub const fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Record every file write in `journal` so `wisp undo` can revert the session.
    #[must_use]
    pub fn with_journal(mut self, journal: Option<wisp_store::journal::EditJournal>) -> Self {
        self.journal = journal;
        self
    }

    /// Journal a write; a journal failure is logged, never fails the edit itself.
    fn journal_write(&self, abs_path: &Path, shown: &str, before: Option<&[u8]>, after: &[u8]) {
        if let Some(j) = &self.journal
            && let Err(e) = j.record(abs_path, shown, before, after)
        {
            tracing::warn!(error = %e, file = %shown, "could not journal edit for undo");
        }
    }

    /// Ask `approver` (e.g. the terminal via the RPC client) before edits and commands when
    /// `auto_approve` is off and no IDE reviewed them.
    #[must_use]
    pub fn with_approver(mut self, approver: Option<approval::SharedApprover>) -> Self {
        self.approver = approver;
        self
    }

    /// Consult the Lua `on_approval` hook before prompting for edits and commands.
    #[must_use]
    pub fn with_approval_hook(mut self, hook: Option<approval::ApprovalHook>) -> Self {
        self.approval_hook = hook;
        self
    }

    /// The Lua policy's verdict, if a hook is set and it decided.
    async fn hook_decision(
        &self,
        kind: &str,
        summary: &str,
        detail: &str,
    ) -> Option<approval::HookDecision> {
        match &self.approval_hook {
            Some(h) => h.decide(kind, summary, detail).await,
            None => None,
        }
    }

    /// Construct a new tool executor scoped to `cwd`.
    #[must_use]
    pub fn new(
        cwd: impl Into<PathBuf>,
        harness_cpus: Vec<usize>,
        max_build_jobs: usize,
        auto_approve: bool,
    ) -> Self {
        Self::with_nice(cwd, harness_cpus, max_build_jobs, auto_approve, Some(10))
    }

    /// Construct a new tool executor with explicit `nice` priority for background spawns.
    #[must_use]
    pub fn with_nice(
        cwd: impl Into<PathBuf>,
        harness_cpus: Vec<usize>,
        max_build_jobs: usize,
        auto_approve: bool,
        nice_level: Option<i8>,
    ) -> Self {
        Self::with_policy(
            cwd,
            harness_cpus,
            max_build_jobs,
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
        auto_approve: bool,
        nice_level: Option<i8>,
        policy: ToolPolicy,
    ) -> Self {
        Self {
            cwd: cwd.into(),
            harness_cpus,
            max_build_jobs: max_build_jobs.max(1),
            auto_approve,
            nice_level,
            enabled_tools: policy.enabled_tools,
            disabled_tools: policy.disabled_tools,
            command_timeout_secs: policy.command_timeout_secs.clamp(1, 300),
            interactive_approval: policy.interactive_approval,
            find_ignore: policy.find_ignore,
            git_diff_context: policy.git_diff_context.min(20),
            allow_outside_workspace: policy.allow_outside_workspace,
            shell: policy.shell,
            allow_commands: policy.allow_commands,
            deny_commands: policy.deny_commands,
            read_only: false,
            approver: None,
            approval_hook: None,
            journal: None,
            output: policy.output,
            max_output_bytes: DEFAULT_MAX_TOOL_BYTES,
            max_read_bytes: DEFAULT_MAX_TOOL_BYTES,
        }
    }

    fn is_tool_allowed(&self, name: &str) -> bool {
        let allowed = self
            .enabled_tools
            .as_ref()
            .is_none_or(|list| list.iter().any(|item| item == name));
        allowed && !self.disabled_tools.iter().any(|item| item == name)
    }

    /// Resolve a model-supplied path against the workspace, refusing anything that escapes it
    /// (absolute paths elsewhere, `..`, or symlinks pointing out) unless
    /// `tools.allow_outside_workspace` is set.
    pub(crate) fn resolve_workspace_path(&self, raw: &str) -> Result<PathBuf, ToolError> {
        let p = Path::new(raw);
        let joined = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.cwd.join(p)
        };
        if self.allow_outside_workspace {
            return Ok(joined);
        }
        let root = self.cwd.canonicalize()?;
        let resolved = resolve_through_existing(&normalize_lexically(&joined))?;
        if resolved.starts_with(&root) {
            Ok(resolved)
        } else {
            Err(ToolError::Config(format!(
                "path `{raw}` is outside the workspace {} (set tools.allow_outside_workspace = true to permit)",
                root.display()
            )))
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
            "read_file" => self.exec_read_file(&call.arguments).await,
            "grep_search" => self.exec_grep(&call.arguments).await,
            "edit_file" => self.exec_edit_file(&call.arguments, ide).await,
            "write_file" => self.exec_write_file(&call.arguments, ide).await,
            "run_command" => self.exec_command(&call.arguments, ide).await,
            "find_files" => self.exec_find_files(&call.arguments).await,
            "lsp_query" => self.exec_lsp_query(&call.arguments, ide).await,
            "git_status" => self.exec_git_status(&call.arguments).await,
            "git_diff" => self.exec_git_diff(&call.arguments).await,
            other => Err(ToolError::Failed(format!("unknown tool '{other}'"))),
        };

        let bounded = |text: &str| {
            truncate_tool_output(
                text,
                DEFAULT_HEAD_LINES,
                DEFAULT_TAIL_LINES,
                self.max_output_bytes,
            )
        };
        match result {
            // These fit whole lines into their cap themselves and say what is missing; cutting
            // the middle out would leave a hole the model does not expect.
            Ok(outcome)
                if matches!(
                    call.name.as_str(),
                    "read_file" | "grep_search" | "find_files"
                ) =>
            {
                outcome
            }
            Ok(mut outcome) => {
                let (sliced, truncated) = bounded(&outcome.output);
                outcome.output = sliced;
                // Keep a tool's own truncation flag (e.g. read_file stopping early).
                outcome.truncated = outcome.truncated || truncated;
                outcome
            }
            Err(err) => {
                let text = err.to_string();
                let (output, truncated) = bounded(&format!("tool_error: {text}"));
                ToolExecutionOutcome {
                    output,
                    truncated,
                    summary: format!(
                        "{} failed: {}",
                        call.name,
                        text.lines().next().unwrap_or_default()
                    ),
                    edit_info: None,
                }
            }
        }
    }
}

/// How many of `lines`, from the start, fit in `cap` bytes with their line ends.
fn lines_that_fit<S: AsRef<str>>(lines: &[S], cap: usize) -> usize {
    let mut used = 0usize;
    lines
        .iter()
        .take_while(|l| {
            used += l.as_ref().len() + 1;
            used <= cap
        })
        .count()
}

/// Whether `path` is or lies in a `.git`, links followed, or is one of the files in another git
/// folder of the workspace `cwd` that make git run something. May look through the whole
/// workspace, so call it off the async threads.
fn inside_git_dir(path: &Path, cwd: &Path) -> bool {
    let is_git = |p: &Path| {
        p.components()
            .any(|c| c.as_os_str().eq_ignore_ascii_case(".git"))
    };
    if is_git(path) {
        return true;
    }
    let Ok(real) = resolve_through_existing(&normalize_lexically(path)) else {
        return false;
    };
    // The names are checked first, since finding the git folders takes a scan.
    let may_run = real.components().any(|c| {
        git_guard::PROTECTED
            .iter()
            .any(|name| c.as_os_str().eq_ignore_ascii_case(name))
    });
    is_git(&real)
        || (may_run
            && git_guard::used_git_dirs(cwd)
                .iter()
                .any(|dir| real.starts_with(dir)))
}

/// Remove `.` and fold `..` components without touching the filesystem.
fn normalize_lexically(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// Canonicalize the deepest existing ancestor of `path` (following symlinks) and re-append
/// the not-yet-existing remainder, so new files can be checked before they are created.
fn resolve_through_existing(path: &Path) -> Result<PathBuf, ToolError> {
    let mut existing = path;
    let mut rest = Vec::new();
    loop {
        match existing.canonicalize() {
            Ok(mut base) => {
                for part in rest.iter().rev() {
                    base.push(part);
                }
                return Ok(base);
            }
            Err(_) => {
                let (Some(parent), Some(name)) = (existing.parent(), existing.file_name()) else {
                    return Ok(path.to_path_buf());
                };
                rest.push(name.to_os_string());
                existing = parent;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: "t".to_string(),
            name: name.to_string(),
            arguments: args.to_string(),
        }
    }

    #[tokio::test]
    async fn grep_dash_patterns_and_sorted_find_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("flags.txt"), "use --verbose here\n")?;
        for name in ["c.rs", "a.rs", "b.rs"] {
            fs::write(dir.path().join(name), "x\n")?;
        }
        let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, true);

        let grep = exec
            .execute(&call("grep_search", r#"{"pattern":"--verbose"}"#), None)
            .await;
        assert!(grep.output.contains("flags.txt"), "{}", grep.output);

        let found = exec
            .execute(
                &call("find_files", r#"{"pattern":".rs","max_results":2}"#),
                None,
            )
            .await;
        assert!(found.output.starts_with("a.rs\nb.rs\n"), "{}", found.output);
        assert!(found.output.contains("showing 2 of 3"));
        assert!(found.truncated);
        Ok(())
    }

    fn plain_executor(dir: &Path) -> ToolExecutor {
        ToolExecutor::new(dir, Vec::new(), 1, true)
    }

    #[tokio::test]
    async fn read_file_returns_whole_lines_without_a_hole_and_scales_with_the_context()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let numbered = |n: usize| -> String { (1..=n).map(|i| format!("line{i}\n")).collect() };
        fs::write(dir.path().join("long.rs"), numbered(5000))?;
        fs::write(dir.path().join("mid.rs"), numbered(100))?;
        fs::write(dir.path().join("wide.js"), "é".repeat(100_000))?;
        let read = async |ctx: u32, args: &str| {
            plain_executor(dir.path())
                .with_context_window(ctx)
                .execute(&call("read_file", args), None)
                .await
        };
        // The line numbers returned, which must follow each other.
        let lines = |out: &str| -> Vec<usize> {
            out.lines()
                .filter_map(|l| l.split_once('|')?.0.parse().ok())
                .collect()
        };

        let mid = read(4096, r#"{"path":"mid.rs"}"#).await;
        assert_eq!(lines(&mid.output), (1..=100).collect::<Vec<_>>());
        assert!(
            !mid.truncated && !mid.output.contains('['),
            "{}",
            mid.output
        );

        let mut last = 0;
        for ctx in [4096, 32768, 131_072] {
            let got = read(ctx, r#"{"path":"long.rs"}"#).await;
            let seen = lines(&got.output);
            assert_eq!(seen, (1..=seen.len()).collect::<Vec<_>>());
            assert!(seen.len() > last, "a bigger window reads more");
            last = seen.len();
            let next = format!("start_line={}", last + 1);
            assert!(got.truncated && got.output.contains(&next), "{next}");
        }

        let ranged = read(
            4096,
            r#"{"path":"long.rs","start_line":149,"end_line":150}"#,
        )
        .await;
        assert_eq!(
            ranged.output,
            "149|line149\n150|line150\n[lines 149-150 of 5000]\n"
        );
        let past = read(4096, r#"{"path":"mid.rs","start_line":101}"#).await;
        assert!(past.output.contains("EOF after line 100"));
        let backwards = read(4096, r#"{"path":"mid.rs","start_line":5,"end_line":2}"#).await;
        assert_eq!(lines(&backwards.output), [5]);

        let wide = read(4096, r#"{"path":"wide.js"}"#).await;
        assert!(wide.output.contains("line 1 is cut"));
        assert!(wide.output.len() < 3000, "{}", wide.output.len());
        Ok(())
    }

    #[tokio::test]
    async fn grep_never_hides_matches_silently() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let many = |n: usize| "needle\n".repeat(n);
        fs::write(dir.path().join("a.rs"), many(8))?;
        fs::write(dir.path().join("b.rs"), many(300))?;
        fs::write(dir.path().join("c.rs"), many(2))?;
        let exec = plain_executor(dir.path());
        let grep = async |args: &str| exec.execute(&call("grep_search", args), None).await;

        let few = grep(r#"{"pattern":"needle","path":"a.rs"}"#).await;
        assert_eq!(few.output.lines().count(), 8, "{}", few.output);
        assert!(few.output.starts_with("a.rs:1:needle\n"), "{}", few.output);
        assert!(!few.truncated);

        for (args, shown) in [
            (r#"{"pattern":"needle"}"#, 40),
            (r#"{"pattern":"needle","max_matches":100}"#, 100),
        ] {
            let all = grep(args).await;
            let hits = all.output.lines().filter(|l| !l.starts_with('[')).count();
            assert_eq!(hits, shown, "{}", all.output);
            let rest = 308 - shown;
            for part in [
                format!("showing {shown} of 310 matches"),
                format!("b.rs ({rest})"),
                "c.rs (2)".to_string(),
            ] {
                assert!(all.output.contains(&part), "{part}: {}", all.output);
            }
            assert!(all.truncated);
        }

        let broken = grep(r#"{"pattern":"needle("}"#).await;
        assert!(broken.output.contains("exact text"), "{}", broken.output);
        Ok(())
    }

    #[tokio::test]
    async fn grep_output_is_relative_and_width_capped() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::create_dir(dir.path().join("src"))?;
        let wide = format!("needle {}\n", "x".repeat(1000));
        fs::write(dir.path().join("src/lib.rs"), &wide)?;
        let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, true);
        let grep = exec
            .execute(&call("grep_search", r#"{"pattern":"needle"}"#), None)
            .await;
        assert!(grep.output.starts_with("src/lib.rs:1:"), "{}", grep.output);
        assert!(
            !grep.output.contains(&dir.path().display().to_string()),
            "{}",
            grep.output
        );
        assert!(grep.output.len() < 300, "{}", grep.output.len());
        Ok(())
    }

    fn ruled_executor(dir: &Path, auto_approve: bool, read_only: bool) -> ToolExecutor {
        ToolExecutor::with_policy(
            dir,
            Vec::new(),
            1,
            auto_approve,
            None,
            ToolPolicy {
                allow_commands: vec!["echo ok*".to_string()],
                deny_commands: vec!["rm *".to_string(), "git push*".to_string()],
                ..ToolPolicy::default()
            },
        )
        .with_read_only(read_only)
    }

    fn cmd(command: &str) -> ToolCall {
        call(
            "run_command",
            &serde_json::json!({ "command": command }).to_string(),
        )
    }

    #[tokio::test]
    async fn command_rules_and_plan_mode() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;

        // Deny wins even with auto-approve.
        let auto = ruled_executor(dir.path(), true, false);
        let out = auto.execute(&cmd("rm -rf build"), None).await;
        assert!(
            out.output.contains("denied pattern `rm *`"),
            "{}",
            out.output
        );
        // A denied command is found inside a chain, a pipe or a subshell too.
        for chained in [
            "cd x && git push origin",
            "true; git push",
            "(cd x\ngit push)",
            "echo $(git push)",
        ] {
            let out = auto.execute(&cmd(chained), None).await;
            assert!(out.output.contains("denied pattern"), "{}", out.output);
        }

        // Allow-listed commands run without any approver or IDE.
        let asking = ruled_executor(dir.path(), false, false);
        let out = asking.execute(&cmd("echo ok-there"), None).await;
        assert!(out.output.contains("ok-there"), "{}", out.output);
        // Chaining never counts as allow-listed: with nobody to ask, it is refused.
        let out = asking.execute(&cmd("echo ok; touch pwned"), None).await;
        assert!(out.output.contains("tool_error"), "{}", out.output);
        assert!(!dir.path().join("pwned").exists());

        // Plan mode: no edits, no other commands, allow-listed ones still run.
        let plan = ruled_executor(dir.path(), true, true);
        let out = plan
            .execute(
                &call("write_file", r#"{"path":"a.txt","content":"x"}"#),
                None,
            )
            .await;
        assert!(out.output.contains("plan mode"), "{}", out.output);
        assert!(!dir.path().join("a.txt").exists());
        let out = plan.execute(&cmd("touch b.txt"), None).await;
        assert!(out.output.contains("plan mode"), "{}", out.output);
        assert!(!dir.path().join("b.txt").exists());
        let out = plan.execute(&cmd("echo ok-plan"), None).await;
        assert!(out.output.contains("ok-plan"), "{}", out.output);
        Ok(())
    }

    #[test]
    fn workspace_paths_are_contained() -> Result<(), Box<dyn std::error::Error>> {
        let outer = TempDir::new()?;
        let ws = outer.path().join("ws");
        fs::create_dir_all(ws.join("src"))?;
        fs::write(outer.path().join("secret.txt"), "s")?;
        let exec = ToolExecutor::new(&ws, Vec::new(), 1, true);

        assert!(exec.resolve_workspace_path("src/lib.rs").is_ok());
        assert!(exec.resolve_workspace_path("new/dir/file.rs").is_ok());
        assert!(exec.resolve_workspace_path("src/../src/x.rs").is_ok());
        assert!(exec.resolve_workspace_path("../secret.txt").is_err());
        assert!(exec.resolve_workspace_path("src/../../secret.txt").is_err());
        assert!(exec.resolve_workspace_path("/etc/passwd").is_err());
        let inside_abs = ws.join("src").display().to_string();
        assert!(exec.resolve_workspace_path(&inside_abs).is_ok());

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outer.path(), ws.join("escape"))?;
            assert!(exec.resolve_workspace_path("escape/secret.txt").is_err());
        }

        let open = ToolExecutor::with_policy(
            &ws,
            Vec::new(),
            1,
            true,
            None,
            ToolPolicy {
                allow_outside_workspace: true,
                ..ToolPolicy::default()
            },
        );
        assert!(open.resolve_workspace_path("../secret.txt").is_ok());
        Ok(())
    }

    #[tokio::test]
    async fn tool_executor_reads_greps_and_edits_via_search_replace()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let file = dir.path().join("demo.rs");
        fs::write(&file, "fn greet() {\n    println!(\"old\");\n}\n")?;

        let exec = ToolExecutor::new(dir.path(), Vec::new(), 2, true);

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

        let exec = ToolExecutor::with_policy(
            dir.path(),
            Vec::new(),
            1,
            true,
            None,
            ToolPolicy {
                find_ignore: vec!["target".to_string()],
                ..ToolPolicy::default()
            },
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

    #[tokio::test]
    async fn find_files_does_not_follow_symlinked_directories()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let outside = TempDir::new()?;
        fs::write(outside.path().join("secret.txt"), "x\n")?;
        fs::write(dir.path().join("a.txt"), "x\n")?;
        std::os::unix::fs::symlink(".", dir.path().join("loop"))?;
        std::os::unix::fs::symlink(outside.path(), dir.path().join("out"))?;
        let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, true);
        let found = exec.execute(&call("find_files", "{}"), None).await;
        assert_eq!(found.output, "a.txt");
        let none = exec
            .execute(&call("grep_search", r#"{"pattern":"zzz_none"}"#), None)
            .await;
        assert!(none.summary.contains("0 hits"), "{}", none.summary);
        Ok(())
    }

    /// Answers every question the same way and remembers what it was asked.
    struct Answer(bool, std::sync::Mutex<Vec<String>>);

    #[async_trait::async_trait]
    impl approval::Approver for Answer {
        async fn approve(&self, kind: &str, _summary: &str, _detail: &str) -> bool {
            if let Ok(mut asked) = self.1.lock() {
                asked.push(kind.to_string());
            }
            self.0
        }
    }

    #[tokio::test]
    async fn edits_in_linked_git_folders_are_asked_about() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let root = dir.path();
        for git_dir in ["store", "linked", "lookalike"] {
            for part in ["objects", "refs", "hooks"] {
                fs::create_dir_all(root.join(git_dir).join(part))?;
            }
        }
        fs::create_dir_all(root.join("sub"))?;
        fs::create_dir_all(root.join("src/hooks"))?;
        fs::write(root.join(".git"), "gitdir: store\n")?;
        std::os::unix::fs::symlink("../linked", root.join("sub/.git"))?;
        let exec = ruled_executor(root, true, false);
        for (path, asks) in [
            ("store/hooks/pre-commit", true),
            ("store/config", true),
            ("linked/hooks/pre-commit", true),
            ("lookalike/hooks/pre-commit", false),
            ("src/hooks/use_state.js", false),
            ("config", false),
        ] {
            let args = serde_json::json!({ "path": path, "content": "x\n" }).to_string();
            let out = exec.execute(&call("write_file", &args), None).await.output;
            assert_eq!(
                out.contains("need the user's approval"),
                asks,
                "{path}: {out}"
            );
            assert_eq!(root.join(path).exists(), !asks, "{path}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn edits_inside_git_are_asked_about_even_with_auto_approve()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::create_dir_all(dir.path().join(".git/hooks"))?;
        std::os::unix::fs::symlink(".git/hooks", dir.path().join("link"))?;
        let hook = dir.path().join(".git/hooks/pre-commit");
        let write = |path: &str| ToolCall {
            id: "1".to_string(),
            name: "write_file".to_string(),
            arguments: serde_json::json!({ "path": path, "content": "#!/bin/sh\n" }).to_string(),
        };
        // Nobody to ask.
        let exec = ruled_executor(dir.path(), true, false);
        for path in [
            ".git/hooks/pre-commit",
            "link/pre-commit",
            "src/../.GIT/config",
        ] {
            let out = exec.execute(&write(path), None).await.output;
            assert!(out.contains("need the user's approval"), "{path}: {out}");
        }
        assert!(!hook.exists());
        // Other files, also ones that only look similar, are still approved.
        exec.execute(&write(".gitignore"), None).await;
        assert!(dir.path().join(".gitignore").exists());

        for (answer, written) in [(false, false), (true, true)] {
            let user = std::sync::Arc::new(Answer(answer, std::sync::Mutex::default()));
            let exec = ruled_executor(dir.path(), true, false)
                .with_approver(Some(approval::SharedApprover(user.clone())));
            exec.execute(&write(".git/hooks/pre-commit"), None).await;
            assert_eq!(hook.exists(), written);
            exec.execute(&write("a.txt"), None).await;
            let asked = user.1.lock().map_err(|e| e.to_string())?.clone();
            assert_eq!(asked, ["git"], "only .git is asked about");
        }
        Ok(())
    }
}
