//! Filesystem read, search, find, edit, and atomic write tool implementations.

use std::fs;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::io::AsyncReadExt;
use tokio::time::timeout;
use wisp_ide::{IdeBridge, IdeError};
use wisp_proto::DiffHunk;

use super::edit::{SearchReplaceBlock, apply_hunks, apply_search_replace_text, write_file_atomic};
use super::{ToolExecutionOutcome, ToolExecutor, lines_that_fit};
use crate::ToolError;
use wisp_sysprobe::build_pinned_command_with_nice;

/// Widest line kept in `grep_search` output; longer (minified/generated) lines are cut.
const MAX_GREP_LINE_CHARS: usize = 200;

/// Search output read at most; a pattern that matches everything is stopped there.
const MAX_SEARCH_BYTES: u64 = 8 * 1024 * 1024;
/// Files named in the note about matches that were left out.
const MAX_FILES_NAMED: usize = 15;

/// Largest file that is read whole (edits, `@mentions`, the search without `rg` and `grep`).
pub(crate) const MAX_WHOLE_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// `read_file` looks at most this far into a file for the lines it wants and their total.
const MAX_READ_SCAN_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum matches returned by `grep_search`.
const DEFAULT_MAX_GREP_MATCHES: usize = 40;
/// Most matches a call can ask for.
const MAX_GREP_MATCHES: usize = 100;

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
struct WriteFileArgs {
    path: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct FindFilesArgs {
    path: Option<String>,
    pattern: Option<String>,
    max_results: Option<usize>,
}

impl ToolExecutor {
    pub(super) async fn exec_read_file(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: ReadFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path)?;
        let start = args.start_line.unwrap_or(1).max(1);
        let end_line = args.end_line;
        let cap = self.max_read_bytes;
        let got = blocking(move || {
            let last = end_line.unwrap_or(usize::MAX).max(start);
            read_line_range(open_regular(&path)?, start, last, cap, MAX_READ_SCAN_BYTES)
        })
        .await?;
        if start > got.total {
            if got.partial {
                return Err(ToolError::Failed(format!(
                    "line {start} was not reached in the first {} MiB of the file; use run_command \
                     (tail, sed) for this part",
                    MAX_READ_SCAN_BYTES / (1024 * 1024)
                )));
            }
            return Ok(ToolExecutionOutcome {
                output: format!("[empty or EOF after line {}]", got.total),
                truncated: false,
                summary: format!("read {} (0 lines)", args.path),
                edit_info: None,
            });
        }
        let total = format!(
            "{}{}",
            if got.partial { "more than " } else { "" },
            got.total
        );
        let mut out = got.text;
        let end = got.end;
        let wanted_end = end_line.unwrap_or(got.total).min(got.total);
        let more = end < got.total || got.partial;
        if end < wanted_end {
            out.push_str(&format!(
                "[lines {start}-{end} of {total}; continue with start_line={}, or grep_search for what you need]\n",
                end + 1
            ));
        } else if more {
            out.push_str(&format!("[lines {start}-{end} of {total}]\n"));
        }
        Ok(ToolExecutionOutcome {
            output: out,
            truncated: more,
            summary: format!("read {}:{start}-{end}", args.path),
            edit_info: None,
        })
    }

    /// Run `rg` or `grep -E` for `pattern` under `target`; `None` when the tool is missing,
    /// times out or fails (any exit other than 0/1 without output), so the caller can fall back.
    /// Hits come as `path\0line:text`, so that a `:` in a path does no harm.
    async fn run_search(&self, tool: &str, pattern: &str, target: &Path) -> Option<String> {
        let mut cmd = build_pinned_command_with_nice(
            std::ffi::OsStr::new(tool),
            &self.harness_cpus,
            self.nice_level,
        );
        if tool == "rg" {
            cmd.args(["--line-number", "--no-heading", "--with-filename", "--null"]);
        } else {
            // grep does not read .gitignore, so skip the usual heavy directories and binaries.
            cmd.args(["-rnEIH", "--null"]);
            for dir in &self.find_ignore {
                cmd.arg(format!("--exclude-dir={dir}"));
            }
        }
        // `-e` + `--` so patterns or paths starting with `-` are never read as flags.
        cmd.arg("-e")
            .arg(pattern)
            .arg("--")
            .arg(target)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut async_cmd = tokio::process::Command::from(cmd);
        async_cmd.kill_on_drop(true);
        let mut child = async_cmd.spawn().ok()?;
        let mut stdout = child.stdout.take()?.take(MAX_SEARCH_BYTES);
        let search = async {
            let mut out = Vec::new();
            stdout.read_to_end(&mut out).await.ok()?;
            if out.len() as u64 >= MAX_SEARCH_BYTES {
                // Enough: it would block on the full pipe, so it is not waited for.
                return Some((None, out));
            }
            Some((child.wait().await.ok()?.code(), out))
        };
        let (code, out) = timeout(Duration::from_secs(10), search).await.ok()??;
        // Exit 0 = matches, 1 = none. Anything else (2 = bad pattern, 126/127 = the tool is
        // missing behind a `nice`/`taskset` wrapper, signals) with no output is a failure, so
        // the caller falls back instead of reporting "no matches".
        (matches!(code, Some(0 | 1)) || !out.is_empty())
            .then(|| String::from_utf8_lossy(&out).into_owned())
    }

    pub(super) async fn exec_grep(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: GrepArgs = serde_json::from_str(args_json)?;
        let target = args
            .path
            .as_deref()
            .map(|p| self.resolve_workspace_path(p))
            .transpose()?
            .unwrap_or_else(|| self.cwd.clone());
        let max_matches = args
            .max_matches
            .unwrap_or(DEFAULT_MAX_GREP_MATCHES)
            .clamp(1, MAX_GREP_MATCHES);

        let mut literal = false;
        let mut too_big = 0;
        let output = match self.run_search("rg", &args.pattern, &target).await {
            Some(out) => out,
            // No ripgrep (or it rejected the pattern): POSIX extended regex via grep, and only
            // then a literal substring walk.
            None => match self.run_search("grep", &args.pattern, &target).await {
                Some(out) => out,
                None => {
                    literal = true;
                    let (pattern, ignore) = (args.pattern.clone(), self.find_ignore.clone());
                    let (out, skipped) =
                        blocking(move || Ok(simple_walk_grep(&target, &pattern, &ignore))).await?;
                    too_big = skipped;
                    out
                }
            },
        };
        let capped = output.len() as u64 >= MAX_SEARCH_BYTES;

        // Paths relative to the workspace and capped line width: every hit otherwise repeats
        // the absolute cwd, and one minified line can fill a small context window.
        let root = self.cwd.canonicalize().unwrap_or_else(|_| self.cwd.clone());
        let mut hits: Vec<(&str, u64, &str)> = output
            .lines()
            .filter_map(|l| {
                let (path, rest) = l.split_once('\0')?;
                let path = [&self.cwd, &root]
                    .iter()
                    .find_map(|dir| Path::new(path).strip_prefix(dir).ok()?.to_str())
                    .filter(|p| !p.is_empty())
                    .unwrap_or(path);
                let (line, text) = rest.split_once(':')?;
                Some((path, line.parse().ok()?, text))
            })
            .collect();
        // `rg` searches files in parallel, so its order changes from run to run.
        hits.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut lines: Vec<String> = hits
            .iter()
            .take(max_matches)
            .map(|(path, line, text)| shorten_grep_line(&format!("{path}:{line}:{text}")))
            .collect();
        lines.truncate(lines_that_fit(&lines, self.max_output_bytes));
        let (shown, total) = (lines.len(), hits.len());
        if shown < total {
            lines.push(left_out_note(&hits, shown, capped));
        }
        if total == 0 {
            lines.push("[no matches]".to_string());
        }
        if literal {
            lines.push(
                "[searched for the exact text: the pattern is not a valid regular expression, or \
                 neither rg nor grep is installed]"
                    .to_string(),
            );
        }
        if too_big > 0 {
            lines.push(format!(
                "[{too_big} files over {} MiB were not searched]",
                MAX_WHOLE_FILE_BYTES / (1024 * 1024)
            ));
        }
        Ok(ToolExecutionOutcome {
            output: lines.join("\n"),
            truncated: shown < total,
            summary: format!("grep '{}' ({total} hits)", args.pattern),
            edit_info: None,
        })
    }

    pub(super) async fn exec_edit_file(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: EditFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path)?;
        let target = path.clone();
        let bytes = blocking(move || read_whole(&target)).await?;
        let original = String::from_utf8(bytes)
            .map_err(|_| ToolError::Failed(format!("{} is not a UTF-8 text file", args.path)))?;
        let (updated, hunks): (String, Vec<DiffHunk>) =
            apply_search_replace_text(&original, &args.blocks, &args.path)?;
        let change = FileChange {
            display_path: &args.path,
            abs_path: &path,
            original: Some(original.as_bytes()),
            updated: &updated,
            hunks: &hunks,
            tool_name: "edit_file",
        };
        self.apply_or_propose_file_change(&change, ide).await
    }

    pub(super) async fn exec_write_file(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: WriteFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path)?;
        let target = path.clone();
        let original = blocking(move || read_if_exists(&target)).await?;
        let hunks = vec![DiffHunk {
            file: args.path.clone(),
            start_line: 1,
            // Lossy, so that a file that is not UTF-8 does not look like a new one.
            old_lines: String::from_utf8_lossy(original.as_deref().unwrap_or_default())
                .lines()
                .map(ToString::to_string)
                .collect(),
            new_lines: args.content.lines().map(ToString::to_string).collect(),
            rationale: "write_file".to_string(),
        }];
        let change = FileChange {
            display_path: &args.path,
            abs_path: &path,
            original: original.as_deref(),
            updated: &args.content,
            hunks: &hunks,
            tool_name: "write_file",
        };
        self.apply_or_propose_file_change(&change, ide).await
    }

    /// Apply `hunks` to `file` with the checks of the edit tools: workspace path, plan mode,
    /// approval (in the editor when there is one) and the undo journal.
    ///
    /// Each hunk's `old_lines` must be what the file has at `start_line`. `auto_approve = false`
    /// asks even in a session that approves by itself; `true` never skips an approval that the
    /// session asks for. `edit_info` is `None` when the change could not be made at all.
    pub async fn propose_hunks(
        &self,
        file: &str,
        hunks: &[DiffHunk],
        auto_approve: bool,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> ToolExecutionOutcome {
        let mut asking = self.clone();
        asking.auto_approve &= auto_approve;
        asking
            .exec_hunks(file, hunks, ide)
            .await
            .unwrap_or_else(|err| ToolExecutionOutcome {
                output: format!("tool_error: {err}"),
                truncated: false,
                summary: format!("edit of {file} failed"),
                edit_info: None,
            })
    }

    async fn exec_hunks(
        &self,
        file: &str,
        hunks: &[DiffHunk],
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let path = self.resolve_workspace_path(file)?;
        let target = path.clone();
        let original = blocking(move || read_if_exists(&target)).await?;
        let text = std::str::from_utf8(original.as_deref().unwrap_or_default())
            .map_err(|_| ToolError::Failed(format!("{file} is not a UTF-8 text file")))?;
        let updated = apply_hunks(text, hunks, file)?;
        let change = FileChange {
            display_path: file,
            abs_path: &path,
            original: original.as_deref(),
            updated: &updated,
            hunks,
            tool_name: "propose_diff",
        };
        self.apply_or_propose_file_change(&change, ide).await
    }

    async fn apply_or_propose_file_change(
        &self,
        change: &FileChange<'_>,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let FileChange {
            display_path,
            abs_path,
            hunks,
            tool_name,
            ..
        } = *change;
        let hunk_count = hunks.len();
        if self.read_only {
            return Ok(change.outcome(
                format!(
                    "plan mode is read-only: {display_path} was not changed. Describe the edit instead."
                ),
                format!("plan mode: {tool_name} {display_path} refused"),
                false,
            ));
        }
        // Git runs what is in there (hooks, commands in its config) on the user's next git command,
        // outside the sandbox. So the user decides, whatever is approved by default.
        let (target, cwd) = (abs_path.to_path_buf(), self.cwd.clone());
        let in_git = blocking(move || Ok(super::inside_git_dir(&target, &cwd))).await?;
        let auto_approve = self.auto_approve && !in_git;
        let kind = if in_git {
            super::approval::APPROVAL_KIND_GIT
        } else {
            super::approval::APPROVAL_KIND_EDIT
        };
        // Asked even with auto-approve: a denial always counts.
        if self.approval_hook.is_some() {
            // The whole diff: a policy cannot judge what it is not shown.
            let diff = super::approval::render_full_diff(display_path, hunks);
            let summary = format!("{tool_name} {display_path} ({hunk_count} hunks)");
            match self
                .hook_decision(super::approval::APPROVAL_KIND_EDIT, &summary, &diff)
                .await
            {
                Some(super::approval::HookDecision::Deny(why)) => {
                    return Ok(change.outcome(
                        format!("{display_path} is unchanged: {why}"),
                        format!("denied by policy: {display_path}"),
                        false,
                    ));
                }
                Some(super::approval::HookDecision::Allow) if !auto_approve && !in_git => {
                    return self
                        .write_change(
                            change,
                            format!("wrote {hunk_count} hunk(s) to {display_path}"),
                            format!(
                                "updated {display_path} ({hunk_count} hunks, allowed by policy)"
                            ),
                        )
                        .await;
                }
                // Auto-approved changes still go through a connected editor below.
                Some(super::approval::HookDecision::Allow) | None => {}
            }
        }
        // Why a connected editor could not review the change, when that is the case.
        let mut ide_failure = None;
        if let Some(bridge) = ide
            && bridge.capabilities().diff_review
        {
            // The editor writes the file itself, so check it first.
            if change.on_disk().await? != OnDisk::Original {
                return Ok(change.stale());
            }
            let abs_str = abs_path.display().to_string();
            let ide_label = bridge.ide_name().to_string();
            match bridge.propose_diff(&abs_str, hunks, auto_approve).await {
                Ok(d) if d.applied => {
                    let target = abs_path.to_path_buf();
                    let after = blocking(move || read_if_exists(&target))
                        .await?
                        .unwrap_or_default();
                    self.journal_write(abs_path, display_path, change.original, &after);
                    let edited =
                        d.edited || !same_but_final_newline(&after, change.updated.as_bytes());
                    let output = if edited {
                        format!(
                            "applied in {ide_label} with the user's own changes: {display_path}. Re-read the file before editing it again."
                        )
                    } else {
                        format!("applied {hunk_count} hunk(s) in {ide_label}: {display_path}")
                    };
                    return Ok(change.outcome(
                        output,
                        format!("updated {display_path} via {ide_label} ({hunk_count} hunks)"),
                        true,
                    ));
                }
                // Final with auto-approve too: the editor applies those unless it has a reason.
                Ok(_) => {
                    return Ok(change.outcome(
                        format!(
                            "the user rejected this change in {ide_label}; {display_path} is unchanged"
                        ),
                        format!("rejected {display_path} ({hunk_count} hunks)"),
                        false,
                    ));
                }
                Err(e) => {
                    // The answer may have been lost after the editor wrote the file.
                    match change.on_disk().await? {
                        OnDisk::Original => {}
                        OnDisk::Updated => {
                            self.journal_write(
                                abs_path,
                                display_path,
                                change.original,
                                change.updated.as_bytes(),
                            );
                            return Ok(change.outcome(
                                format!(
                                    "applied {hunk_count} hunk(s) in {ide_label}: {display_path}"
                                ),
                                format!(
                                    "updated {display_path} via {ide_label} ({hunk_count} hunks)"
                                ),
                                true,
                            ));
                        }
                        OnDisk::Other => return Ok(change.stale()),
                    }
                    // A lost editor must not block every later edit: ask in the terminal. But a
                    // refusal is final, e.g. for a buffer with unsaved changes in these lines.
                    if matches!(e, IdeError::Refused(_))
                        || (!auto_approve && !matches!(e, IdeError::Connection(_)))
                    {
                        return Ok(change.outcome(
                            format!(
                                "could not review the change in {ide_label} ({e}); {display_path} is unchanged"
                            ),
                            format!("not applied: {display_path}"),
                            false,
                        ));
                    }
                    tracing::warn!(error = %e, ide = %ide_label, "the editor could not review an edit");
                    ide_failure = Some(format!("{ide_label} could not review it: {e}"));
                }
            }
        }

        if !auto_approve && let Some(approver) = &self.approver {
            let preview = super::approval::render_diff_preview(display_path, hunks);
            let summary = format!("{tool_name} {display_path} ({hunk_count} hunks)");
            if !approver.0.approve(kind, &summary, &preview).await {
                return Ok(change.outcome(
                    format!(
                        "the user rejected this change; {display_path} is unchanged. Ask or try a different approach."
                    ),
                    format!("rejected {display_path} ({hunk_count} hunks)"),
                    false,
                ));
            }
            return self
                .write_change(
                    change,
                    format!("wrote {hunk_count} hunk(s) to {display_path} (approved)"),
                    format!("updated {display_path} ({hunk_count} hunks)"),
                )
                .await;
        }

        if !auto_approve {
            let mut why = if in_git {
                "changes inside .git need the user's approval, and nobody is there to ask"
            } else {
                "auto_approve=false and no interactive confirmation"
            }
            .to_string();
            if let Some(failure) = ide_failure {
                why = format!("{why}; {failure}");
            }
            return Ok(change.outcome(
                format!("{tool_name} skipped ({why}): {display_path} ({hunk_count} hunks)"),
                format!("pending approval: {display_path}"),
                false,
            ));
        }

        self.write_change(
            change,
            format!("wrote {hunk_count} hunk(s) to {display_path}"),
            format!("wrote {display_path} ({hunk_count} hunks)"),
        )
        .await
    }

    /// Write and journal `change`, unless the file is no longer the one it was made for (saved
    /// by the user during the approval, for example).
    async fn write_change(
        &self,
        change: &FileChange<'_>,
        output: String,
        summary: String,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        match change.on_disk().await? {
            OnDisk::Original => {
                let (path, updated) = (change.abs_path.to_path_buf(), change.updated.to_string());
                blocking(move || write_file_atomic(&path, &updated)).await?;
            }
            // Already there, e.g. applied by an editor whose connection was lost.
            OnDisk::Updated => {}
            OnDisk::Other => return Ok(change.stale()),
        }
        self.journal_write(
            change.abs_path,
            change.display_path,
            change.original,
            change.updated.as_bytes(),
        );
        Ok(change.outcome(output, summary, true))
    }

    pub(super) async fn exec_find_files(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, ToolError> {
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
            .transpose()?
            .unwrap_or_else(|| self.cwd.clone());
        let max_results = args.max_results.unwrap_or(60).clamp(1, 200);
        let needle = args
            .pattern
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let (cwd, ignore) = (self.cwd.clone(), self.find_ignore.clone());
        let mut files =
            blocking(move || Ok(walk_files(target, &cwd, &ignore, needle.as_deref()))).await?;
        files.sort();
        let total = files.len();
        files.truncate(max_results);
        files.truncate(lines_that_fit(&files, self.max_output_bytes));
        let count = files.len();
        let output = if files.is_empty() {
            "[no files]".to_string()
        } else if count < total {
            format!(
                "{}\n[showing {count} of {total} files; narrow with path or pattern]",
                files.join("\n")
            )
        } else {
            files.join("\n")
        };
        Ok(ToolExecutionOutcome {
            output,
            truncated: count < total,
            summary: format!("find_files ({count} files)"),
            edit_info: None,
        })
    }
}

/// A new version of one file, and what the file held when it was made.
struct FileChange<'a> {
    display_path: &'a str,
    abs_path: &'a Path,
    /// Content the change is based on; `None` for a new file.
    original: Option<&'a [u8]>,
    updated: &'a str,
    hunks: &'a [DiffHunk],
    tool_name: &'a str,
}

/// What a file holds now, compared with a [`FileChange`].
#[derive(Debug, PartialEq, Eq)]
enum OnDisk {
    Original,
    Updated,
    Other,
}

impl FileChange<'_> {
    fn outcome(&self, output: String, summary: String, applied: bool) -> ToolExecutionOutcome {
        ToolExecutionOutcome {
            output,
            truncated: false,
            summary,
            edit_info: Some((self.display_path.to_string(), self.hunks.len(), applied)),
        }
    }

    /// Refusal for a file that somebody else changed in the meantime.
    fn stale(&self) -> ToolExecutionOutcome {
        let path = self.display_path;
        self.outcome(
            format!(
                "{path} was changed by someone else in the meantime, so this change was not written. Re-read the file, then make the change again."
            ),
            format!("not applied: {path} changed on disk"),
            false,
        )
    }

    async fn on_disk(&self) -> Result<OnDisk, ToolError> {
        let path = self.abs_path.to_path_buf();
        // Something unreadable or huge there now is not what the change was made for either.
        let Ok(now) = blocking(move || read_if_exists(&path)).await else {
            return Ok(OnDisk::Other);
        };
        Ok(if now.as_deref() == self.original {
            OnDisk::Original
        } else if now.as_deref() == Some(self.updated.as_bytes()) {
            OnDisk::Updated
        } else {
            OnDisk::Other
        })
    }
}

/// Editors may add or drop the last line end when they save; that is not a user's change.
fn same_but_final_newline(a: &[u8], b: &[u8]) -> bool {
    fn trim(s: &[u8]) -> &[u8] {
        let s = s.strip_suffix(b"\n").unwrap_or(s);
        s.strip_suffix(b"\r").unwrap_or(s)
    }
    trim(a) == trim(b)
}

/// Run file work on a blocking thread: the daemon has one async thread, and a slow disk or a
/// big tree must not stop it.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ToolError> + Send + 'static,
) -> Result<T, ToolError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| ToolError::Failed(format!("file task failed: {e}")))?
}

/// Open `path` for reading if it is a regular file. The kind is checked before, since opening a
/// device can have effects, and again on the open file, in case it was swapped in between: then
/// `O_NONBLOCK` keeps a FIFO from waiting for a writer. It changes nothing for regular files.
pub(crate) fn open_regular(path: &Path) -> io::Result<fs::File> {
    let check = |meta: fs::Metadata| {
        if meta.is_file() {
            return Ok(());
        }
        let what = if meta.is_dir() {
            "a directory, not a file"
        } else {
            "not a regular file"
        };
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is {what}", path.display()),
        ))
    };
    check(fs::metadata(path)?)?;
    let file = open_nonblocking(path)?;
    check(file.metadata()?)?;
    Ok(file)
}

fn open_nonblocking(path: &Path) -> io::Result<fs::File> {
    use rustix::fs::OFlags;
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NONBLOCK | OFlags::NOCTTY).bits().cast_signed())
        .open(path)
}

/// Read a regular file of at most [`MAX_WHOLE_FILE_BYTES`].
pub(crate) fn read_whole(path: &Path) -> Result<Vec<u8>, ToolError> {
    let mut bytes = Vec::new();
    // Limits what is read, not the reported size: that is 0 in /proc, and files can grow.
    open_regular(path)?
        .take(MAX_WHOLE_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_WHOLE_FILE_BYTES {
        return Err(ToolError::Failed(format!(
            "{} is over {} MiB, too big to load whole; read a range with read_file, or change it with run_command",
            path.display(),
            MAX_WHOLE_FILE_BYTES / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

/// [`read_whole`], with `None` for a file that does not exist.
fn read_if_exists(path: &Path) -> Result<Option<Vec<u8>>, ToolError> {
    match read_whole(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(ToolError::Io(e)) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Numbered lines of a file, as many as fit.
struct LineRange {
    /// `N|text` lines.
    text: String,
    /// Last line in `text`.
    end: usize,
    /// Lines in the file, or up to where the scan stopped.
    total: usize,
    /// The scan stopped before the end of the file.
    partial: bool,
}

/// Read lines `start..=last` (1-based), at most `cap` bytes of them, holding no more than that in
/// memory. Looks at no more than `max_scan` bytes of the file.
fn read_line_range(
    file: impl Read,
    start: usize,
    last: usize,
    cap: usize,
    max_scan: u64,
) -> Result<LineRange, ToolError> {
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut out = LineRange {
        text: String::new(),
        end: start,
        total: 0,
        partial: false,
    };
    // Enough of a line to see that it does not fit.
    let keep = cap.saturating_add(8);
    let (mut line, mut in_line, mut full, mut scanned) = (Vec::new(), false, false, 0u64);
    loop {
        let buf = reader.fill_buf()?;
        let at_eof = buf.is_empty();
        if at_eof && !in_line {
            break;
        }
        let newline = buf.iter().position(|&b| b == b'\n');
        let part = &buf[..newline.unwrap_or(buf.len())];
        let number = out.total + 1;
        let wanted = !full && (start..=last).contains(&number);
        if wanted {
            line.extend_from_slice(&part[..part.len().min(keep - line.len())]);
        }
        let used = part.len() + usize::from(newline.is_some());
        reader.consume(used);
        scanned += used as u64;
        in_line = true;
        if newline.is_some() || at_eof {
            if wanted {
                let text = format!("{number}|{}", line_text(&line, line.len() == keep)?);
                if out.text.len() + text.len() < cap {
                    out.text.push_str(&text);
                    out.text.push('\n');
                    out.end = number;
                } else {
                    full = true;
                    if number == start {
                        // One line longer than the whole cap (minified code, data): its start is
                        // all there is.
                        let mut cut = cap.min(text.len());
                        while !text.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        out.text = format!("{}\n[line {start} is cut: too long]\n", &text[..cut]);
                    }
                }
                line.clear();
            }
            out.total = number;
            in_line = false;
        }
        if scanned >= max_scan {
            out.partial = !reader.fill_buf()?.is_empty();
            if in_line && !out.partial {
                continue;
            }
            break;
        }
    }
    Ok(out)
}

/// A line without its `\r`. When it was `cut`, a character may be missing its end.
fn line_text(line: &[u8], cut: bool) -> io::Result<&str> {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    match std::str::from_utf8(line) {
        Ok(text) => Ok(text),
        Err(e) if cut && e.error_len().is_none() => {
            std::str::from_utf8(&line[..e.valid_up_to()]).map_err(io::Error::other)
        }
        Err(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "this part of the file is not UTF-8 text",
        )),
    }
}

/// Files under `target` whose path relative to `cwd` matches `needle`, in no particular order.
fn walk_files(target: PathBuf, cwd: &Path, ignore: &[String], needle: Option<&str>) -> Vec<String> {
    // Every match is collected (bounded scan) for the caller to sort and cut, so results are
    // the first N in path order rather than whatever the directory walk hit first.
    const MAX_SCANNED_MATCHES: usize = 20_000;
    let mut files = Vec::new();
    let mut stack = vec![target];
    while let Some(dir) = stack.pop() {
        if files.len() >= MAX_SCANNED_MATCHES {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str())
                && ignore.iter().any(|ig| ig == name)
            {
                continue;
            }
            // Directory symlinks are not followed: they can loop or lead out of the workspace.
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                stack.push(p);
            } else if p.is_file() {
                let rel = p
                    .strip_prefix(cwd)
                    .map(|r| r.display().to_string())
                    .unwrap_or_else(|_| p.display().to_string());
                if needle.is_some_and(|pat| !path_matches(pat, &rel.to_ascii_lowercase())) {
                    continue;
                }
                files.push(rel);
            }
        }
    }
    files
}

/// Cut a grep hit to `MAX_GREP_LINE_CHARS` characters, marking the cut.
fn shorten_grep_line(line: &str) -> String {
    match line.char_indices().nth(MAX_GREP_LINE_CHARS) {
        Some((cut, _)) => format!("{}…", &line[..cut]),
        None => line.to_string(),
    }
}

/// Say how many matches are not shown and in which files, so none is missed unnoticed.
fn left_out_note(hits: &[(&str, u64, &str)], shown: usize, capped: bool) -> String {
    let mut files: Vec<(&str, usize)> = Vec::new();
    for (path, ..) in &hits[shown..] {
        match files.last_mut() {
            Some((last, n)) if last == path => *n += 1,
            _ => files.push((path, 1)),
        }
    }
    let mut named: Vec<String> = files
        .iter()
        .take(MAX_FILES_NAMED)
        .map(|(path, n)| format!("{path} ({n})"))
        .collect();
    if files.len() > named.len() {
        named.push(format!("{} more files", files.len() - named.len()));
    }
    format!(
        "[showing {shown} of {}{} matches; not shown: {}. Narrow path or pattern, or raise max_matches (up to {MAX_GREP_MATCHES})]",
        if capped { "more than " } else { "" },
        hits.len(),
        named.join(", ")
    )
}

/// Literal search without external tools: hits in the format of `run_search`, and how many files
/// were too big to search.
fn simple_walk_grep(root: &Path, pattern: &str, ignore: &[String]) -> (String, usize) {
    let mut out = String::new();
    let mut too_big = 0;
    let mut search = |path: &Path, out: &mut String| {
        if fs::metadata(path).is_ok_and(|m| m.len() > MAX_WHOLE_FILE_BYTES) {
            too_big += 1;
            return;
        }
        // Unreadable and binary files are skipped, as `rg` and `grep -I` do.
        let Some(text) = read_whole(path)
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
        else {
            return;
        };
        for (idx, line) in text.lines().enumerate() {
            if line.contains(pattern) {
                out.push_str(&format!("{}\0{}:{line}\n", path.display(), idx + 1));
            }
        }
    };
    if root.is_file() {
        search(root, &mut out);
        return (out, too_big);
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if out.len() as u64 >= MAX_SEARCH_BYTES {
                return (out, too_big);
            }
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str())
                && (name == ".git" || ignore.iter().any(|ig| ig == name))
            {
                continue;
            }
            // Symlinks are skipped, as `rg` and `grep -r` do: they can loop or leave the workspace.
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                stack.push(p);
            } else if kind.is_file() {
                search(&p, &mut out);
            }
        }
    }
    (out, too_big)
}

/// Match a lowercased relative path against a `find_files` pattern.
///
/// Patterns with `*`, `?` are globs: `*` stays within one path segment, `**` crosses
/// directories, `?` is one character. A glob without `/` matches the file name at any depth
/// (`*.rs`); with `/` it matches the whole relative path (`src/**/mod.rs`). Anything else is a
/// plain substring filter, as before.
fn path_matches(pattern: &str, rel: &str) -> bool {
    if !pattern.contains(['*', '?']) {
        return rel.contains(pattern);
    }
    let rel = rel.replace('\\', "/");
    if pattern.contains('/') {
        glob_match(pattern.as_bytes(), rel.as_bytes())
    } else {
        let name = rel.rsplit('/').next().unwrap_or(&rel);
        glob_match(pattern.as_bytes(), name.as_bytes())
    }
}

/// Iterative glob matcher with backtracking for `*` and `**` (no recursion, no allocation).
fn glob_match(pat: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    // Resume point for the last `*` (single segment) and `**` (any depth).
    let mut star: Option<(usize, usize)> = None;
    let mut dstar: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pat.len() && pat[p] == b'*' {
            if pat.get(p + 1) == Some(&b'*') {
                // `**/` may also match zero directories.
                let mut np = p + 2;
                if pat.get(np) == Some(&b'/') {
                    np += 1;
                }
                dstar = Some((np, t));
                star = None;
                p = np;
            } else {
                star = Some((p + 1, t));
                p += 1;
            }
            continue;
        }
        if p < pat.len() && (pat[p] == text[t] || (pat[p] == b'?' && text[t] != b'/')) {
            p += 1;
            t += 1;
            continue;
        }
        if let Some((sp, st)) = star
            && text[st] != b'/'
        {
            star = Some((sp, st + 1));
            p = sp;
            t = st + 1;
            continue;
        }
        if let Some((dp, dt)) = dstar {
            dstar = Some((dp, dt + 1));
            star = None;
            p = dp;
            t = dt + 1;
            continue;
        }
        return false;
    }
    while p < pat.len() && pat[p] == b'*' {
        p += 1;
    }
    p == pat.len()
}

#[cfg(test)]
mod glob_tests {
    use super::path_matches;

    #[test]
    fn globs_and_substrings() {
        assert!(path_matches("*.rs", "src/tools/fs.rs"));
        assert!(!path_matches("*.rs", "src/tools/fs.rsx"));
        assert!(path_matches("src/*.rs", "src/lib.rs"));
        assert!(
            !path_matches("src/*.rs", "src/tools/fs.rs"),
            "* must not cross /"
        );
        assert!(path_matches("src/**/*.rs", "src/tools/fs.rs"));
        assert!(
            path_matches("src/**/*.rs", "src/lib.rs"),
            "** matches zero dirs"
        );
        assert!(path_matches("**/mod.rs", "a/b/c/mod.rs"));
        assert!(path_matches("fs.r?", "src/fs.rs"));
        assert!(path_matches("*test*", "tests/agent_test.rs"));
        assert!(
            path_matches("tools", "src/tools/fs.rs"),
            "plain text stays a substring"
        );
        assert!(!path_matches("**/*.md", "src/lib.rs"));
    }
}

#[cfg(test)]
mod grep_tests {
    use super::*;

    #[tokio::test]
    async fn grep_fallback_uses_regex_and_skips_ignored_dirs()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        fs::write(dir.path().join("a.rs"), "fn fooobar() {}\nfn other() {}\n")?;
        fs::create_dir_all(dir.path().join("target"))?;
        fs::write(
            dir.path().join("target").join("gen.rs"),
            "fn fooobar() {}\n",
        )?;
        let exec = ToolExecutor::with_policy(
            dir.path(),
            Vec::new(),
            1,
            false,
            None,
            crate::ToolPolicy {
                find_ignore: vec!["target".to_string()],
                ..crate::ToolPolicy::default()
            },
        );
        let Some(out) = exec.run_search("grep", "fo+bar", dir.path()).await else {
            return Ok(()); // no grep on this machine
        };
        assert!(out.contains("a.rs\x001:"), "{out}");
        assert!(!out.contains("target"), "ignored dir searched: {out}");
        assert!(!out.contains("other"));
        // A match says so when only the exact text was searched, also for a single file.
        let (walked, _) = simple_walk_grep(&dir.path().join("a.rs"), "other(", &[]);
        assert!(walked.ends_with("a.rs\x002:fn other() {}\n"), "{walked}");
        // An invalid regex is reported as "fall back", not as zero matches.
        assert!(exec.run_search("grep", "(", dir.path()).await.is_none());
        Ok(())
    }
}

#[cfg(test)]
mod change_tests {
    use std::sync::{Arc, Mutex};

    use wisp_ide::DiffDecision;
    use wisp_inference::ToolCall;
    use wisp_proto::{EditorSnapshot, IdeCapabilities};

    use super::*;
    use crate::approval::{Approver, SharedApprover};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Allows everything, after writing `save` to `path` as a user would in between; remembers
    /// the diffs it was shown.
    struct User {
        path: PathBuf,
        save: Option<&'static str>,
        seen: Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl Approver for User {
        async fn approve(&self, _kind: &str, _summary: &str, detail: &str) -> bool {
            if let Ok(mut seen) = self.seen.lock() {
                seen.push(detail.to_string());
            }
            self.save
                .is_none_or(|text| fs::write(&self.path, text).is_ok())
        }
    }

    /// An editor that writes `save` (if any), then gives `answer`; without one it disconnects.
    struct Editor {
        diff_review: bool,
        save: Option<&'static str>,
        answer: Option<bool>,
    }

    #[async_trait::async_trait]
    impl IdeBridge for Editor {
        fn ide_name(&self) -> &str {
            "ed"
        }
        fn capabilities(&self) -> IdeCapabilities {
            IdeCapabilities {
                diff_review: self.diff_review,
                ..IdeCapabilities::default()
            }
        }
        async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
            Err(IdeError::Unsupported("test".to_string()))
        }
        async fn propose_diff(
            &mut self,
            file: &str,
            _hunks: &[DiffHunk],
            _auto_approve: bool,
        ) -> Result<DiffDecision, IdeError> {
            if let Some(text) = self.save {
                fs::write(file, text).map_err(|e| IdeError::Protocol(e.to_string()))?;
            }
            let applied = self
                .answer
                .ok_or_else(|| IdeError::Connection("gone".to_string()))?;
            Ok(DiffDecision {
                applied,
                edited: false,
            })
        }
    }

    fn call(name: &str, args: &serde_json::Value) -> ToolCall {
        ToolCall {
            id: "t".to_string(),
            name: name.to_string(),
            arguments: args.to_string(),
        }
    }

    fn edit_call() -> ToolCall {
        call(
            "edit_file",
            &serde_json::json!({"path": "a.txt", "blocks": [{"search": "old", "replace": "new"}]}),
        )
    }

    #[tokio::test]
    async fn a_save_during_the_approval_is_not_overwritten() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("a.txt");
        let write = call(
            "write_file",
            &serde_json::json!({"path": "a.txt", "content": "new\n"}),
        );
        for (before, tool) in [
            (Some("old\n"), edit_call()),
            (Some("old\n"), write.clone()),
            (None, write),
        ] {
            match before {
                Some(text) => fs::write(&path, text)?,
                None => fs::remove_file(&path)?,
            }
            let user = Arc::new(User {
                path: path.clone(),
                save: Some("the user's work\n"),
                seen: Mutex::default(),
            });
            let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, false)
                .with_approver(Some(SharedApprover(user)));
            let out = exec.execute(&tool, None).await;
            assert!(out.output.contains("Re-read the file"), "{}", out.output);
            assert_eq!(out.edit_info.map(|e| e.2), Some(false));
            assert_eq!(fs::read_to_string(&path)?, "the user's work\n");
        }
        Ok(())
    }

    #[tokio::test]
    async fn editors_that_cannot_review_fall_back_to_the_terminal() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("a.txt");
        // (can review, what it saves, answer) -> (terminal asked, file after, message)
        let cases = [
            (false, None, Some(false), 1, "new\n", "(approved)"),
            (true, None, None, 1, "new\n", "(approved)"),
            (true, None, Some(false), 0, "old\n", "user rejected"),
            (
                true,
                Some("new\n"),
                None,
                0,
                "new\n",
                "applied 1 hunk(s) in ed",
            ),
            (
                true,
                Some("other\n"),
                None,
                0,
                "other\n",
                "Re-read the file",
            ),
            (
                true,
                Some("new\n"),
                Some(true),
                0,
                "new\n",
                "applied 1 hunk(s)",
            ),
            (true, Some("new"), Some(true), 0, "new", "applied 1 hunk(s)"),
            (
                true,
                Some("mine\n"),
                Some(true),
                0,
                "mine\n",
                "user's own changes",
            ),
        ];
        for (diff_review, save, answer, asked, after, message) in cases {
            fs::write(&path, "old\n")?;
            let user = Arc::new(User {
                path: path.clone(),
                save: None,
                seen: Mutex::default(),
            });
            let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, false)
                .with_approver(Some(SharedApprover(user.clone())));
            let mut editor = Editor {
                diff_review,
                save,
                answer,
            };
            let out = exec.execute(&edit_call(), Some(&mut editor)).await;
            assert!(out.output.contains(message), "{message}: {}", out.output);
            assert_eq!(fs::read_to_string(&path)?, after, "{message}");
            let seen = user.seen.lock().map_err(|e| e.to_string())?.len();
            assert_eq!(seen, asked, "{message}: {}", out.output);
        }
        Ok(())
    }

    /// An editor that answers every edit with an error.
    struct Failing(fn(String) -> IdeError);

    #[async_trait::async_trait]
    impl IdeBridge for Failing {
        fn ide_name(&self) -> &str {
            "ed"
        }
        fn capabilities(&self) -> IdeCapabilities {
            IdeCapabilities {
                diff_review: true,
                ..IdeCapabilities::default()
            }
        }
        async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
            Err(IdeError::Unsupported("test".to_string()))
        }
        async fn propose_diff(
            &mut self,
            _: &str,
            _: &[DiffHunk],
            _: bool,
        ) -> Result<DiffDecision, IdeError> {
            Err(self.0("unsaved changes".to_string()))
        }
    }

    #[tokio::test]
    async fn a_refusal_by_the_editor_is_final_with_auto_approve() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("a.txt");
        let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, true);
        let mut says_no = Editor {
            diff_review: true,
            save: None,
            answer: Some(false),
        };
        let editors: [(&mut (dyn IdeBridge + 'static), &str, &str); 4] = [
            (&mut Failing(IdeError::Refused), "old\n", "unsaved changes"),
            (&mut says_no, "old\n", "rejected"),
            // Nobody refused here, so the edit goes on without the editor.
            (&mut Failing(IdeError::Connection), "new\n", "wrote"),
            (&mut Failing(IdeError::Protocol), "new\n", "wrote"),
        ];
        for (editor, after, message) in editors {
            fs::write(&path, "old\n")?;
            let out = exec.execute(&edit_call(), Some(editor)).await;
            assert!(out.output.contains(message), "{message}: {}", out.output);
            assert_eq!(fs::read_to_string(&path)?, after, "{message}");
            assert_eq!(out.edit_info.map(|e| e.2), Some(after == "new\n"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn overwriting_a_file_that_is_not_utf8_is_shown_as_such() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("a.txt");
        fs::write(&path, b"caf\xe9\n")?;
        let user = Arc::new(User {
            path,
            save: None,
            seen: Mutex::default(),
        });
        let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, false)
            .with_approver(Some(SharedApprover(user.clone())));
        let args = serde_json::json!({"path": "a.txt", "content": "new\n"});
        exec.execute(&call("write_file", &args), None).await;
        let seen = user.seen.lock().map_err(|e| e.to_string())?.concat();
        assert!(seen.contains("-caf\u{fffd}\n+new\n"), "{seen}");
        Ok(())
    }

    #[tokio::test]
    async fn only_regular_files_of_a_sane_size_are_loaded() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let made = std::process::Command::new("mkfifo")
            .arg(dir.path().join("a.txt"))
            .status();
        if !made.is_ok_and(|s| s.success()) {
            return Ok(()); // no mkfifo on this machine
        }
        let exec = ToolExecutor::new(dir.path(), Vec::new(), 1, true);
        let path = serde_json::json!({"path": "a.txt", "content": "x"});
        for tool in [
            call("read_file", &path),
            call("write_file", &path),
            edit_call(),
        ] {
            let out = exec.execute(&tool, None).await;
            assert!(out.output.contains("not a regular file"), "{}", out.output);
        }
        // Swapped in after the first check: opening it must not wait for a writer.
        assert!(
            !open_nonblocking(&dir.path().join("a.txt"))?
                .metadata()?
                .is_file()
        );

        // Sparse, so this takes no disk space.
        fs::remove_file(dir.path().join("a.txt"))?;
        let big = fs::File::create(dir.path().join("a.txt"))?;
        big.set_len(MAX_WHOLE_FILE_BYTES + 1)?;
        let out = exec.execute(&edit_call(), None).await;
        assert!(out.output.contains("over 8 MiB"), "{}", out.output);
        Ok(())
    }

    #[test]
    fn a_range_of_a_big_file_is_read_without_loading_it() -> TestResult {
        // 40 MiB, produced on the fly.
        let line = b"0123456789abcde\n";
        let chunk = line.repeat(64 * 1024);
        let log = || {
            (0..40).fold(Box::new(io::empty()) as Box<dyn Read>, |r, _| {
                Box::new(r.chain(chunk.as_slice()))
            })
        };
        let total = 40 * 64 * 1024;
        let got = read_line_range(log(), total - 1, usize::MAX, 4096, u64::MAX)?;
        assert_eq!(
            got.text,
            format!("{}|0123456789abcde\n{total}|0123456789abcde\n", total - 1)
        );
        assert_eq!((got.end, got.total, got.partial), (total, total, false));

        // Stops at the scan limit, and says that there is more.
        let got = read_line_range(log(), 2, 3, 4096, 1024 * 1024)?;
        assert!(got.partial && got.total < total && got.end == 3);

        // No line end, `\r\n`, and a limit right at the end.
        let got = read_line_range(&b"a\r\nb"[..], 1, usize::MAX, 4096, 4)?;
        assert_eq!((got.text.as_str(), got.partial), ("1|a\n2|b\n", false));
        Ok(())
    }
}
