//! Filesystem read, search, find, edit, and atomic write tool implementations.

use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::io::AsyncReadExt;
use tokio::time::timeout;
use wisp_ide::IdeBridge;
use wisp_proto::DiffHunk;

use super::edit::{SearchReplaceBlock, apply_search_replace_text, write_file_atomic};
use super::{ToolExecutionOutcome, ToolExecutor, lines_that_fit};
use crate::ToolError;
use wisp_sysprobe::build_pinned_command_with_nice;

/// Widest line kept in `grep_search` output; longer (minified/generated) lines are cut.
const MAX_GREP_LINE_CHARS: usize = 200;

/// Search output read at most; a pattern that matches everything is stopped there.
const MAX_SEARCH_BYTES: u64 = 8 * 1024 * 1024;
/// Files named in the note about matches that were left out.
const MAX_FILES_NAMED: usize = 15;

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
    pub(super) fn exec_read_file(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: ReadFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path)?;
        let raw = fs::read_to_string(&path)?;
        let lines: Vec<&str> = raw.lines().collect();
        let start = args.start_line.unwrap_or(1).max(1);
        if start > lines.len() {
            return Ok(ToolExecutionOutcome {
                output: format!("[empty or EOF after line {}]", lines.len()),
                truncated: false,
                summary: format!("read {} (0 lines)", args.path),
                edit_info: None,
            });
        }
        let wanted_end = args.end_line.unwrap_or(lines.len()).min(lines.len());
        let numbered: Vec<String> = (start..=wanted_end.max(start))
            .map(|n| format!("{n}|{}", lines[n - 1]))
            .collect();
        let fit = lines_that_fit(&numbered, self.max_read_bytes);
        let mut out = String::new();
        for line in &numbered[..fit] {
            out.push_str(line);
            out.push('\n');
        }
        if fit == 0 {
            // One line longer than the whole cap (minified code, data): its start is all there is.
            let mut cut = self.max_read_bytes.min(numbered[0].len());
            while !numbered[0].is_char_boundary(cut) {
                cut -= 1;
            }
            out = format!("{}\n[line {start} is cut: too long]\n", &numbered[0][..cut]);
        }
        let end = start + fit.max(1) - 1;
        let more = end < lines.len();
        if end < wanted_end {
            out.push_str(&format!(
                "[lines {start}-{end} of {}; continue with start_line={}, or grep_search for what you need]\n",
                lines.len(),
                end + 1
            ));
        } else if more {
            out.push_str(&format!("[lines {start}-{end} of {}]\n", lines.len()));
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
        let output = match self.run_search("rg", &args.pattern, &target).await {
            Some(out) => out,
            // No ripgrep (or it rejected the pattern): POSIX extended regex via grep, and only
            // then a literal substring walk.
            None => match self.run_search("grep", &args.pattern, &target).await {
                Some(out) => out,
                None => {
                    literal = true;
                    simple_walk_grep(&target, &args.pattern, &self.find_ignore)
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
        let original = fs::read_to_string(&path)?;
        let (updated, hunks): (String, Vec<DiffHunk>) =
            apply_search_replace_text(&original, &args.blocks, &args.path)?;
        self.apply_or_propose_file_change(&args.path, &path, &updated, &hunks, "edit_file", ide)
            .await
    }

    pub(super) async fn exec_write_file(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: WriteFileArgs = serde_json::from_str(args_json)?;
        let path = self.resolve_workspace_path(&args.path)?;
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
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let hunk_count = hunks.len();
        if self.read_only {
            return Ok(ToolExecutionOutcome {
                output: format!(
                    "plan mode is read-only: {display_path} was not changed. Describe the edit instead."
                ),
                truncated: false,
                summary: format!("plan mode: {tool_name} {display_path} refused"),
                edit_info: Some((display_path.to_string(), hunk_count, false)),
            });
        }
        // Git runs what is in there (hooks, commands in its config) on the user's next git command,
        // outside the sandbox. So the user decides, whatever is approved by default.
        let in_git = super::inside_git_dir(abs_path);
        let auto_approve = self.auto_approve && !in_git;
        let kind = if in_git {
            super::approval::APPROVAL_KIND_GIT
        } else {
            super::approval::APPROVAL_KIND_EDIT
        };
        // Asked even with auto-approve: a denial always counts.
        if self.approval_hook.is_some() {
            let preview = super::approval::render_diff_preview(display_path, hunks);
            let summary = format!("{tool_name} {display_path} ({hunk_count} hunks)");
            match self
                .hook_decision(super::approval::APPROVAL_KIND_EDIT, &summary, &preview)
                .await
            {
                Some(super::approval::HookDecision::Deny(why)) => {
                    return Ok(ToolExecutionOutcome {
                        output: format!("{display_path} is unchanged: {why}"),
                        truncated: false,
                        summary: format!("denied by policy: {display_path}"),
                        edit_info: Some((display_path.to_string(), hunk_count, false)),
                    });
                }
                Some(super::approval::HookDecision::Allow) if !auto_approve && !in_git => {
                    let before = write_file_atomic(abs_path, updated)?;
                    self.journal_write(
                        abs_path,
                        display_path,
                        before.as_deref(),
                        updated.as_bytes(),
                    );
                    return Ok(ToolExecutionOutcome {
                        output: format!("wrote {hunk_count} hunk(s) to {display_path}"),
                        truncated: false,
                        summary: format!(
                            "updated {display_path} ({hunk_count} hunks, allowed by policy)"
                        ),
                        edit_info: Some((display_path.to_string(), hunk_count, true)),
                    });
                }
                // Auto-approved changes still go through a connected editor below.
                Some(super::approval::HookDecision::Allow) | None => {}
            }
        }
        if let Some(bridge) = ide {
            let abs_str = abs_path.display().to_string();
            let ide_label = bridge.ide_name().to_string();
            // The editor writes the file itself; snapshot it first so undo can restore it.
            let before_ide = fs::read(abs_path).ok();
            match bridge.propose_diff(&abs_str, hunks, auto_approve).await {
                Ok(d) if d.applied => {
                    let after = fs::read(abs_path).unwrap_or_default();
                    self.journal_write(abs_path, display_path, before_ide.as_deref(), &after);
                    let output = if d.edited {
                        format!(
                            "applied in {ide_label} with the user's own changes: {display_path}. Re-read the file before editing it again."
                        )
                    } else {
                        format!("applied {hunk_count} hunk(s) in {ide_label}: {display_path}")
                    };
                    return Ok(ToolExecutionOutcome {
                        output,
                        truncated: false,
                        summary: format!(
                            "updated {display_path} via {ide_label} ({hunk_count} hunks)"
                        ),
                        edit_info: Some((display_path.to_string(), hunk_count, true)),
                    });
                }
                Ok(_) if !auto_approve => {
                    return Ok(ToolExecutionOutcome {
                        output: format!(
                            "the user rejected this change in {ide_label}; {display_path} is unchanged"
                        ),
                        truncated: false,
                        summary: format!("rejected {display_path} ({hunk_count} hunks)"),
                        edit_info: Some((display_path.to_string(), hunk_count, false)),
                    });
                }
                Err(e) if !auto_approve => {
                    return Ok(ToolExecutionOutcome {
                        output: format!(
                            "could not review the change in {ide_label} ({e}); {display_path} is unchanged"
                        ),
                        truncated: false,
                        summary: format!("not applied: {display_path}"),
                        edit_info: Some((display_path.to_string(), hunk_count, false)),
                    });
                }
                _ => {}
            }
        }

        if !auto_approve && let Some(approver) = &self.approver {
            let preview = super::approval::render_diff_preview(display_path, hunks);
            let summary = format!("{tool_name} {display_path} ({hunk_count} hunks)");
            if !approver.0.approve(kind, &summary, &preview).await {
                return Ok(ToolExecutionOutcome {
                    output: format!(
                        "the user rejected this change; {display_path} is unchanged. Ask or try a different approach."
                    ),
                    truncated: false,
                    summary: format!("rejected {display_path} ({hunk_count} hunks)"),
                    edit_info: Some((display_path.to_string(), hunk_count, false)),
                });
            }
            let before = write_file_atomic(abs_path, updated)?;
            self.journal_write(
                abs_path,
                display_path,
                before.as_deref(),
                updated.as_bytes(),
            );
            return Ok(ToolExecutionOutcome {
                output: format!("wrote {hunk_count} hunk(s) to {display_path} (approved)"),
                truncated: false,
                summary: format!("updated {display_path} ({hunk_count} hunks)"),
                edit_info: Some((display_path.to_string(), hunk_count, true)),
            });
        }

        if !auto_approve {
            let why = if in_git {
                "changes inside .git need the user's approval, and nobody is there to ask"
            } else {
                "auto_approve=false and no interactive confirmation"
            };
            return Ok(ToolExecutionOutcome {
                output: format!("{tool_name} skipped ({why}): {display_path} ({hunk_count} hunks)"),
                truncated: false,
                summary: format!("pending approval: {display_path}"),
                edit_info: Some((display_path.to_string(), hunk_count, false)),
            });
        }

        let before = write_file_atomic(abs_path, updated)?;
        self.journal_write(
            abs_path,
            display_path,
            before.as_deref(),
            updated.as_bytes(),
        );
        Ok(ToolExecutionOutcome {
            output: format!("wrote {hunk_count} hunk(s) to {display_path}"),
            truncated: false,
            summary: format!("wrote {display_path} ({hunk_count} hunks)"),
            edit_info: Some((display_path.to_string(), hunk_count, true)),
        })
    }

    pub(super) fn exec_find_files(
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

        // Collect every match (bounded scan), then sort and cut, so results are the
        // first N in path order rather than whatever the directory walk hit first.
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
                    && self.find_ignore.iter().any(|ig| ig == name)
                {
                    continue;
                }
                // Directory symlinks are not followed: they can loop or lead out of the workspace.
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    stack.push(p);
                } else if p.is_file() {
                    let rel = p
                        .strip_prefix(&self.cwd)
                        .map(|r| r.display().to_string())
                        .unwrap_or_else(|_| p.display().to_string());
                    if let Some(ref pat) = needle
                        && !path_matches(pat, &rel.to_ascii_lowercase())
                    {
                        continue;
                    }
                    files.push(rel);
                }
            }
        }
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

/// Literal search without external tools; hits in the format of `run_search`.
fn simple_walk_grep(root: &Path, pattern: &str, ignore: &[String]) -> String {
    let mut out = String::new();
    let search = |path: &Path, out: &mut String| {
        // Unreadable and binary files are skipped, as `rg` and `grep -I` do.
        let Ok(text) = fs::read_to_string(path) else {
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
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if out.len() as u64 >= MAX_SEARCH_BYTES {
                return out;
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
    out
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
    use wisp_proto::ConcurrencyGate;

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
            ConcurrencyGate::MutualExclusion,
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
        let walked = simple_walk_grep(&dir.path().join("a.rs"), "other(", &[]);
        assert!(walked.ends_with("a.rs\x002:fn other() {}\n"), "{walked}");
        // An invalid regex is reported as "fall back", not as zero matches.
        assert!(exec.run_search("grep", "(", dir.path()).await.is_none());
        Ok(())
    }
}
