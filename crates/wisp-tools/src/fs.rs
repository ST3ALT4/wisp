//! Filesystem read, search, find, edit, and atomic write tool implementations.

use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::time::timeout;
use wisp_ide::IdeBridge;
use wisp_proto::DiffHunk;

use super::edit::{SearchReplaceBlock, apply_search_replace_text, write_file_atomic};
use super::{ToolExecutionOutcome, ToolExecutor};
use crate::ToolError;
use wisp_sysprobe::build_pinned_command_with_nice;

/// Default maximum lines returned by `read_file` in a single call.
const MAX_READ_LINES: usize = 120;
/// Lines returned when only `start_line` is given, so an open-ended read stays small.
const DEFAULT_READ_LINES: usize = 60;
/// Widest line kept in `grep_search` output; longer (minified/generated) lines are cut.
const MAX_GREP_LINE_CHARS: usize = 200;

/// Default maximum matches returned by `grep_search`.
const DEFAULT_MAX_GREP_MATCHES: usize = 40;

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
        let unranged = args.start_line.is_none() && args.end_line.is_none();
        // A long file read with no range would hand over lines nobody asked for and invite
        // paging; a short note pointing at grep_search costs a fraction of the tokens.
        if unranged && lines.len() > MAX_READ_LINES {
            return Ok(ToolExecutionOutcome {
                output: format!(
                    "[{}: {} lines, too long to read whole. grep_search for what you need, then read_file with start_line/end_line.]",
                    args.path,
                    lines.len()
                ),
                truncated: true,
                summary: format!("read {} (needs a range, {} lines)", args.path, lines.len()),
                edit_info: None,
            });
        }
        let start = args.start_line.unwrap_or(1).max(1);
        // No range at all means a short file here: read it whole.
        let default_len = if unranged {
            MAX_READ_LINES
        } else {
            DEFAULT_READ_LINES
        };
        let end = args
            .end_line
            .unwrap_or(start + default_len - 1)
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
            out.push_str(&format!("{idx}|{}\n", lines[idx - 1]));
        }
        if end < lines.len() {
            // Say the file goes on, but steer to grep_search rather than paging.
            out.push_str(&format!(
                "[lines {start}-{end} of {}; grep_search to locate code, then read only that range]\n",
                lines.len()
            ));
        }
        Ok(ToolExecutionOutcome {
            output: out,
            truncated: end < lines.len(),
            summary: format!("read {}:{start}-{end}", args.path),
            edit_info: None,
        })
    }

    /// Run `rg` or `grep -E` for `pattern` under `target`; `None` when the tool is missing,
    /// times out or fails (any exit other than 0/1 without output), so the caller can fall back.
    async fn run_search(&self, tool: &str, pattern: &str, target: &Path) -> Option<String> {
        let mut cmd = build_pinned_command_with_nice(
            std::ffi::OsStr::new(tool),
            &self.harness_cpus,
            self.nice_level,
        );
        if tool == "rg" {
            cmd.args(["--line-number", "--no-heading", "--max-count", "5"]);
        } else {
            // grep does not read .gitignore, so skip the usual heavy directories and binaries.
            cmd.args(["-rnEI", "-m", "5"]);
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
            .stderr(Stdio::piped());
        let mut async_cmd = tokio::process::Command::from(cmd);
        async_cmd.kill_on_drop(true);
        match timeout(Duration::from_secs(10), async_cmd.output()).await {
            // Exit 0 = matches, 1 = none. Anything else (2 = bad pattern, 126/127 = the tool
            // is missing behind a `nice`/`taskset` wrapper, signals) with no output is a
            // failure, so the caller falls back instead of reporting "no matches".
            Ok(Ok(out)) if matches!(out.status.code(), Some(0 | 1)) || !out.stdout.is_empty() => {
                Some(String::from_utf8_lossy(&out.stdout).into_owned())
            }
            _ => None,
        }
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
            .clamp(1, 100);

        let output = match self.run_search("rg", &args.pattern, &target).await {
            Some(out) => out,
            // No ripgrep (or it rejected the pattern): POSIX extended regex via grep, and only
            // then a literal substring walk.
            None => match self.run_search("grep", &args.pattern, &target).await {
                Some(out) => out,
                None => simple_walk_grep(&target, &args.pattern, max_matches)?,
            },
        };

        // Paths relative to the workspace and capped line width: every hit otherwise repeats
        // the absolute cwd, and one minified line can fill a small context window.
        let cwd_prefix = format!("{}/", self.cwd.display());
        let lines: Vec<String> = output
            .lines()
            .take(max_matches)
            .map(|l| shorten_grep_line(l.strip_prefix(&cwd_prefix).unwrap_or(l)))
            .collect();
        let hits = lines.len();
        let joined = if lines.is_empty() {
            "[no matches]".to_string()
        } else {
            lines.join("\n")
        };
        Ok(ToolExecutionOutcome {
            output: joined,
            truncated: false,
            summary: format!("grep '{}' ({hits} hits)", args.pattern),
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

fn simple_walk_grep(root: &Path, pattern: &str, max_matches: usize) -> Result<String, ToolError> {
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
            // Symlinks are skipped, as `rg` and `grep -r` do: they can loop or leave the workspace.
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                stack.push(p);
            } else if kind.is_file()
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
        assert!(out.contains("a.rs:1:"), "{out}");
        assert!(!out.contains("target"), "ignored dir searched: {out}");
        assert!(!out.contains("other"));
        // An invalid regex is reported as "fall back", not as zero matches.
        assert!(exec.run_search("grep", "(", dir.path()).await.is_none());
        Ok(())
    }
}
