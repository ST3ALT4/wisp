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
use crate::error::CoreError;
use crate::sysprobe::build_pinned_command_with_nice;

/// Default maximum lines returned by `read_file` in a single call.
const MAX_READ_LINES: usize = 120;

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
    ) -> Result<ToolExecutionOutcome, CoreError> {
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

    pub(super) async fn exec_grep(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, CoreError> {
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

    pub(super) async fn exec_edit_file(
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

    pub(super) async fn exec_write_file(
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
            match bridge
                .propose_diff(&abs_str, hunks, self.auto_approve)
                .await
            {
                Ok(d) if d.applied => {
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
                Ok(_) if !self.auto_approve => {
                    return Ok(ToolExecutionOutcome {
                        output: format!(
                            "the user rejected this change in {ide_label}; {display_path} is unchanged"
                        ),
                        truncated: false,
                        summary: format!("rejected {display_path} ({hunk_count} hunks)"),
                        edit_info: Some((display_path.to_string(), hunk_count, false)),
                    });
                }
                Err(e) if !self.auto_approve => {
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

    pub(super) fn exec_find_files(
        &self,
        args_json: &str,
    ) -> Result<ToolExecutionOutcome, CoreError> {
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
