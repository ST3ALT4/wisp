//! Diff-first `SEARCH` / `REPLACE` block patcher with exact and whitespace-fuzzy matching.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use wisp_proto::DiffHunk;

use crate::error::CoreError;

/// Single targeted `SEARCH` / `REPLACE` edit block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchReplaceBlock {
    /// Exact or indentation-tolerant lines to locate in the file.
    pub search: String,
    /// Replacement lines to substitute at the matched span.
    pub replace: String,
}

/// Apply ordered `SEARCH` / `REPLACE` blocks to `original`, returning updated text and hunk proposals.
pub fn apply_search_replace_text(
    original: &str,
    blocks: &[SearchReplaceBlock],
    file_path: &str,
) -> Result<(String, Vec<DiffHunk>), CoreError> {
    if blocks.is_empty() {
        return Err(CoreError::Inference(
            "edit_file requires at least one SEARCH/REPLACE block".to_string(),
        ));
    }

    let mut current = original.to_string();
    let mut hunks = Vec::with_capacity(blocks.len());

    for (idx, block) in blocks.iter().enumerate() {
        if block.search.is_empty() {
            return Err(CoreError::Inference(format!(
                "block #{idx}: search text cannot be empty"
            )));
        }

        let (byte_start, byte_end) = find_unique_span(&current, &block.search, idx)?;
        // Models see and write plain `\n`; keep a CRLF file CRLF.
        let replace = if current.contains("\r\n") && !block.replace.contains("\r\n") {
            block.replace.replace('\n', "\r\n")
        } else {
            block.replace.clone()
        };
        let start_line = line_number_at_offset(&current, byte_start);

        let mut next =
            String::with_capacity(current.len() - (byte_end - byte_start) + replace.len());
        next.push_str(&current[..byte_start]);
        next.push_str(&replace);
        next.push_str(&current[byte_end..]);

        let line_start = current[..byte_start].rfind('\n').map_or(0, |p| p + 1);
        let (old_line_end, new_line_end) = if current[byte_start..byte_end].ends_with('\n')
            && (replace.ends_with('\n') || replace.is_empty())
        {
            (
                byte_end - 1,
                (byte_start + replace.len()).saturating_sub(usize::from(!replace.is_empty())),
            )
        } else {
            let tail_nl = current[byte_end..]
                .find('\n')
                .unwrap_or(current.len() - byte_end);
            (byte_end + tail_nl, byte_start + replace.len() + tail_nl)
        };
        let old_lines: Vec<String> = current[line_start..old_line_end]
            .lines()
            .map(ToString::to_string)
            .collect();
        let new_lines: Vec<String> = next[line_start..new_line_end]
            .lines()
            .map(ToString::to_string)
            .collect();

        hunks.push(DiffHunk {
            file: file_path.to_string(),
            start_line,
            old_lines,
            new_lines,
            rationale: format!("SEARCH/REPLACE block #{}", idx + 1),
        });
        current = next;
    }

    Ok((current, hunks))
}

/// Atomically write `contents` to `path` via a sibling temporary file, returning prior bytes for rollback.
pub fn write_file_atomic(path: &Path, contents: &str) -> Result<Option<Vec<u8>>, CoreError> {
    let backup = if path.exists() {
        Some(fs::read(path)?)
    } else {
        None
    };

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tmp_name = format!(
        ".{}.wisp.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("edit")
    );
    let tmp_path = path.with_file_name(tmp_name);
    let written = fs::write(&tmp_path, contents.as_bytes())
        .and_then(|()| match fs::metadata(path) {
            // The rename replaces the file, so carry its mode over (e.g. an executable script).
            Ok(meta) => fs::set_permissions(&tmp_path, meta.permissions()),
            Err(_) => Ok(()),
        })
        .and_then(|()| fs::rename(&tmp_path, path));
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    Ok(backup)
}

fn find_unique_span(
    haystack: &str,
    needle: &str,
    block_idx: usize,
) -> Result<(usize, usize), CoreError> {
    let mut exact_hits = haystack.match_indices(needle);
    if let Some((first_start, _)) = exact_hits.next() {
        if exact_hits.next().is_some() {
            return Err(CoreError::Inference(format!(
                "block #{block_idx}: SEARCH matched multiple locations; include 2-3 more surrounding lines"
            )));
        }
        return Ok((first_start, first_start + needle.len()));
    }

    // Fallback: line-trimmed fuzzy match (handles slight indentation drift).
    let needle_lines: Vec<&str> = needle.lines().map(str::trim).collect();
    if needle_lines.is_empty() {
        return Err(CoreError::Inference(format!(
            "block #{block_idx}: SEARCH text not found"
        )));
    }

    let line_spans = compute_line_spans(haystack);
    if needle_lines.len() > line_spans.len() {
        return Err(CoreError::Inference(format!(
            "block #{block_idx}: SEARCH has more lines than target file"
        )));
    }

    let mut fuzzy_matches = Vec::new();
    let window = needle_lines.len();
    for start_idx in 0..=(line_spans.len() - window) {
        let all_match = (0..window).all(|offset| {
            let (s, e) = line_spans[start_idx + offset];
            haystack[s..e].trim() == needle_lines[offset]
        });
        if all_match {
            let byte_start = line_spans[start_idx].0;
            // Spans exclude the line ending; take it too when the search text had one, or the
            // replacement's own newline would add a blank line.
            let byte_end = if needle.ends_with('\n') {
                line_spans
                    .get(start_idx + window)
                    .map_or(haystack.len(), |next| next.0)
            } else {
                line_spans[start_idx + window - 1].1
            };
            fuzzy_matches.push((byte_start, byte_end));
        }
    }

    match fuzzy_matches.len() {
        0 => Err(CoreError::Inference(format!(
            "block #{block_idx}: SEARCH block not found in file"
        ))),
        1 => Ok(fuzzy_matches[0]),
        n => Err(CoreError::Inference(format!(
            "block #{block_idx}: fuzzy SEARCH matched {n} locations; add more anchor lines"
        ))),
    }
}

fn compute_line_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    for (idx, b) in text.bytes().enumerate() {
        if b == b'\n' {
            let end = if idx > start && text.as_bytes()[idx - 1] == b'\r' {
                idx - 1
            } else {
                idx
            };
            spans.push((start, end));
            start = idx + 1;
        }
    }
    if start < text.len() {
        spans.push((start, text.len()));
    }
    spans
}

fn line_number_at_offset(text: &str, offset: usize) -> u32 {
    let prefix = &text[..offset.min(text.len())];
    let newlines = prefix.bytes().filter(|&b| b == b'\n').count();
    u32::try_from(newlines + 1).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn exact_and_fuzzy_search_replace_apply_and_reject_ambiguous()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = "fn a() {\n    let x = 1;\n}\nfn b() {\n    let y = 2;\n}\n";
        let (updated, hunks) = apply_search_replace_text(
            src,
            &[SearchReplaceBlock {
                search: "let x = 1;".to_string(),
                replace: "    let x = 42;".to_string(),
            }],
            "src/lib.rs",
        )?;
        assert!(updated.contains("let x = 42;"));
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].start_line, 2);

        let (_, inline_hunks) = apply_search_replace_text(
            "fn f() {\n    let y = 2;\n}\n",
            &[SearchReplaceBlock {
                search: "let y = 2;".to_string(),
                replace: "let y = 99;".to_string(),
            }],
            "inline.rs",
        )?;
        assert_eq!(inline_hunks[0].old_lines, vec!["    let y = 2;"]);
        assert_eq!(inline_hunks[0].new_lines, vec!["    let y = 99;"]);

        let ambiguous = "let v = 1;\nlet v = 1;\n";
        let err = apply_search_replace_text(
            ambiguous,
            &[SearchReplaceBlock {
                search: "let v = 1;".to_string(),
                replace: "let v = 2;".to_string(),
            }],
            "dup.rs",
        );
        assert!(err.is_err());

        let dir = TempDir::new()?;
        let target = dir.path().join("sample.rs");
        let prior = write_file_atomic(&target, "fn main() {}\n")?;
        assert!(prior.is_none());
        assert_eq!(fs::read_to_string(&target)?, "fn main() {}\n");
        Ok(())
    }

    #[test]
    fn fuzzy_match_keeps_line_endings_exact() -> Result<(), Box<dyn std::error::Error>> {
        // The search text has the wrong indentation, so only the fuzzy pass finds it.
        let block = |search: &str, replace: &str| {
            [SearchReplaceBlock {
                search: search.to_string(),
                replace: replace.to_string(),
            }]
        };
        let (out, _) = apply_search_replace_text("a\n    b\nc\n", &block("\tb\n", "    x\n"), "f")?;
        assert_eq!(out, "a\n    x\nc\n", "no extra blank line");
        let (out, _) = apply_search_replace_text("a\n    b\nc\n", &block("\tb\n", ""), "f")?;
        assert_eq!(out, "a\nc\n", "deleting a line removes its newline");
        let (out, _) = apply_search_replace_text("a\r\n  b\r\nc\r\n", &block("b\n", "x\n"), "f")?;
        assert_eq!(out, "a\r\nx\r\nc\r\n", "CRLF files stay CRLF");
        Ok(())
    }

    #[test]
    fn atomic_write_keeps_the_file_mode() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new()?;
        let script = dir.path().join("run.sh");
        fs::write(&script, "#!/bin/sh\n")?;
        fs::set_permissions(&script, fs::Permissions::from_mode(0o750))?;
        write_file_atomic(&script, "#!/bin/sh\necho hi\n")?;
        assert_eq!(fs::metadata(&script)?.permissions().mode() & 0o777, 0o750);
        Ok(())
    }
}
