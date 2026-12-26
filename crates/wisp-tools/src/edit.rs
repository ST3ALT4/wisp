//! Diff-first `SEARCH` / `REPLACE` block patcher with exact and whitespace-fuzzy matching.

use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use wisp_proto::DiffHunk;

use crate::ToolError;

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
) -> Result<(String, Vec<DiffHunk>), ToolError> {
    if blocks.is_empty() {
        return Err(ToolError::Failed(
            "edit_file requires at least one SEARCH/REPLACE block".to_string(),
        ));
    }

    let mut current = original.to_string();
    let mut hunks = Vec::with_capacity(blocks.len());

    for (idx, block) in blocks.iter().enumerate() {
        if block.search.is_empty() {
            return Err(ToolError::Failed(format!(
                "block #{idx}: search text cannot be empty"
            )));
        }

        let Span {
            start: byte_start,
            end: byte_end,
            shift,
        } = find_unique_span(&current, &block.search, idx)?;
        let replace = shift.apply(&block.replace);
        // Models see and write plain `\n`; keep a CRLF file CRLF.
        let replace = if current.contains("\r\n") && !replace.contains("\r\n") {
            replace.replace('\n', "\r\n")
        } else {
            replace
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

    let hunks = in_original_lines(original, &current, hunks, file_path);
    Ok((current, hunks))
}

/// Turn hunks that were made one after the other, each counting lines in the result of the ones
/// before, into hunks that count in `original`. Blocks that touch the same lines become one hunk.
fn in_original_lines(
    original: &str,
    updated: &str,
    mut hunks: Vec<DiffHunk>,
    file_path: &str,
) -> Vec<DiffHunk> {
    let count = |lines: &[String]| u32::try_from(lines.len()).unwrap_or(u32::MAX);
    let mut separate = true;
    // Later hunks first: each is moved back over the earlier ones, whose lines are still the
    // ones they were made with.
    for i in (1..hunks.len()).rev() {
        let (before, rest) = hunks.split_at_mut(i);
        let Some(hunk) = rest.first_mut() else { break };
        for prior in before.iter().rev() {
            let (old, new) = (count(&prior.old_lines), count(&prior.new_lines));
            if hunk.start_line >= prior.start_line.saturating_add(new) {
                hunk.start_line = (hunk.start_line - new).saturating_add(old);
            } else if hunk.start_line.saturating_add(count(&hunk.old_lines)) > prior.start_line {
                separate = false;
            }
        }
    }
    if hunks.len() < 2
        || (separate && apply_hunks(original, &hunks, file_path).is_ok_and(|text| text == updated))
    {
        return hunks;
    }

    let (old, new): (Vec<&str>, Vec<&str>) =
        (original.lines().collect(), updated.lines().collect());
    let same =
        |pairs: &mut dyn Iterator<Item = (&&str, &&str)>| pairs.take_while(|(a, b)| a == b).count();
    let head = same(&mut old.iter().zip(&new));
    let tail = same(&mut old[head..].iter().rev().zip(new[head..].iter().rev()));
    let owned = |lines: &[&str]| lines.iter().map(ToString::to_string).collect();
    vec![DiffHunk {
        file: file_path.to_string(),
        start_line: u32::try_from(head + 1).unwrap_or(u32::MAX),
        old_lines: owned(&old[head..old.len() - tail]),
        new_lines: owned(&new[head..new.len() - tail]),
        rationale: format!("SEARCH/REPLACE blocks #1-#{}", hunks.len()),
    }]
}

/// Apply `hunks`, whose `start_line` counts in `original`, and return the updated text. A hunk
/// without `old_lines` inserts before its `start_line`. Line endings stay as they are.
pub(crate) fn apply_hunks(
    original: &str,
    hunks: &[DiffHunk],
    file_path: &str,
) -> Result<String, ToolError> {
    if hunks.is_empty() {
        return Err(ToolError::Failed(format!("{file_path}: no hunks given")));
    }
    let eol = if original.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = original.split_inclusive('\n').collect();
    let bare = |line: &str| {
        let line = line.strip_suffix('\n').unwrap_or(line);
        line.strip_suffix('\r').unwrap_or(line).to_string()
    };
    let mut ordered: Vec<&DiffHunk> = hunks.iter().collect();
    ordered.sort_by_key(|h| h.start_line);

    let mut updated = String::with_capacity(original.len());
    let mut next = 0usize;
    for hunk in ordered {
        let line = hunk.start_line;
        let start = usize::try_from(line)
            .ok()
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| ToolError::Failed(format!("{file_path}: start_line counts from 1")))?;
        if start < next {
            return Err(ToolError::Failed(format!(
                "{file_path}: the hunk at line {line} overlaps the one before it"
            )));
        }
        let end = start.saturating_add(hunk.old_lines.len());
        let matches = lines.get(start..end).is_some_and(|now| {
            now.iter()
                .map(|l| bare(l))
                .eq(hunk.old_lines.iter().cloned())
        });
        if !matches {
            return Err(ToolError::Failed(format!(
                "{file_path}: old_lines are not what the file has at line {line}"
            )));
        }
        updated.extend(lines[next..start].iter().copied());
        for new in &hunk.new_lines {
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push_str(eol);
            }
            updated.push_str(new);
            updated.push_str(eol);
        }
        next = end;
    }
    updated.extend(lines[next..].iter().copied());
    // A file without a line end at its end stays so.
    if next == lines.len() && !original.is_empty() && !original.ends_with('\n') {
        let len = updated.strip_suffix(eol).map_or(updated.len(), str::len);
        updated.truncate(len);
    }
    Ok(updated)
}

/// Atomically write `contents` to `path` via a sibling temporary file, returning prior bytes for rollback.
pub fn write_file_atomic(path: &Path, contents: &str) -> Result<Option<Vec<u8>>, ToolError> {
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

    // The rename replaces the file, so carry its mode over (e.g. an executable script).
    let mode = fs::metadata(path).ok().map(|m| m.permissions());
    // A private file must not be readable by others while it is written.
    let (tmp_path, mut tmp) = create_temp_beside(path, mode.as_ref().map_or(0o666, |_| 0o600))?;
    let written = tmp
        .write_all(contents.as_bytes())
        .and_then(|()| mode.map_or(Ok(()), |mode| tmp.set_permissions(mode)))
        .and_then(|()| fs::rename(&tmp_path, path));
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    Ok(backup)
}

/// Create a new file next to `path`. Its name cannot be guessed and anything already there is
/// refused, so a link planted in the workspace cannot send the write elsewhere.
fn create_temp_beside(path: &Path, mode: u32) -> std::io::Result<(PathBuf, fs::File)> {
    let mut tries = 0;
    loop {
        let random = RandomState::new().build_hasher().finish();
        let tmp = path.with_file_name(format!(".wisp-{random:016x}.tmp"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&tmp)
        {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists && tries < 16 => tries += 1,
            Err(e) => return Err(e),
        }
    }
}

/// How far the search text's indentation is from the file's, when it is the same on every line.
#[derive(Debug, Default, PartialEq, Eq)]
enum Shift {
    /// Equal, or not the same everywhere: the replacement is used as it is.
    #[default]
    None,
    /// The file has this much more in front.
    Add(String),
    /// The file has this much less.
    Remove(String),
}

impl Shift {
    /// Compare pairs of (file line, search line) that are equal apart from outer whitespace.
    fn between<'a>(pairs: impl Iterator<Item = (&'a str, &'a str)>) -> Self {
        let indent = |line: &'a str| &line[..line.len() - line.trim_start().len()];
        let mut shifts = pairs
            .filter(|(file, _)| !file.trim().is_empty())
            .map(|(file, search)| {
                let (file, search) = (indent(file), indent(search));
                if let Some(more) = file.strip_suffix(search) {
                    Some((more, true))
                } else {
                    search.strip_suffix(file).map(|less| (less, false))
                }
            });
        let Some(Some(first)) = shifts.next() else {
            return Self::None;
        };
        if first.0.is_empty() || !shifts.all(|s| s == Some(first)) {
            return Self::None;
        }
        match first {
            (more, true) => Self::Add(more.to_string()),
            (less, false) => Self::Remove(less.to_string()),
        }
    }

    /// Indent `text` like the file. Unchanged when a line has too little to remove.
    fn apply(&self, text: &str) -> String {
        let blank = |line: &str| line.trim().is_empty();
        let lines = || text.split_inclusive('\n');
        match self {
            Self::Add(more) => lines()
                .flat_map(|l| [if blank(l) { "" } else { more.as_str() }, l])
                .collect(),
            Self::Remove(less) if lines().all(|l| blank(l) || l.starts_with(less)) => lines()
                .map(|l| l.strip_prefix(less.as_str()).unwrap_or(l))
                .collect(),
            _ => text.to_string(),
        }
    }
}

/// Where a search text was found, in bytes.
struct Span {
    start: usize,
    end: usize,
    shift: Shift,
}

fn find_unique_span(haystack: &str, needle: &str, block_idx: usize) -> Result<Span, ToolError> {
    let mut exact_hits = haystack.match_indices(needle);
    if let Some((first_start, _)) = exact_hits.next() {
        if exact_hits.next().is_some() {
            return Err(ToolError::Failed(format!(
                "block #{block_idx}: SEARCH matched multiple locations; include 2-3 more surrounding lines"
            )));
        }
        return Ok(Span {
            start: first_start,
            end: first_start + needle.len(),
            shift: Shift::None,
        });
    }

    // Fallback: line-trimmed fuzzy match (handles slight indentation drift).
    let needle_lines: Vec<&str> = needle.lines().map(str::trim).collect();
    if needle_lines.is_empty() {
        return Err(ToolError::Failed(format!(
            "block #{block_idx}: SEARCH text not found"
        )));
    }

    let line_spans = compute_line_spans(haystack);
    if needle_lines.len() > line_spans.len() {
        return Err(ToolError::Failed(format!(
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
            let file_lines = line_spans[start_idx..start_idx + window]
                .iter()
                .map(|&(s, e)| &haystack[s..e]);
            fuzzy_matches.push(Span {
                start: byte_start,
                end: byte_end,
                shift: Shift::between(file_lines.zip(needle.lines())),
            });
        }
    }

    match (fuzzy_matches.pop(), fuzzy_matches.len() + 1) {
        (None, _) => Err(ToolError::Failed(format!(
            "block #{block_idx}: SEARCH block not found in file"
        ))),
        (Some(only), 1) => Ok(only),
        (Some(_), n) => Err(ToolError::Failed(format!(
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
    fn hunks_apply_by_original_line_and_must_match() -> Result<(), ToolError> {
        let hunk = |start_line: u32, old: &[&str], new: &[&str]| DiffHunk {
            file: "a".to_string(),
            start_line,
            old_lines: old.iter().map(ToString::to_string).collect(),
            new_lines: new.iter().map(ToString::to_string).collect(),
            rationale: String::new(),
        };
        let both = [hunk(3, &["c"], &["C"]), hunk(1, &["a"], &["A", "A2"])];
        assert_eq!(apply_hunks("a\nb\nc", &both, "a")?, "A\nA2\nb\nC");
        assert_eq!(
            apply_hunks("a\r\nb\r\n", &[hunk(2, &["b"], &["B"])], "a")?,
            "a\r\nB\r\n"
        );
        assert_eq!(apply_hunks("", &[hunk(1, &[], &["new"])], "a")?, "new\n");
        assert_eq!(apply_hunks("a", &[hunk(2, &[], &["b"])], "a")?, "a\nb");
        assert_eq!(apply_hunks("a\nb\n", &[hunk(1, &["a"], &[])], "a")?, "b\n");
        for bad in [
            vec![],
            vec![hunk(0, &[], &["x"])],
            vec![hunk(1, &["b"], &["x"])],
            vec![hunk(4, &[], &["x"])],
            vec![hunk(1, &["a", "b"], &[]), hunk(2, &["b"], &[])],
        ] {
            assert!(apply_hunks("a\nb\n", &bad, "a").is_err(), "{bad:?}");
        }
        Ok(())
    }

    #[test]
    fn hunks_of_several_blocks_count_in_the_original() -> Result<(), ToolError> {
        let block = |search: &str, replace: &str| SearchReplaceBlock {
            search: search.to_string(),
            replace: replace.to_string(),
        };
        let src = "a\nb\nc\nd\ne\n";
        let cases = [
            // An earlier block adds or removes lines above, or the blocks are not in file order.
            (vec![block("a", "a\na2"), block("d", "D")], vec![1, 4]),
            (
                vec![block("a\nb\n", ""), block("d", "D"), block("e", "E\nf")],
                vec![1, 4, 5],
            ),
            (
                vec![block("d", "D\nD2"), block("a", "A\nA2"), block("e", "E")],
                vec![4, 1, 5],
            ),
            // The second block changes what the first one wrote.
            (vec![block("b", "x\ny"), block("y\nc", "z")], vec![2]),
            (vec![block("b", "x\ny"), block("x", "w")], vec![2]),
        ];
        for (blocks, starts) in cases {
            let (updated, hunks) = apply_search_replace_text(src, &blocks, "f")?;
            let got: Vec<u32> = hunks.iter().map(|h| h.start_line).collect();
            assert_eq!(got, starts, "{blocks:?}");
            assert_eq!(apply_hunks(src, &hunks, "f")?, updated, "{blocks:?}");
        }
        Ok(())
    }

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
        assert_eq!(out, "a\r\n  x\r\nc\r\n", "CRLF files stay CRLF");
        Ok(())
    }

    #[test]
    fn a_fuzzy_match_indents_the_replacement_like_the_file()
    -> Result<(), Box<dyn std::error::Error>> {
        let edit = |file: &str, search: &str, replace: &str| {
            let block = SearchReplaceBlock {
                search: search.to_string(),
                replace: replace.to_string(),
            };
            apply_search_replace_text(file, &[block], "f").map(|(out, _)| out)
        };
        let file = "class A:\n    def f(self):\n        a()\n\n        b()\n";
        let search = "def f(self):\n    a()\n\n    b()\n";
        let out = edit(
            file,
            search,
            "def f(self):\n    if x:\n        c()\n\n    b()\n",
        )?;
        assert_eq!(
            out,
            "class A:\n    def f(self):\n        if x:\n            c()\n\n        b()\n"
        );
        // Too much indentation in the search text is taken off the replacement.
        let out = edit("a:\n  b\n  c\n", "    a:\n      b\n", "    a:\n      x\n")?;
        assert_eq!(out, "a:\n  x\n  c\n");
        // Uneven differences, and tabs against spaces, say nothing about the replacement.
        let out = edit("  a\n     b\n", "a\n    b\n", "a\n    x\n")?;
        assert_eq!(out, "a\n    x\n");
        let out = edit("\ta\n\tb\n", "    a\n    b\n", "    x\n")?;
        assert_eq!(out, "    x\n");
        Ok(())
    }

    #[test]
    fn a_planted_link_does_not_send_the_write_elsewhere() -> Result<(), Box<dyn std::error::Error>>
    {
        let (dir, outside) = (TempDir::new()?, TempDir::new()?);
        let victim = outside.path().join("victim");
        fs::write(&victim, "mine\n")?;
        let target = dir.path().join("foo");
        fs::write(&target, "old\n")?;
        std::os::unix::fs::symlink(&victim, dir.path().join(".foo.wisp.tmp"))?;
        write_file_atomic(&target, "new\n")?;
        assert_eq!(fs::read_to_string(&victim)?, "mine\n");
        assert_eq!(fs::read_to_string(&target)?, "new\n");
        assert!(!target.symlink_metadata()?.is_symlink());

        let names: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(names.len(), 2, "no temporary file stays: {names:?}");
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
