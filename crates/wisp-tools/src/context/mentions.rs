//! `@path:L-R` mentions in prompts: `@src/lib.rs:42`, `@src/lib.rs:12-30`. A bare `@path` gets only a size header.
//!
//! Each mention of an existing file (inside `cwd`) is appended as a fenced snippet, so a range sent
//! from the editor (`:WispSend`) reaches the model verbatim. Unknown paths, and links that lead out of `cwd`, stay plain text.

use std::path::{Component, Path};

/// Most mentions expanded per prompt.
const MAX_MENTIONS: usize = 8;
/// Most lines included per mention.
const MAX_LINES: usize = 120;
/// Most bytes included per mention.
const MAX_BYTES: usize = 32 * 1024;

/// A parsed `@path[:start[-end]]` mention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mention {
    /// Relative path as written.
    pub path: String,
    /// First line (1-based), if given.
    pub start: Option<usize>,
    /// Last line (1-based, inclusive), if given.
    pub end: Option<usize>,
}

/// Find `@path[:L[-R]]` tokens. The `@` must start a word, so emails and `@@` are ignored.
#[must_use]
pub fn parse_mentions(prompt: &str) -> Vec<Mention> {
    let mut out = Vec::new();
    let mut prev: Option<char> = None;
    let chars: Vec<char> = prompt.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let at_word_start =
            prev.is_none_or(|p| p.is_whitespace() || matches!(p, '(' | '[' | '"' | '\'' | '`'));
        if c == '@'
            && at_word_start
            && chars
                .get(i + 1)
                .is_some_and(|n| *n != '@' && !n.is_whitespace())
        {
            let mut j = i + 1;
            while j < chars.len()
                && !chars[j].is_whitespace()
                && !matches!(chars[j], ')' | ']' | '"' | '\'' | '`' | ',')
            {
                j += 1;
            }
            let token: String = chars[i + 1..j].iter().collect();
            let token = token.trim_end_matches(['.', ';', '?', '!']);
            if let Some(m) = parse_token(token) {
                out.push(m);
            }
            i = j;
            prev = chars.get(j.saturating_sub(1)).copied();
            continue;
        }
        prev = Some(c);
        i += 1;
    }
    out
}

fn parse_token(token: &str) -> Option<Mention> {
    let (path, range) = match token.rsplit_once(':') {
        Some((p, r)) if !r.is_empty() && r.chars().all(|c| c.is_ascii_digit() || c == '-') => {
            (p, Some(r))
        }
        _ => (token, None),
    };
    if path.is_empty() {
        return None;
    }
    let (start, end) = match range {
        None => (None, None),
        Some(r) => match r.split_once('-') {
            Some((a, b)) => (a.parse().ok(), b.parse().ok()),
            None => {
                let n = r.parse().ok();
                (n, n)
            }
        },
    };
    Some(Mention {
        path: path.to_string(),
        start: start.filter(|n: &usize| *n > 0),
        end,
    })
}

/// Expand mentions of readable files under `cwd` into fenced snippets appended to the prompt.
#[must_use]
pub fn expand_mentions(prompt: &str, cwd: &Path) -> String {
    let mentions = parse_mentions(prompt);
    let Ok(root) = cwd.canonicalize() else {
        return prompt.to_string();
    };
    let mut blocks = Vec::new();
    for m in mentions.into_iter().take(MAX_MENTIONS) {
        let rel = Path::new(&m.path);
        if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)) {
            continue;
        }
        let Ok(full) = root.join(rel).canonicalize() else {
            continue;
        };
        if !full.starts_with(&root) {
            tracing::warn!(path = %m.path, "mention skipped: it links out of the workspace");
            continue;
        }
        let Some(text) = crate::fs::read_whole(&full)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok())
        else {
            continue;
        };
        if let Some(block) = render_snippet(&m, &text) {
            blocks.push(block);
        }
    }
    if blocks.is_empty() {
        return prompt.to_string();
    }
    format!("{prompt}\n\n{}", blocks.join("\n\n"))
}

fn render_snippet(m: &Mention, text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    // A bare `@path` gets a one-line size header, not the file: the model reads what it needs.
    if m.start.is_none() {
        return Some(format!(
            "@{}: {} lines (grep_search it or read_file a range)",
            m.path,
            lines.len()
        ));
    }
    let first = m.start.unwrap_or(1);
    if first > lines.len().max(1) {
        return None;
    }
    let last = m.end.unwrap_or(lines.len()).max(first).min(lines.len());
    let last = last.min(first + MAX_LINES - 1);
    let mut body = String::new();
    let mut shown = first.saturating_sub(1);
    for line in lines.iter().take(last).skip(first - 1) {
        if body.len() + line.len() + 1 > MAX_BYTES {
            break;
        }
        body.push_str(line);
        body.push('\n');
        shown += 1;
    }
    let lang = Path::new(&m.path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let label = if m.start.is_some() || shown < lines.len() {
        format!("{}:{first}-{shown}", m.path)
    } else {
        m.path.clone()
    };
    Some(format!("@{label}\n```{lang}\n{body}```"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mentions_and_ignores_emails() {
        let got = parse_mentions(
            "fix @src/lib.rs:12-30, see (@README.md) and @a.rs:7. mail me@x.com @@ @",
        );
        assert_eq!(
            got,
            vec![
                Mention {
                    path: "src/lib.rs".into(),
                    start: Some(12),
                    end: Some(30)
                },
                Mention {
                    path: "README.md".into(),
                    start: None,
                    end: None
                },
                Mention {
                    path: "a.rs".into(),
                    start: Some(7),
                    end: Some(7)
                },
            ]
        );
    }

    #[test]
    fn expands_ranges_and_skips_unknown_or_escaping_paths() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let body: String = (1..=10).map(|n| format!("line{n}\n")).collect();
        std::fs::write(dir.path().join("a.rs"), &body)?;
        let out = expand_mentions(
            "look at @a.rs:3-4 and @missing.rs and @../etc/passwd",
            dir.path(),
        );
        assert!(out.contains("@a.rs:3-4\n```rs\nline3\nline4\n```"));
        assert!(!out.contains("missing.rs\n```"));
        assert!(!out.contains("passwd\n```"));
        assert_eq!(expand_mentions("no mentions", dir.path()), "no mentions");
        let whole = expand_mentions("@a.rs", dir.path());
        assert_eq!(
            whole, "@a.rs\n\n@a.rs: 10 lines (grep_search it or read_file a range)",
            "a bare mention attaches only a size header, never the file"
        );
        Ok(())
    }

    #[test]
    fn links_out_of_the_workspace_are_not_followed() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::symlink;
        let outer = tempfile::tempdir()?;
        let ws = outer.path().join("ws");
        std::fs::create_dir(&ws)?;
        std::fs::write(outer.path().join("private"), "SECRET\n")?;
        std::fs::write(ws.join("real.txt"), "fine\n")?;
        symlink("../private", ws.join("notes.txt"))?;
        symlink("..", ws.join("up"))?;
        symlink("real.txt", ws.join("link.txt"))?;
        let prompt = "@notes.txt:1 @up/private:1";
        assert_eq!(expand_mentions(prompt, &ws), prompt);
        assert!(expand_mentions("@link.txt:1", &ws).contains("fine"));
        Ok(())
    }

    #[test]
    fn caps_lines_per_mention() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let body: String = (1..=1000).map(|n| format!("{n}\n")).collect();
        std::fs::write(dir.path().join("big.txt"), &body)?;
        let out = expand_mentions("@big.txt:1-900", dir.path());
        assert!(out.contains("@big.txt:1-120\n"));
        assert!(!out.contains("\n121\n"));
        Ok(())
    }
}
