//! Structured, deterministic summary of agent history that is about to be compacted.
//!
//! Instead of first lines of messages, the digest records what a coding agent needs to keep
//! working: files edited and read, commands with exit codes, open problems (failed commands,
//! refused edits, latest diagnostics), earlier user requests and the agent's own latest notes.
//! A digest from an earlier compaction is parsed back and merged, so file and command lists
//! stay complete across repeated compactions instead of decaying into a pile of lines.

use std::collections::BTreeMap;

use serde_json::Value;

use wisp_inference::{ChatMessage, ToolCall};

const EDITED: &str = "Files edited (re-read before editing again):";
const READ: &str = "Files read:";
const COMMANDS: &str = "Commands run:";
const PROBLEMS: &str = "Open problems:";
const REQUESTS: &str = "Earlier requests:";
const AGENT: &str = "Agent's latest notes:";
const NOTES: &str = "Notes:";
const SECTIONS: [&str; 7] = [EDITED, READ, COMMANDS, PROBLEMS, REQUESTS, AGENT, NOTES];

const MAX_EDITED: usize = 30;
const MAX_READ: usize = 20;
const MAX_COMMANDS: usize = 10;
const MAX_PROBLEMS: usize = 6;
const MAX_REQUESTS: usize = 5;
const MAX_AGENT: usize = 4;
const MAX_NOTES: usize = 12;
const MAX_LINE_CHARS: usize = 180;
/// Prefix of problems that come from the latest diagnostics (replaced, not accumulated).
const DIAG_PREFIX: &str = "diagnostic: ";
/// Stands in for a diagnostics block identical to the one already in history.
pub const UNCHANGED_DIAGNOSTICS: &str = "unchanged since the last check (see above)";

/// Facts extracted from compacted history, ready to render or merge.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkDigest {
    /// Edited files in first-edit order, with total hunks applied.
    edited: Vec<(String, usize)>,
    /// Files read (most recent last).
    read: Vec<String>,
    /// Commands with their outcome, e.g. "`cargo test` -> exit 101".
    commands: Vec<String>,
    /// Unresolved failures.
    problems: Vec<String>,
    /// Earlier user prompts other than the current task.
    requests: Vec<String>,
    /// The agent's own latest prose.
    agent: Vec<String>,
    /// Free-form notes: an LLM summary, or an older/foreign summary's lines.
    notes: Vec<String>,
}

impl WorkDigest {
    /// Build a digest from the messages being compacted (oldest first).
    ///
    /// `is_summary(msg)` returns the summary body of an earlier compaction message, if `msg`
    /// is one; that body is parsed back and merged. `is_prompt(msg)` marks user prompts.
    #[must_use]
    pub fn from_messages(
        middle: &[ChatMessage],
        summary_body: impl Fn(&ChatMessage) -> Option<&str>,
        is_prompt: impl Fn(&ChatMessage) -> bool,
    ) -> Self {
        let mut d = Self::default();
        // The latest call with each id so far: some backends start again at `call_0` every turn.
        let mut calls: BTreeMap<&str, &ToolCall> = BTreeMap::new();
        for msg in middle {
            calls.extend(msg.tool_calls.iter().map(|tc| (tc.id.as_str(), tc)));
            if let Some(body) = summary_body(msg) {
                d.absorb_rendered(body);
                continue;
            }
            match msg.role.as_str() {
                "tool" => {
                    let call = msg.tool_call_id.as_deref().and_then(|id| calls.get(id));
                    d.absorb_tool_result(call.copied(), &msg.content);
                }
                "assistant" => {
                    let text = one_line(strip_context(&msg.content));
                    if !text.is_empty() {
                        push_capped(&mut d.agent, text, MAX_AGENT);
                    }
                }
                "user" if is_prompt(msg) => {
                    let text = one_line(strip_context(&msg.content));
                    if !text.is_empty() {
                        push_capped(&mut d.requests, text, MAX_REQUESTS);
                    }
                }
                _ => {}
            }
        }
        d
    }

    /// Replace the free-form notes (e.g. with an LLM-written summary).
    pub fn set_notes(&mut self, text: &str) {
        self.notes = text
            .lines()
            .map(|l| l.trim().trim_start_matches(['-', '*', '•']).trim())
            .filter(|l| !l.is_empty())
            .map(one_line)
            .take(MAX_NOTES)
            .collect();
    }

    /// Render as plain text sections; empty sections are left out.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        let mut section = |title: &str, lines: &mut dyn Iterator<Item = String>| {
            let mut first = true;
            for line in lines {
                if first {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(title);
                    out.push('\n');
                    first = false;
                }
                out.push_str("- ");
                out.push_str(&line);
                out.push('\n');
            }
        };
        let edited = tail(&self.edited, MAX_EDITED);
        section(
            EDITED,
            &mut edited
                .iter()
                .map(|(p, n)| format!("{p} ({n} hunk{})", if *n == 1 { "" } else { "s" })),
        );
        let read: Vec<&String> = self
            .read
            .iter()
            .filter(|r| !self.edited.iter().any(|(p, _)| p == *r))
            .collect();
        section(
            READ,
            &mut tail(&read, MAX_READ).iter().map(|s| (*s).clone()),
        );
        section(COMMANDS, &mut self.commands.iter().cloned());
        section(PROBLEMS, &mut self.problems.iter().cloned());
        section(REQUESTS, &mut self.requests.iter().cloned());
        section(AGENT, &mut self.agent.iter().cloned());
        section(NOTES, &mut self.notes.iter().cloned());
        out.trim_end().to_string()
    }

    /// Merge a previously rendered digest (or any other summary text) into this one.
    fn absorb_rendered(&mut self, body: &str) {
        let mut current: Option<&str> = None;
        for raw in body.lines() {
            let line = raw.trim_end();
            if let Some(title) = SECTIONS.iter().find(|t| line == **t) {
                current = Some(title);
                continue;
            }
            let item = line.trim_start().strip_prefix("- ").unwrap_or(line).trim();
            if item.is_empty() {
                continue;
            }
            match current {
                Some(EDITED) => {
                    let (path, hunks) = parse_edited(item);
                    self.add_edit(path, hunks);
                }
                Some(READ) => self.add_read(item),
                Some(COMMANDS) => push_capped(&mut self.commands, item.to_string(), MAX_COMMANDS),
                Some(PROBLEMS) => push_capped(&mut self.problems, item.to_string(), MAX_PROBLEMS),
                Some(REQUESTS) => push_capped(&mut self.requests, item.to_string(), MAX_REQUESTS),
                Some(AGENT) => push_capped(&mut self.agent, item.to_string(), MAX_AGENT),
                // Notes, or text from a summary that wasn't ours (Lua hook, older format).
                _ => push_capped(&mut self.notes, one_line(item), MAX_NOTES),
            }
        }
    }

    fn absorb_tool_result(&mut self, call: Option<&ToolCall>, content: &str) {
        let output = strip_context(content);
        if let Some(diags) = diagnostics_block(content) {
            self.problems.retain(|p| !p.starts_with(DIAG_PREFIX));
            for d in diags.into_iter().take(3) {
                push_capped(
                    &mut self.problems,
                    format!("{DIAG_PREFIX}{d}"),
                    MAX_PROBLEMS,
                );
            }
        }
        let Some(call) = call else {
            return;
        };
        let args: Value = serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
        let arg = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").trim();
        match call.name.as_str() {
            "edit_file" | "write_file" => {
                let path = arg("path");
                if path.is_empty() {
                    return;
                }
                let first = output.lines().next().unwrap_or("").trim();
                if first.starts_with("wrote ")
                    || first.starts_with("applied ")
                    || first.starts_with("applied in ")
                {
                    self.add_edit(path, hunks_in(first).unwrap_or(1));
                    self.problems
                        .retain(|p| !p.starts_with(&format!("edit of {path} ")));
                } else {
                    push_capped(
                        &mut self.problems,
                        one_line(&format!("edit of {path} not applied: {first}")),
                        MAX_PROBLEMS,
                    );
                }
            }
            "read_file" => {
                let path = arg("path");
                if !path.is_empty() && !output.starts_with("tool_error") {
                    self.add_read(path);
                }
            }
            "run_command" => {
                let cmd = one_line(arg("command"));
                if cmd.is_empty() {
                    return;
                }
                let tag = format!("`{cmd}`");
                match exit_code(output) {
                    Some(0) => {
                        push_capped(&mut self.commands, format!("{tag} -> exit 0"), MAX_COMMANDS);
                        self.problems.retain(|p| !p.starts_with(&tag));
                    }
                    Some(code) => {
                        push_capped(
                            &mut self.commands,
                            format!("{tag} -> exit {code}"),
                            MAX_COMMANDS,
                        );
                        self.problems.retain(|p| !p.starts_with(&tag));
                        push_capped(
                            &mut self.problems,
                            one_line(&format!(
                                "{tag} failed (exit {code}): {}",
                                error_line(output)
                            )),
                            MAX_PROBLEMS,
                        );
                    }
                    None => {
                        let first = output.lines().next().unwrap_or("").trim();
                        push_capped(
                            &mut self.problems,
                            one_line(&format!("{tag} did not run: {first}")),
                            MAX_PROBLEMS,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn add_edit(&mut self, path: &str, hunks: usize) {
        if let Some(e) = self.edited.iter_mut().find(|(p, _)| p == path) {
            e.1 += hunks;
        } else {
            self.edited.push((path.to_string(), hunks));
        }
    }

    fn add_read(&mut self, path: &str) {
        self.read.retain(|p| p != path);
        self.read.push(path.to_string());
        if self.read.len() > MAX_READ * 2 {
            self.read.remove(0);
        }
    }
}

fn tail<T>(items: &[T], n: usize) -> &[T] {
    &items[items.len().saturating_sub(n)..]
}

fn push_capped(list: &mut Vec<String>, item: String, cap: usize) {
    list.retain(|x| x != &item);
    list.push(item);
    if list.len() > cap {
        let extra = list.len() - cap;
        list.drain(..extra);
    }
}

/// Collapse whitespace to one line and cut it to [`MAX_LINE_CHARS`].
fn one_line(text: &str) -> String {
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.chars().count() <= MAX_LINE_CHARS {
        joined
    } else {
        let cut: String = joined.chars().take(MAX_LINE_CHARS - 3).collect();
        format!("{cut}...")
    }
}

/// Drop the live `<context>` block wisp appends to the newest message.
fn strip_context(content: &str) -> &str {
    content
        .find("\n\n<context>\n")
        .map_or(content, |i| &content[..i])
        .trim()
}

/// Diagnostic lines from the `lsp_diagnostics:` section of a `<context>` block; `None` also when
/// it only says that nothing changed.
fn diagnostics_block(content: &str) -> Option<Vec<String>> {
    let start = content.find("<context>\n")?;
    let block = &content[start..];
    let diag_start = block.find("lsp_diagnostics:\n")? + "lsp_diagnostics:\n".len();
    let lines: Vec<String> = block[diag_start..]
        .lines()
        .take_while(|l| !l.starts_with("</context>"))
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(one_line)
        .collect();
    (!lines.is_empty() && lines != [UNCHANGED_DIAGNOSTICS]).then_some(lines)
}

/// `exit=N` on the first line of `run_command` output.
fn exit_code(output: &str) -> Option<i32> {
    output
        .lines()
        .next()?
        .trim()
        .strip_prefix("exit=")?
        .parse()
        .ok()
}

/// The most telling line of a failed command's output.
fn error_line(output: &str) -> String {
    let body = output.lines().skip(1);
    let lines: Vec<&str> = body
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != "--- stderr ---")
        .collect();
    let key = ["error", "failed", "panicked", "fatal", "not found"];
    lines
        .iter()
        .find(|l| {
            let low = l.to_ascii_lowercase();
            key.iter().any(|k| low.contains(k))
        })
        .or_else(|| lines.last())
        .map_or_else(String::new, |l| (*l).to_string())
}

/// `N` from "... N hunk(s) ..." in an edit result.
fn hunks_in(line: &str) -> Option<usize> {
    let idx = line.find(" hunk")?;
    line[..idx].rsplit(' ').next()?.parse().ok()
}

/// Split a rendered "path (N hunks)" item.
fn parse_edited(item: &str) -> (&str, usize) {
    if let Some(open) = item.rfind(" (")
        && item.ends_with(')')
        && let Some(n) = item[open + 2..]
            .split(' ')
            .next()
            .and_then(|n| n.parse().ok())
    {
        return (&item[..open], n);
    }
    (item, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(id: &str, name: &str, args: Value) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: args.to_string(),
        }
    }

    fn assistant(calls: Vec<ToolCall>) -> ChatMessage {
        ChatMessage::assistant("", None, calls)
    }

    fn summary_body(m: &ChatMessage) -> Option<&str> {
        m.content.strip_prefix("[summary]\n")
    }

    fn is_prompt(m: &ChatMessage) -> bool {
        m.role == "user" && !m.content.starts_with("[summary]")
    }

    fn history() -> Vec<ChatMessage> {
        use serde_json::json;
        vec![
            ChatMessage::user("fix the parser"),
            assistant(vec![call(
                "1",
                "read_file",
                json!({"path": "src/parse.rs"}),
            )]),
            ChatMessage::tool("1", "1: fn parse() {}"),
            assistant(vec![call(
                "2",
                "edit_file",
                json!({"path": "src/parse.rs"}),
            )]),
            ChatMessage::tool("2", "wrote 2 hunk(s) to src/parse.rs"),
            assistant(vec![call(
                "3",
                "run_command",
                json!({"command": "cargo test"}),
            )]),
            ChatMessage::tool(
                "3",
                "exit=101\nrunning 3 tests\n--- stderr ---\nerror[E0308]: mismatched types\n",
            ),
            assistant(vec![call("4", "edit_file", json!({"path": "src/lib.rs"}))]),
            ChatMessage::tool(
                "4",
                "the user rejected this change; src/lib.rs is unchanged. Ask or try a different approach.",
            ),
            ChatMessage::assistant(
                "The test fails on a type mismatch; next I will fix the return type.",
                None,
                Vec::new(),
            ),
        ]
    }

    #[test]
    fn records_files_commands_problems_and_notes() {
        let d = WorkDigest::from_messages(&history(), summary_body, is_prompt);
        let text = d.render();
        assert!(text.contains("- src/parse.rs (2 hunks)"), "{text}");
        assert!(
            !text.contains(READ),
            "an edited file is not listed as read too: {text}"
        );
        assert!(text.contains("- `cargo test` -> exit 101"), "{text}");
        assert!(
            text.contains("`cargo test` failed (exit 101): error[E0308]: mismatched types"),
            "{text}"
        );
        assert!(text.contains("edit of src/lib.rs not applied"), "{text}");
        assert!(text.contains("- fix the parser"), "{text}");
        assert!(text.contains("next I will fix the return type"), "{text}");
    }

    #[test]
    fn merging_an_earlier_digest_keeps_everything_and_resolves_problems() {
        use serde_json::json;
        let first = WorkDigest::from_messages(&history(), summary_body, is_prompt).render();
        let later = vec![
            ChatMessage::user(format!("[summary]\n{first}")),
            assistant(vec![call(
                "5",
                "edit_file",
                json!({"path": "src/parse.rs"}),
            )]),
            ChatMessage::tool("5", "wrote 1 hunk(s) to src/parse.rs"),
            assistant(vec![call(
                "6",
                "run_command",
                json!({"command": "cargo test"}),
            )]),
            ChatMessage::tool("6", "exit=0\nok\n"),
        ];
        let text = WorkDigest::from_messages(&later, summary_body, is_prompt).render();
        assert!(text.contains("- src/parse.rs (3 hunks)"), "{text}");
        assert!(text.contains("- `cargo test` -> exit 0"), "{text}");
        assert!(
            !text.contains("failed (exit 101)"),
            "a passing rerun resolves the failure: {text}"
        );
        assert!(text.contains("edit of src/lib.rs not applied"), "{text}");
        assert!(text.contains("- fix the parser"), "{text}");
    }

    #[test]
    fn latest_diagnostics_replace_older_ones_and_foreign_summaries_become_notes() {
        use serde_json::json;
        let msgs = vec![
            ChatMessage::user("[summary]\nsome free-form summary from a Lua hook"),
            assistant(vec![call("1", "edit_file", json!({"path": "a.rs"}))]),
            ChatMessage::tool(
                "1",
                "wrote 1 hunk(s) to a.rs\n\n<context>\nlsp_diagnostics:\nE a.rs:3 old error\n</context>",
            ),
            assistant(vec![call("2", "edit_file", json!({"path": "a.rs"}))]),
            ChatMessage::tool(
                "2",
                "wrote 1 hunk(s) to a.rs\n\n<context>\nlsp_diagnostics:\nE a.rs:9 new error\n</context>",
            ),
        ];
        let text = WorkDigest::from_messages(&msgs, summary_body, is_prompt).render();
        assert!(text.contains("diagnostic: E a.rs:9 new error"), "{text}");
        assert!(!text.contains("old error"), "{text}");
        assert!(
            text.contains("- some free-form summary from a Lua hook"),
            "{text}"
        );
        assert!(text.contains("- a.rs (2 hunks)"), "{text}");
    }

    #[test]
    fn repeated_call_ids_and_unchanged_diagnostics() {
        use serde_json::json;
        let msgs = vec![
            assistant(vec![call("call_0", "edit_file", json!({"path": "a.rs"}))]),
            ChatMessage::tool(
                "call_0",
                "wrote 1 hunk(s) to a.rs\n\n<context>\nlsp_diagnostics:\nE a.rs:3 real error\n</context>",
            ),
            assistant(vec![call("call_0", "edit_file", json!({"path": "b.rs"}))]),
            ChatMessage::tool(
                "call_0",
                format!(
                    "wrote 2 hunk(s) to b.rs\n\n<context>\nlsp_diagnostics:\n{UNCHANGED_DIAGNOSTICS}\n</context>"
                ),
            ),
        ];
        let text = WorkDigest::from_messages(&msgs, summary_body, is_prompt).render();
        assert!(text.contains("- a.rs (1 hunk)\n- b.rs (2 hunks)"), "{text}");
        assert!(text.contains("diagnostic: E a.rs:3 real error"), "{text}");
        assert!(!text.contains("unchanged since"), "{text}");
    }

    #[test]
    fn notes_are_replaceable_and_bounded() {
        let mut d = WorkDigest::default();
        d.set_notes("- decided to keep the old API\n* plan: fix tests\n\n");
        assert_eq!(
            d.render(),
            "Notes:\n- decided to keep the old API\n- plan: fix tests"
        );
        let long = "x".repeat(500);
        d.set_notes(&long);
        assert!(d.render().len() < 250);
    }
}
