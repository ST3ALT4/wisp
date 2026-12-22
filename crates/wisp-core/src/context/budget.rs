//! Context token budgeting, rolling history compaction, and head+tail tool-output truncation.

use crate::inference::ChatMessage;

/// Default head lines preserved when truncating verbose tool outputs.
pub const DEFAULT_HEAD_LINES: usize = 25;

/// Default tail lines preserved when truncating verbose tool outputs.
pub const DEFAULT_TAIL_LINES: usize = 40;

/// Default hard byte ceiling for a single tool response (`8 KiB`).
pub const DEFAULT_MAX_TOOL_BYTES: usize = 8 * 1024;

/// Characters per token assumed until the backend reports real prompt token counts.
pub const DEFAULT_CHARS_PER_TOKEN: f64 = 3.6;

/// Smallest size a message is shrunk to by `ContextBudgeter::fit_to_window`.
const MIN_SHRUNK_BYTES: usize = 512;

/// Slice verbose tool output in a single pass without trial allocations, preserving `head_lines` + `tail_lines`.
#[must_use]
pub fn truncate_tool_output(
    raw: &str,
    head_lines: usize,
    tail_lines: usize,
    max_bytes: usize,
) -> (String, bool) {
    let bytes = raw.as_bytes();
    let total_lines = count_lines(raw);
    if total_lines <= head_lines.saturating_add(tail_lines) && raw.len() <= max_bytes {
        return (raw.to_string(), false);
    }

    let head_end = find_head_end(bytes, head_lines);
    let tail_start = find_tail_start(bytes, tail_lines);

    if head_end >= tail_start {
        let cut = floor_char_boundary(raw, max_bytes.saturating_sub(48));
        let mut out = String::with_capacity(cut + 48);
        out.push_str(&raw[..cut]);
        out.push_str("\n[... output truncated to byte limit ...]");
        return (out, true);
    }

    let middle = &bytes[head_end..tail_start];
    let omitted_lines = middle
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        .saturating_sub(1);
    let banner = format!(
        "\n[... {omitted_lines} lines ({} total bytes) omitted ...]\n",
        raw.len()
    );

    let budget_for_text = max_bytes.saturating_sub(banner.len());
    let head_cap = (budget_for_text / 3).max(64).min(budget_for_text);
    let head_slice_end = floor_char_boundary(raw, head_end.min(head_cap));

    let remaining_budget = budget_for_text.saturating_sub(head_slice_end);
    let raw_tail_len = raw.len().saturating_sub(tail_start);
    let tail_slice_start = if raw_tail_len > remaining_budget {
        ceil_char_boundary(raw, raw.len().saturating_sub(remaining_budget))
    } else {
        tail_start
    };

    let head_str = raw[..head_slice_end].trim_end_matches('\r');
    let tail_str = &raw[tail_slice_start..];
    let mut out = String::with_capacity(head_str.len() + banner.len() + tail_str.len());
    out.push_str(head_str);
    out.push_str(&banner);
    out.push_str(tail_str);
    (out, true)
}

fn count_lines(raw: &str) -> usize {
    if raw.is_empty() {
        return 0;
    }
    let newlines = raw.bytes().filter(|&b| b == b'\n').count();
    if raw.ends_with('\n') {
        newlines
    } else {
        newlines + 1
    }
}

fn find_head_end(bytes: &[u8], head_lines: usize) -> usize {
    if head_lines == 0 {
        return 0;
    }
    let mut seen = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            seen += 1;
            if seen == head_lines {
                return idx;
            }
        }
    }
    bytes.len()
}

fn find_tail_start(bytes: &[u8], tail_lines: usize) -> usize {
    if tail_lines == 0 {
        return bytes.len();
    }
    let effective_end = if bytes.last() == Some(&b'\n') {
        bytes.len() - 1
    } else {
        bytes.len()
    };
    let mut seen = 0usize;
    for idx in (0..effective_end).rev() {
        if bytes[idx] == b'\n' {
            seen += 1;
            if seen == tail_lines {
                return idx + 1;
            }
        }
    }
    0
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Tracks prompt/decode token usage and determines when rolling compaction must run.
#[derive(Debug, Clone)]
pub struct ContextBudgeter {
    max_num_ctx: u32,
    compaction_trigger: u32,
    chars_per_token: f64,
    last_reported_prompt_tokens: u32,
}

impl ContextBudgeter {
    /// Build a budgeter from `max_num_ctx` and optional explicit trigger override.
    #[must_use]
    pub fn new(max_num_ctx: u32, trigger_override: Option<u32>) -> Self {
        let default_trigger = ((u64::from(max_num_ctx) * 3) / 4).max(512) as u32;
        let compaction_trigger = trigger_override
            .unwrap_or(default_trigger)
            .min(max_num_ctx.saturating_sub(256).max(256));
        Self {
            max_num_ctx,
            compaction_trigger,
            chars_per_token: DEFAULT_CHARS_PER_TOKEN,
            last_reported_prompt_tokens: 0,
        }
    }

    /// Update token calibration using exact counts reported by the backend.
    pub fn record_backend_usage(&mut self, prompt_tokens: u32, messages: &[ChatMessage]) {
        if prompt_tokens == 0 {
            return;
        }
        self.last_reported_prompt_tokens = prompt_tokens;
        let total_chars: usize = messages.iter().map(message_char_len).sum();
        if total_chars > 200 {
            let ratio = (total_chars as f64) / f64::from(prompt_tokens);
            self.chars_per_token = ratio.clamp(2.2, 5.5);
        }
    }

    /// Estimate total tokens across `messages` using calibrated characters-per-token ratio.
    #[must_use]
    pub fn estimate_tokens(&self, messages: &[ChatMessage]) -> u32 {
        estimate_tokens_at(messages, self.chars_per_token)
    }

    /// Return `true` when estimated context crosses the compaction threshold.
    #[must_use]
    pub fn should_compact(&self, messages: &[ChatMessage]) -> bool {
        messages.len() > 5 && self.estimate_tokens(messages) >= self.compaction_trigger
    }

    /// Shrink the largest non-system messages (head + tail kept) until the estimate fits
    /// `5/8` of the context window, leaving room for tool schemas and the reply.
    ///
    /// Fixed per-item caps (`@file` snippets, tool output) ignore the window size, so a small
    /// window can still be overrun by one large item. Returns how many messages were shrunk.
    pub fn fit_to_window(&self, messages: &mut [ChatMessage]) -> usize {
        let target = ((u64::from(self.max_num_ctx) * 5) / 8) as u32;
        let mut shrunk = 0;
        for _ in 0..16 {
            let est = self.estimate_tokens(messages);
            if est <= target {
                break;
            }
            let Some((idx, len)) = messages
                .iter()
                .enumerate()
                .filter(|(_, m)| m.role != "system")
                .map(|(i, m)| (i, m.content.len()))
                .max_by_key(|&(_, len)| len)
            else {
                break;
            };
            let excess_bytes = (f64::from(est - target) * self.chars_per_token).ceil() as usize;
            let new_max = len.saturating_sub(excess_bytes).max(MIN_SHRUNK_BYTES);
            if new_max >= len {
                break;
            }
            let (cut, _) = truncate_tool_output(
                &messages[idx].content,
                DEFAULT_HEAD_LINES,
                DEFAULT_TAIL_LINES,
                new_max,
            );
            if cut.len() >= len {
                break;
            }
            messages[idx].content = cut;
            shrunk += 1;
        }
        shrunk
    }

    /// Current active context window limit.
    #[must_use]
    pub const fn max_num_ctx(&self) -> u32 {
        self.max_num_ctx
    }

    /// Clamp active context limit downward under memory pressure.
    pub fn clamp_max_ctx(&mut self, new_max: u32) {
        self.max_num_ctx = self.max_num_ctx.min(new_max.max(1024));
        self.compaction_trigger = self
            .compaction_trigger
            .min(((u64::from(self.max_num_ctx) * 3) / 4) as u32);
    }
}

/// Estimate tokens across `messages` at `chars_per_token`, plus a small per-message overhead.
#[must_use]
pub fn estimate_tokens_at(messages: &[ChatMessage], chars_per_token: f64) -> u32 {
    let total_chars: usize = messages.iter().map(message_char_len).sum();
    let raw = ((total_chars as f64) / chars_per_token).ceil() as u32;
    let msg_overhead = (messages.len() as u32).saturating_mul(6);
    raw.saturating_add(msg_overhead)
}

fn message_char_len(m: &ChatMessage) -> usize {
    let tc_chars: usize = m
        .tool_calls
        .iter()
        .map(|tc| tc.name.len() + tc.arguments.len())
        .sum();
    m.content.len() + m.reasoning_content.as_deref().map_or(0, str::len) + tc_chars
}

/// Header of the carried-forward task section inside a compacted summary message.
const TASK_HEADER: &str = "[Current Task]\n";
/// Header prefix of the summary section inside a compacted summary message.
const HISTORY_HEADER: &str = "[Compacted Earlier History";
/// Upper bound on the task text carried verbatim through compaction.
const MAX_CARRIED_TASK_BYTES: usize = 6 * 1024;

/// Partition messages into `(pinned_system, compactable_middle, preserved_tail)` slices.
///
/// Always keeps `messages[0]` intact and keeps at least `keep_recent` trailing messages raw.
/// The cut moves earlier past any leading `tool` results, so a tool result is never separated
/// from the assistant `tool_calls` it answers (strict chat templates reject orphans).
#[must_use]
pub fn split_for_compaction(
    messages: &[ChatMessage],
    keep_recent: usize,
) -> Option<(&ChatMessage, &[ChatMessage], &[ChatMessage])> {
    if messages.len() <= keep_recent.saturating_add(2) {
        return None;
    }
    let mut split_idx = messages.len().saturating_sub(keep_recent);
    while split_idx > 1 && messages[split_idx].role == "tool" {
        split_idx -= 1;
    }
    if split_idx <= 1 {
        return None;
    }
    Some((
        &messages[0],
        &messages[1..split_idx],
        &messages[split_idx..],
    ))
}

/// Find the task the agent is working on inside the compactable range: the latest plain user
/// prompt, or the task carried by an earlier compaction summary.
fn carried_task(middle: &[ChatMessage]) -> Option<&str> {
    middle.iter().rev().find_map(|m| {
        if m.role != "user" {
            return None;
        }
        if let Some(rest) = m.content.strip_prefix(TASK_HEADER) {
            return Some(
                rest.split("\n\n[Compacted Earlier History")
                    .next()
                    .unwrap_or(rest),
            );
        }
        is_plain_prompt(m).then_some(m.content.as_str())
    })
}

/// A user-written prompt, as opposed to an injected assistant note or a compaction summary.
fn is_plain_prompt(m: &ChatMessage) -> bool {
    m.role == "user"
        && !m.content.starts_with(HISTORY_HEADER)
        && !m.content.starts_with(TASK_HEADER)
        && !m.content.starts_with("[assistant]")
        // Tool results fed back as text (`on_response` text mode) are not prompts.
        && !m.content.starts_with("<tool_response")
}

/// Apply a produced compaction summary back onto `messages`, returning count of dropped messages.
///
/// The original task prompt is carried forward verbatim (capped) so the model never loses
/// sight of what it was asked to do.
pub fn apply_compaction(
    messages: &mut Vec<ChatMessage>,
    summary_text: &str,
    keep_recent: usize,
) -> usize {
    let Some((system_msg, middle, tail)) = split_for_compaction(messages, keep_recent) else {
        return 0;
    };
    let dropped = middle.len();
    // Only carry the task when the kept tail no longer contains the user's prompt.
    let task_in_tail = tail.iter().any(is_plain_prompt);
    let task_section = (!task_in_tail)
        .then(|| carried_task(middle))
        .flatten()
        .map(|task| {
            let task = task.trim();
            let mut end = task.len().min(MAX_CARRIED_TASK_BYTES);
            while !task.is_char_boundary(end) {
                end -= 1;
            }
            format!("{TASK_HEADER}{}\n\n", &task[..end])
        })
        .unwrap_or_default();
    let mut compacted = Vec::with_capacity(2 + tail.len());
    compacted.push(system_msg.clone());
    compacted.push(ChatMessage::user(format!(
        "{task_section}{HISTORY_HEADER} ({dropped} messages)]\n{}",
        summary_text.trim()
    )));
    compacted.extend_from_slice(tail);
    *messages = compacted;
    dropped
}

/// Build a zero-LLM structured digest of older turns: files edited and read, commands with
/// exit codes, open problems, earlier requests and the agent's latest notes. An earlier
/// compaction summary inside `middle` is merged rather than repeated (see
/// [`super::digest::WorkDigest`]).
#[must_use]
pub fn deterministic_digest(middle: &[ChatMessage]) -> String {
    work_digest(middle).render()
}

/// The structured digest of `middle`, for callers that add notes before rendering.
#[must_use]
pub fn work_digest(middle: &[ChatMessage]) -> super::digest::WorkDigest {
    super::digest::WorkDigest::from_messages(middle, summary_body, is_plain_prompt)
}

/// The summary text of an earlier compaction message (after its header line).
fn summary_body(m: &ChatMessage) -> Option<&str> {
    if m.role != "user" {
        return None;
    }
    let pos = m.content.find(HISTORY_HEADER)?;
    let after = &m.content[pos..];
    Some(after.split_once('\n').map_or("", |(_, body)| body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_long_tool_output_with_head_tail_and_omission_count() {
        let lines: Vec<String> = (1..=200).map(|i| format!("log line {i}")).collect();
        let raw = lines.join("\n");
        let (sliced, truncated) = truncate_tool_output(&raw, 25, 40, 8192);
        assert!(truncated);
        assert!(sliced.contains("log line 1\n"));
        assert!(sliced.contains("log line 25\n"));
        assert!(sliced.contains("135 lines"));
        assert!(sliced.contains("log line 161\n"));
        assert!(sliced.ends_with("log line 200"));
    }

    #[test]
    fn fit_to_window_shrinks_oversized_user_prompt_and_keeps_system() {
        let big: String = (1..=600)
            .map(|i| format!("snippet line {i} with some padding text\n"))
            .collect();
        let mut msgs = vec![
            ChatMessage::system("SYS"),
            ChatMessage::user(format!("explain this\n{big}")),
        ];
        let b = ContextBudgeter::new(4096, None);
        assert!(b.estimate_tokens(&msgs) > 4096);
        assert_eq!(b.fit_to_window(&mut msgs), 1);
        assert!(b.estimate_tokens(&msgs) <= 4096 * 5 / 8);
        assert_eq!(msgs[0].content, "SYS");
        assert!(msgs[1].content.starts_with("explain this"));
        assert!(msgs[1].content.contains("omitted"));
        let mut small = vec![ChatMessage::user("hi")];
        assert_eq!(b.fit_to_window(&mut small), 0);
    }

    #[test]
    fn rolling_compaction_preserves_system_prefix_and_recent_turns() {
        let mut msgs = vec![
            ChatMessage::system("IMMUTABLE_PREFIX"),
            ChatMessage::user("turn 1"),
            ChatMessage::assistant("ans 1", None, Vec::new()),
            ChatMessage::user("turn 2"),
            ChatMessage::assistant("ans 2", None, Vec::new()),
            ChatMessage::user("turn 3"),
            ChatMessage::assistant("ans 3", None, Vec::new()),
        ];
        let dropped = apply_compaction(&mut msgs, "- turn 1..2 summary", 3);
        assert_eq!(dropped, 3);
        assert_eq!(msgs[0].content, "IMMUTABLE_PREFIX");
        assert!(msgs[1].content.contains("[Compacted Earlier History"));
        assert_eq!(msgs.last().map(|m| m.content.as_str()), Some("ans 3"));
    }

    fn call(id: &str) -> crate::inference::ToolCall {
        crate::inference::ToolCall {
            id: id.to_string(),
            name: "read_file".to_string(),
            arguments: "{}".to_string(),
        }
    }

    #[test]
    fn compaction_never_orphans_tool_results_and_keeps_task() -> Result<(), String> {
        let task = "fix the parser bug in src/lib.rs\nsecond line of detail";
        let mut msgs = vec![
            ChatMessage::system("SYS"),
            ChatMessage::user(task),
            ChatMessage::assistant("", None, vec![call("a")]),
            ChatMessage::tool("a", "out a"),
            ChatMessage::assistant("", None, vec![call("b"), call("c")]),
            ChatMessage::tool("b", "out b"),
            ChatMessage::tool("c", "out c"),
            ChatMessage::assistant("", None, vec![call("d")]),
            ChatMessage::tool("d", "out d"),
        ];
        // keep_recent = 3 would naively cut between tool "b" and tool "c".
        let dropped = apply_compaction(&mut msgs, "- digest", 3);
        assert!(dropped > 0);
        assert_ne!(
            msgs[2].role, "tool",
            "tail must not start with a tool result"
        );
        for (i, m) in msgs.iter().enumerate() {
            if let Some(id) = &m.tool_call_id {
                assert!(
                    msgs[..i]
                        .iter()
                        .any(|p| p.tool_calls.iter().any(|c| &c.id == id)),
                    "orphaned tool result {id}"
                );
            }
        }
        assert!(msgs[1].content.starts_with(TASK_HEADER));
        assert!(msgs[1].content.contains("second line of detail"));

        // A second compaction keeps carrying the task and the earlier digest lines.
        msgs.push(ChatMessage::assistant("", None, vec![call("e")]));
        msgs.push(ChatMessage::tool("e", "out e"));
        msgs.push(ChatMessage::assistant("", None, vec![call("f")]));
        msgs.push(ChatMessage::tool("f", "out f"));
        let (_, middle, _) = split_for_compaction(&msgs, 2).ok_or("expected a split")?;
        assert!(deterministic_digest(middle).contains("- digest"));
        apply_compaction(&mut msgs, "- digest 2", 2);
        assert!(msgs[1].content.contains("second line of detail"));
        Ok(())
    }
}
