//! Context token budgeting, rolling history compaction, and head+tail tool-output truncation.

use wisp_config::{AgentPolicyConfig, ToolOutputLimits};
use wisp_inference::ChatMessage;
use wisp_proto::MessageOrigin;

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

/// Floor of the tool result limits: enough for a useful error or a short file range.
const MIN_TOOL_BYTES: usize = 2 * 1024;

/// Byte cap for one tool result in a `max_num_ctx` window, so that a single result cannot eat
/// half of a small one.
#[must_use]
pub fn tool_output_cap_for(max_num_ctx: u32, limits: ToolOutputLimits) -> usize {
    share_of_window(max_num_ctx, limits.max_pct, limits.max_kib)
}

/// Byte cap for one `read_file` result.
#[must_use]
pub fn read_cap_for(max_num_ctx: u32, limits: ToolOutputLimits) -> usize {
    share_of_window(max_num_ctx, limits.max_pct, limits.read_max_kib)
}

fn share_of_window(max_num_ctx: u32, pct: f64, max_kib: usize) -> usize {
    let tokens = f64::from(max_num_ctx) * pct / 100.0;
    let bytes = (tokens * DEFAULT_CHARS_PER_TOKEN) as usize;
    bytes.min(max_kib * 1024).max(MIN_TOOL_BYTES)
}

/// `pct` percent of `tokens`.
fn percent_of(tokens: u32, pct: u32) -> u32 {
    u32::try_from(u64::from(tokens) * u64::from(pct) / 100).unwrap_or(u32::MAX)
}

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
        // Few but long lines: cut by bytes. The end gets more, since errors come last.
        let banner = format!("\n[... cut to fit; {} total bytes ...]\n", raw.len());
        let budget = max_bytes.saturating_sub(banner.len());
        if budget == 0 {
            let start = ceil_char_boundary(raw, raw.len().saturating_sub(max_bytes));
            return (raw[start..].to_string(), true);
        }
        let head = &raw[..floor_char_boundary(raw, budget / 3)];
        let tail = &raw[ceil_char_boundary(raw, raw.len().saturating_sub(budget - head.len()))..];
        return (format!("{head}{banner}{tail}"), true);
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
    trigger_pct: u32,
    output: ToolOutputLimits,
    chars_per_token: f64,
    last_reported_prompt_tokens: u32,
    /// Characters sent with every request outside `messages` (the tool schemas).
    fixed_overhead_chars: usize,
}

impl ContextBudgeter {
    /// Build a budgeter for a `max_num_ctx` window from the compaction trigger in `policy` and
    /// the tool result limits.
    #[must_use]
    pub fn new(max_num_ctx: u32, policy: &AgentPolicyConfig, output: ToolOutputLimits) -> Self {
        let trigger_pct = policy.compaction_trigger_pct;
        let compaction_trigger = policy
            .compaction_trigger_tokens
            .unwrap_or_else(|| percent_of(max_num_ctx, trigger_pct).max(512))
            .min(max_num_ctx.saturating_sub(256).max(256));
        Self {
            max_num_ctx,
            compaction_trigger,
            trigger_pct,
            output,
            chars_per_token: DEFAULT_CHARS_PER_TOKEN,
            last_reported_prompt_tokens: 0,
            fixed_overhead_chars: 0,
        }
    }

    /// Count `chars` sent with every request besides the messages (the serialized tool
    /// schemas), so estimates and calibration cover the whole prompt.
    #[must_use]
    pub const fn with_fixed_overhead(mut self, chars: usize) -> Self {
        self.fixed_overhead_chars = chars;
        self
    }

    /// Update token calibration using the whole prompt size reported by the backend
    /// (evaluated plus cached tokens; see `InferenceStats::total_prompt_tokens`).
    pub fn record_backend_usage(&mut self, prompt_tokens: u32, messages: &[ChatMessage]) {
        if prompt_tokens == 0 {
            return;
        }
        self.last_reported_prompt_tokens = prompt_tokens;
        let total_chars = messages
            .iter()
            .map(message_char_len)
            .sum::<usize>()
            .saturating_add(self.fixed_overhead_chars);
        if total_chars > 200 {
            let ratio = (total_chars as f64) / f64::from(prompt_tokens);
            self.chars_per_token = ratio.clamp(1.0, 5.5);
        }
    }

    /// Estimate total prompt tokens (`messages` plus the fixed overhead) using the
    /// calibrated characters-per-token ratio.
    #[must_use]
    pub fn estimate_tokens(&self, messages: &[ChatMessage]) -> u32 {
        let fixed = ((self.fixed_overhead_chars as f64) / self.chars_per_token).ceil() as u32;
        estimate_tokens_at(messages, self.chars_per_token).saturating_add(fixed)
    }

    /// Return `true` when estimated context crosses the compaction threshold.
    #[must_use]
    pub fn should_compact(&self, messages: &[ChatMessage]) -> bool {
        messages.len() > 5 && self.estimate_tokens(messages) >= self.compaction_trigger
    }

    /// Shrink the largest non-system messages (head + tail kept) until the estimate fits
    /// `7/8` of the context window (never below the compaction trigger), leaving room for
    /// the reply.
    ///
    /// A last resort for one oversized item: it must not fire while compaction still could,
    /// since cutting a message drops content the model may need and invalidates the KV cache
    /// from that message on. Returns how many messages were shrunk.
    pub fn fit_to_window(&self, messages: &mut [ChatMessage]) -> usize {
        let target = self.fit_target();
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

    /// Estimate ceiling enforced by [`Self::fit_to_window`]: `7/8` of the window, or the
    /// compaction trigger when that is higher.
    fn fit_target(&self) -> u32 {
        let seven_eighths = ((u64::from(self.max_num_ctx) * 7) / 8) as u32;
        seven_eighths.max(self.compaction_trigger)
    }

    /// Hard per-item byte cap for one tool result or diagnostics block.
    #[must_use]
    pub fn tool_output_cap(&self) -> usize {
        tool_output_cap_for(self.max_num_ctx, self.output)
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
            .min(percent_of(self.max_num_ctx, self.trigger_pct));
    }
}

/// The server's real context size from a llama-server "prompt exceeds context" error
/// (`exceed_context_size_error` … `"n_ctx":4096`), so the session can shrink to it and retry.
#[must_use]
pub fn parse_ctx_overflow(msg: &str) -> Option<u32> {
    if !msg.contains("exceed_context_size_error")
        && !msg.contains("exceeds the available context size")
    {
        return None;
    }
    let rest = &msg[msg.find("\"n_ctx\"")? + "\"n_ctx\"".len()..];
    let digits: String = rest
        .trim_start_matches([':', ' '])
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok().filter(|n| *n > 0)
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
/// Sent after an answer that hit the token limit.
pub const CONTINUE_PROMPT: &str = "[wisp] Your last reply was cut off at the token limit. Continue \
where it stopped, with less thinking: make the next tool call, or finish the answer.";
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
        if m.origin == MessageOrigin::Summary
            && let Some(rest) = m.content.strip_prefix(TASK_HEADER)
        {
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
    m.role == "user" && m.origin.is_plain()
}

/// The origin of a `user` message from a chat that was saved without one, told by the texts wisp
/// wrote at that time.
#[must_use]
pub fn origin_of_older_text(content: &str) -> MessageOrigin {
    if content.starts_with(HISTORY_HEADER) || content.starts_with(TASK_HEADER) {
        MessageOrigin::Summary
    } else if content.starts_with("[assistant]") || content == CONTINUE_PROMPT {
        MessageOrigin::Note
    } else if content.starts_with("<tool_response") {
        MessageOrigin::ToolResults
    } else {
        MessageOrigin::Plain
    }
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
    compacted.push(
        ChatMessage::user(format!(
            "{task_section}{HISTORY_HEADER} ({dropped} messages)]\n{}",
            summary_text.trim()
        ))
        .with_origin(MessageOrigin::Summary),
    );
    compacted.extend_from_slice(tail);
    *messages = compacted;
    dropped
}

/// Build a zero-LLM structured digest of older turns: files edited and read, commands with
/// exit codes, open problems, earlier requests and the agent's latest notes. An earlier
/// compaction summary inside `middle` is merged rather than repeated (see
/// [`super::digest::WorkDigest`]).
///
/// Returned unrendered, so callers can add notes first.
#[must_use]
pub fn work_digest(middle: &[ChatMessage]) -> super::digest::WorkDigest {
    super::digest::WorkDigest::from_messages(middle, summary_body, is_plain_prompt)
}

/// The summary text of an earlier compaction message (after its header line).
fn summary_body(m: &ChatMessage) -> Option<&str> {
    if m.origin != MessageOrigin::Summary {
        return None;
    }
    let pos = m.content.find(HISTORY_HEADER)?;
    let after = &m.content[pos..];
    Some(after.split_once('\n').map_or("", |(_, body)| body))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budgeter(max_num_ctx: u32) -> ContextBudgeter {
        ContextBudgeter::new(
            max_num_ctx,
            &AgentPolicyConfig::default(),
            ToolOutputLimits::default(),
        )
    }

    #[test]
    fn parses_llama_server_ctx_overflow() {
        let msg = r#"inference error: backend returned HTTP 400: {"error":{"code":400,"message":"request (4695 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":4695,"n_ctx":4096}}"#;
        assert_eq!(parse_ctx_overflow(msg), Some(4096));
        assert_eq!(
            parse_ctx_overflow(r#"backend returned HTTP 400: {"n_ctx":4096}"#),
            None,
            "only an overflow error counts"
        );
        assert_eq!(parse_ctx_overflow("exceed_context_size_error"), None);
    }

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
    fn few_long_lines_keep_their_start_and_the_final_error() {
        let mut raw: String = (0..60)
            .map(|i| format!("{i} {}\n", "é".repeat(200)))
            .collect();
        raw.push_str("error: the build failed");
        for max in [0, 10, 100, 101, 102, 4096] {
            let (cut, truncated) = truncate_tool_output(&raw, 25, 40, max);
            assert!(truncated && cut.len() <= max, "{max}: {}", cut.len());
            if max >= 100 {
                assert!(cut.starts_with("0 é"), "{cut}");
                assert!(cut.ends_with("error: the build failed"), "{cut}");
                assert!(cut.len() + 4 >= max, "uses the whole limit");
            }
        }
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
        let b = budgeter(4096);
        assert!(b.estimate_tokens(&msgs) > 4096);
        assert_eq!(b.fit_to_window(&mut msgs), 1);
        assert!(b.estimate_tokens(&msgs) <= 4096 * 7 / 8);
        assert_eq!(msgs[0].content, "SYS");
        assert!(msgs[1].content.starts_with("explain this"));
        assert!(msgs[1].content.contains("omitted"));
        let mut small = vec![ChatMessage::user("hi")];
        assert_eq!(b.fit_to_window(&mut small), 0);
    }

    #[test]
    fn fit_to_window_never_cuts_below_the_compaction_trigger() {
        // ~2800 estimated tokens in a 4096 window: under the 3/4 trigger, so compaction
        // would not run and nothing may be cut either.
        let body: String = "x".repeat(10_000);
        let mut msgs = vec![
            ChatMessage::system("SYS"),
            ChatMessage::user("task"),
            ChatMessage::tool("a", body.clone()),
        ];
        let b = budgeter(4096);
        let est = b.estimate_tokens(&msgs);
        assert!(est > 4096 * 5 / 8 && est < 4096 * 3 / 4, "est = {est}");
        assert!(!b.should_compact(&msgs));
        assert_eq!(b.fit_to_window(&mut msgs), 0);
        assert_eq!(msgs[2].content, body);
    }

    #[test]
    fn calibration_and_estimates_include_fixed_overhead() {
        let msgs = vec![
            ChatMessage::system("S"),
            ChatMessage::user("x".repeat(3600)),
        ];
        let plain = budgeter(8192);
        let with = budgeter(8192).with_fixed_overhead(3600);
        let extra = with.estimate_tokens(&msgs) - plain.estimate_tokens(&msgs);
        assert!((1000..=1001).contains(&extra), "extra = {extra}");
        // 7200 chars over 2000 reported tokens = 3.6 chars/token, not 1.8 (clamped).
        let mut cal = budgeter(8192).with_fixed_overhead(3600);
        cal.record_backend_usage(2000, &msgs);
        assert!((cal.chars_per_token - 3.6).abs() < 0.01);
    }

    #[test]
    fn dense_text_is_shrunk_to_what_the_server_counted() {
        // Digits and hex: 1.5 characters per token.
        let mut msgs = vec![
            ChatMessage::system("S"),
            ChatMessage::user("7".repeat(9000)),
        ];
        let mut b = budgeter(4096);
        b.record_backend_usage(6000, &msgs);
        assert!(b.estimate_tokens(&msgs) >= 6000);
        b.fit_to_window(&mut msgs);
        let real_tokens = msgs[1].content.len() * 2 / 3;
        assert!(real_tokens <= 4096 * 7 / 8, "{real_tokens}");
    }

    #[test]
    fn tool_output_cap_scales_with_the_window() {
        let limits = ToolOutputLimits::default();
        assert_eq!(tool_output_cap_for(2048, limits), MIN_TOOL_BYTES);
        assert_eq!(tool_output_cap_for(8192, limits), 3686);
        assert_eq!(tool_output_cap_for(65_536, limits), DEFAULT_MAX_TOOL_BYTES);
        assert_eq!(read_cap_for(65_536, limits), 29_491);
        let bigger = ToolOutputLimits {
            max_pct: 25.0,
            max_kib: 64,
            ..limits
        };
        assert_eq!(tool_output_cap_for(8192, bigger), 7372);
    }

    #[test]
    fn compaction_trigger_follows_the_share_unless_tokens_are_set() {
        let mut policy = AgentPolicyConfig::default();
        let trigger = |p: &AgentPolicyConfig| {
            ContextBudgeter::new(8192, p, ToolOutputLimits::default()).compaction_trigger
        };
        assert_eq!(trigger(&policy), 6144);
        policy.compaction_trigger_pct = 50;
        assert_eq!(trigger(&policy), 4096);
        let mut shrunk = ContextBudgeter::new(8192, &policy, ToolOutputLimits::default());
        shrunk.clamp_max_ctx(4096);
        assert_eq!(shrunk.compaction_trigger, 2048);
        policy.compaction_trigger_tokens = Some(3000);
        assert_eq!(trigger(&policy), 3000);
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

    fn call(id: &str) -> wisp_inference::ToolCall {
        wisp_inference::ToolCall {
            id: id.to_string(),
            name: "read_file".to_string(),
            arguments: "{}".to_string(),
        }
    }

    #[test]
    fn the_task_is_told_by_origin_not_by_text() {
        let results = |text: &str| ChatMessage::user(text).with_origin(MessageOrigin::ToolResults);
        // A prompt may look like something wisp writes, and results may look like anything.
        let task = "[assistant] in a prompt is just text";
        let mut msgs = vec![
            ChatMessage::system("S"),
            ChatMessage::user(task),
            ChatMessage::assistant("call", None, Vec::new()),
            results("RESULT write_file: ok"),
            ChatMessage::assistant("call", None, Vec::new()),
            results("RESULT run_command: ok"),
        ];
        let digest = work_digest(&msgs[1..]).render();
        assert!(digest.contains(task), "{digest}");
        assert!(!digest.contains("RESULT"), "{digest}");
        for _ in 0..2 {
            apply_compaction(&mut msgs, "- digest", 2);
            assert!(
                msgs[1]
                    .content
                    .starts_with(&format!("{TASK_HEADER}{task}\n")),
                "{}",
                msgs[1].content
            );
            assert_eq!(msgs[1].origin, MessageOrigin::Summary);
            msgs.push(ChatMessage::assistant("call", None, Vec::new()));
            msgs.push(results("RESULT read_file: ok"));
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
        assert!(work_digest(middle).render().contains("- digest"));
        apply_compaction(&mut msgs, "- digest 2", 2);
        assert!(msgs[1].content.contains("second line of detail"));
        Ok(())
    }
}
