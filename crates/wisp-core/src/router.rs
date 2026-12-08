//! Dynamic `reasoning_effort`, paired sampling router, and thinking-lifecycle management.

use wisp_proto::{ReasoningEffort, SamplingParams};

use crate::config::SamplingProfilesConfig;

use crate::inference::ChatMessage;

/// Output of pre-flight turn classification.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    /// Selected reasoning effort level.
    pub effort: ReasoningEffort,
    /// Calibrated sampling parameters paired with `effort`.
    pub sampling: SamplingParams,
    /// Whether this request is eligible for delegation to a `0.5B-1B` `Fast` sidecar.
    pub delegate_fast: bool,
    /// Whether heuristic confidence was low and fast-model triage may refine it.
    pub ambiguous: bool,
    /// Short human-readable rationale for telemetry and logs.
    pub reason: String,
}

/// Fast zero-LLM pre-flight router pairing `reasoning_effort` with calibrated sampling curves.
#[derive(Debug, Default, Clone, Copy)]
pub struct TurnRouter;

impl TurnRouter {
    /// Classify a prompt + optional context into a [`RouteDecision`].
    #[must_use]
    pub fn route(
        prompt: &str,
        stdin_ctx: Option<&str>,
        has_lsp_diagnostics: bool,
        repair_attempt: u32,
        override_effort: Option<ReasoningEffort>,
    ) -> RouteDecision {
        if let Some(forced) = override_effort {
            let delegate_fast = forced == ReasoningEffort::Off && !has_lsp_diagnostics;
            return RouteDecision {
                effort: forced,
                sampling: sampling_for_effort(forced, None),
                delegate_fast,
                ambiguous: false,
                reason: format!("explicit reasoning override={forced}"),
            };
        }

        let lower = prompt.to_ascii_lowercase();
        let word_count = prompt.split_whitespace().count();
        let stdin_len = stdin_ctx.map_or(0, str::len);

        if repair_attempt >= 2 {
            return RouteDecision {
                effort: ReasoningEffort::High,
                sampling: sampling_for_effort(ReasoningEffort::High, None),
                delegate_fast: false,
                ambiguous: false,
                reason: "escalated to high reasoning after repeated verification failures"
                    .to_string(),
            };
        }

        let high_cues = [
            "architecture",
            "architect",
            "refactor",
            "multi-file",
            "multifile",
            "across files",
            "race condition",
            "deadlock",
            "memory leak",
            "unsafe",
            "root cause",
            "design ",
            "migrate",
            "concurrency",
        ];
        if high_cues.iter().any(|c| lower.contains(c)) || stdin_len > 6000 {
            return RouteDecision {
                effort: ReasoningEffort::High,
                sampling: sampling_for_effort(ReasoningEffort::High, None),
                delegate_fast: false,
                ambiguous: false,
                reason: "complex architecture/multi-file/large-diff cue".to_string(),
            };
        }

        let low_cues = [
            "debug",
            "fix ",
            "error",
            "panic",
            "failing",
            "test",
            "bug",
            "implement",
            "add ",
            "why does",
            "optimize",
        ];
        if repair_attempt == 1
            || has_lsp_diagnostics
            || low_cues.iter().any(|c| lower.contains(c))
            || stdin_len > 1800
            || word_count > 35
        {
            let ambiguous = !has_lsp_diagnostics && repair_attempt == 0 && word_count <= 22;
            return RouteDecision {
                effort: ReasoningEffort::Low,
                sampling: sampling_for_effort(ReasoningEffort::Low, None),
                delegate_fast: false,
                ambiguous,
                reason: if has_lsp_diagnostics {
                    "active LSP diagnostics detected".to_string()
                } else {
                    "moderate coding/debugging cue".to_string()
                },
            };
        }

        let fast_leaf_cues = [
            "commit message",
            "format",
            "rename",
            "docstring",
            "comment",
            "explain",
            "what is",
            "what does",
            "command",
            "shell",
            "summarize",
            "typo",
        ];
        let is_clear_leaf = fast_leaf_cues.iter().any(|c| lower.contains(c)) || word_count <= 14;
        RouteDecision {
            effort: ReasoningEffort::Off,
            sampling: sampling_for_effort(ReasoningEffort::Off, Some(1024)),
            delegate_fast: is_clear_leaf,
            ambiguous: !is_clear_leaf,
            reason: "simple Q&A / formatting / small edit (thinking skipped)".to_string(),
        }
    }
}

/// Return calibrated sampling parameters paired with a [`ReasoningEffort`] mode.
#[must_use]
pub fn sampling_for_effort(effort: ReasoningEffort, max_tokens: Option<u32>) -> SamplingParams {
    sampling_for_effort_with_config(effort, max_tokens, &SamplingProfilesConfig::default())
}

/// Return calibrated sampling parameters applying configured Lua [`SamplingProfilesConfig`] overrides.
#[must_use]
pub fn sampling_for_effort_with_config(
    effort: ReasoningEffort,
    max_tokens: Option<u32>,
    profiles: &SamplingProfilesConfig,
) -> SamplingParams {
    let base = match effort {
        ReasoningEffort::Off => SamplingParams {
            temperature: 0.7,
            top_p: 0.80,
            top_k: 20,
            presence_penalty: 1.5,
            min_p: None,
            repeat_penalty: None,
            max_tokens,
        },
        ReasoningEffort::Low | ReasoningEffort::High => SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            min_p: None,
            repeat_penalty: None,
            max_tokens,
        },
    };
    profiles.apply(effort, base)
}

/// Strip `reasoning_content` from committed assistant history once a final answer is delivered.
///
/// Inside an active multi-step tool loop, reasoning traces stay attached (`preserve_thinking: true`)
/// so the model does not re-derive its plan after every tool result. Once the final answer lands,
/// stripping old reasoning saves context budget for subsequent user turns.
pub fn strip_reasoning_from_history(messages: &mut [ChatMessage]) -> usize {
    let mut stripped = 0usize;
    for msg in messages {
        if msg.role == "assistant" && msg.reasoning_content.take().is_some() {
            stripped += 1;
        }
    }
    stripped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_simple_tasks_off_and_complex_tasks_to_thinking_curves() {
        let simple = TurnRouter::route("Write a concise commit message", None, false, 0, None);
        assert_eq!(simple.effort, ReasoningEffort::Off);
        assert!(simple.delegate_fast);
        assert!((simple.sampling.temperature - 0.7).abs() < f32::EPSILON);
        assert!((simple.sampling.top_p - 0.80).abs() < f32::EPSILON);
        assert!((simple.sampling.presence_penalty - 1.5).abs() < f32::EPSILON);

        let complex = TurnRouter::route(
            "Refactor the concurrency architecture to fix the race condition across files",
            None,
            true,
            0,
            None,
        );
        assert_eq!(complex.effort, ReasoningEffort::High);
        assert!(!complex.delegate_fast);
        assert!((complex.sampling.temperature - 1.0).abs() < f32::EPSILON);
        assert!((complex.sampling.top_p - 0.95).abs() < f32::EPSILON);
        assert!((complex.sampling.presence_penalty - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn strips_reasoning_content_after_turn_completes() {
        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("fix bug"),
            ChatMessage::assistant("calling tool", Some("deep thought".to_string()), Vec::new()),
            ChatMessage::assistant("done", Some("more thought".to_string()), Vec::new()),
        ];
        let count = strip_reasoning_from_history(&mut msgs);
        assert_eq!(count, 2);
        assert!(msgs.iter().all(|m| m.reasoning_content.is_none()));
    }
}
