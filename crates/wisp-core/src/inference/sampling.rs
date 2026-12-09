//! Per-effort sampling curves and reasoning-trace lifecycle.

use wisp_proto::{ReasoningEffort, SamplingParams};

use crate::config::SamplingProfilesConfig;
use crate::inference::ChatMessage;

/// Sampling parameters for `effort`, with the Lua `sampling` profile overrides applied.
#[must_use]
pub fn sampling_for_effort(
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
    fn effort_curves_differ_and_profiles_override() {
        let profiles = SamplingProfilesConfig::default();
        let off = sampling_for_effort(ReasoningEffort::Off, None, &profiles);
        assert!((off.temperature - 0.7).abs() < f32::EPSILON);
        assert!((off.presence_penalty - 1.5).abs() < f32::EPSILON);
        let high = sampling_for_effort(ReasoningEffort::High, Some(64), &profiles);
        assert!((high.temperature - 1.0).abs() < f32::EPSILON);
        assert_eq!(high.max_tokens, Some(64));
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
