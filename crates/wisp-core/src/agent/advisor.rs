//! Advisor role: the main (small, fast) model consults a bigger model when it asks or gets stuck.
//!
//! Prefill of a big model on CPU is the expensive part of a consultation, so the advisor
//! conversation is append-only: each consultation adds one user message (the transcript since
//! the previous consultation plus the question) and is sent with `cache_prompt` on a fixed slot,
//! letting `llama-server` reuse the KV cache for everything sent before.

use std::sync::Arc;

use tokio::sync::Semaphore;
use wisp_proto::{ChildLifelinePolicy, InferenceStats, SamplingParams, WorksAs};

use crate::config::{AdvisorConfig, BackendConfig};
use crate::context::budget::{DEFAULT_CHARS_PER_TOKEN, truncate_tool_output};
use crate::error::CoreError;
use crate::inference::{ChatMessage, ChatRequest, InferenceProvider, collect_stream_events};

/// Name of the tool exposed to the main model when `roles.advisor.on` includes `"ask"`.
/// Older name of [`ASK_ASSISTANT_TOOL`], still accepted from models.
pub(super) const ASK_ADVISOR_TOOL: &str = "ask_advisor";

/// Tool a thinker assistant gives main: ask for advice.
pub(super) const ASK_ASSISTANT_TOOL: &str = "ask_assistant";

/// Tool a worker assistant gives main: hand it a task.
pub(super) const DELEGATE_TOOL: &str = "delegate";

const WORKER_SYSTEM_PROMPT: &str = "\
You are a worker model. The main model handed you one task. Do exactly that task with the tools, \
then stop calling tools and reply with a short report: what you changed (files), what you checked, \
and anything left undone. Do not ask questions back.";

const ADVISOR_SYSTEM_PROMPT: &str = "\
You are a senior engineer advising a smaller coding model that is working on a task with tools. \
You see its transcript. Reply with concrete next steps only: what to inspect or change (files, \
functions, lines), what to verify, and what it got wrong, if anything. At most 12 short lines. \
Do not write whole files and do not call tools.";

/// Why the advisor is consulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AdviceTrigger {
    /// The main model called `ask_advisor`.
    Ask,
    /// Repeated verification failures.
    Stuck,
}

impl AdviceTrigger {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Stuck => "stuck",
        }
    }
}

/// Result of one consultation.
pub(super) struct AdviceOutcome {
    /// Advice text handed to the main model.
    pub(super) text: String,
    /// Advisor inference stats, when a call was made and reported them.
    pub(super) stats: Option<InferenceStats>,
    /// `false` when the call budget was already spent and no request was made.
    pub(super) consulted: bool,
}

/// Per-session advisor state.
pub(super) struct Advisor {
    cfg: AdvisorConfig,
    provider: Arc<dyn InferenceProvider>,
    model: String,
    id_slot: Option<i32>,
    num_thread: usize,
    history: Vec<ChatMessage>,
    calls: u32,
    seen: usize,
}

impl Advisor {
    /// Build advisor state. `shares_main_server` avoids pinning a slot the main loop uses.
    pub(super) fn new(
        cfg: AdvisorConfig,
        provider: Arc<dyn InferenceProvider>,
        shares_main_server: bool,
        num_thread: usize,
    ) -> Self {
        let model = cfg
            .backend
            .model
            .clone()
            .unwrap_or_else(|| cfg.model_key.clone());
        Self {
            cfg,
            provider,
            model,
            id_slot: (!shares_main_server).then_some(0),
            num_thread: num_thread.max(1),
            history: Vec::new(),
            calls: 0,
            seen: 0,
        }
    }

    /// Advisor model identifier.
    pub(super) fn model(&self) -> &str {
        &self.model
    }

    /// The retention policy and endpoint when wisp runs this assistant's own server: it is
    /// started at the first call unless `preload` already did (or again if it died since).
    /// Without `after`, the server stays loaded.
    pub(super) fn on_demand(&self) -> Option<(ChildLifelinePolicy, &BackendConfig)> {
        let b = &self.cfg.backend;
        let own_server = self.id_slot.is_some();
        let after = self.cfg.after.unwrap_or(ChildLifelinePolicy::WaitForUser);
        (b.is_wisp_managed() && own_server).then_some((after, b))
    }

    /// Whether a failed call leaves its on-demand server to `after` instead of freeing it.
    pub(super) const fn keep_on_error(&self) -> bool {
        self.cfg.keep_on_error
    }

    /// Current provider (shared handle).
    pub(super) fn provider(&self) -> Arc<dyn InferenceProvider> {
        Arc::clone(&self.provider)
    }

    /// Use `provider` for the next consultations (e.g. one bound to a just-started server).
    pub(super) fn set_provider(&mut self, provider: Arc<dyn InferenceProvider>) {
        self.provider = provider;
    }

    /// Whether the `ask_advisor` tool is exposed.
    pub(super) const fn on_ask(&self) -> bool {
        self.cfg.on_ask
    }

    /// Whether repeated verification failures trigger a consultation (thinkers only).
    /// A thinker that has consultations left (Lua `on_verify_fail` can still force a consult).
    pub(super) fn can_consult(&self) -> bool {
        self.cfg.works_as == WorksAs::Thinker && self.calls < self.cfg.max_calls
    }

    /// `roles.assistant.on` includes `"stuck"` (the built-in trigger).
    pub(super) const fn consults_on_stuck(&self) -> bool {
        self.cfg.on_stuck
    }

    /// `thinker` or `worker`.
    pub(super) const fn works_as(&self) -> WorksAs {
        self.cfg.works_as
    }

    /// Step cap for one delegated task.
    pub(super) const fn max_steps(&self) -> u32 {
        self.cfg.max_steps
    }

    /// Count one delegated task; `false` once the per-run budget (`max_calls`) is used.
    pub(super) fn take_task(&mut self) -> bool {
        if self.calls >= self.cfg.max_calls {
            return false;
        }
        self.calls += 1;
        true
    }

    /// One worker turn on the assistant's model with main's tools (minus the assistant tools).
    pub(super) fn worker_request(
        &self,
        messages: &[ChatMessage],
        tools: Arc<Vec<serde_json::Value>>,
        num_ctx: u32,
    ) -> ChatRequest {
        ChatRequest {
            model: self.model.clone(),
            messages: Arc::new(messages.to_vec()),
            num_ctx,
            num_thread: self.num_thread,
            keep_alive: None,
            id_slot: self.id_slot,
            cache_prompt: true,
            reasoning_effort: Some(self.cfg.reasoning),
            preserve_thinking: true,
            sampling: SamplingParams {
                temperature: 0.2,
                top_p: 0.9,
                ..SamplingParams::default()
            },
            tools,
            tools_raw_json: None,
            tool_choice: None,
            response_format: None,
            grammar: None,
            stop: Vec::new(),
            chat_template_kwargs: std::collections::BTreeMap::new(),
        }
    }

    /// System prompt for a worker: main's (tool rules, project) plus the worker brief.
    pub(super) fn worker_system_prompt(main_system: &str) -> String {
        format!("{main_system}\n\n{WORKER_SYSTEM_PROMPT}")
    }

    /// Append the next consultation turn (append-only so the advisor KV prefix stays valid).
    fn push_consultation(&mut self, transcript: &[ChatMessage], question: &str) {
        if self.history.is_empty() {
            self.history
                .push(ChatMessage::system(ADVISOR_SYSTEM_PROMPT));
        }
        let start = self.seen.min(transcript.len());
        // Same chars-per-token assumption as the main context budget.
        let budget_chars = (f64::from(self.cfg.context_tokens) * DEFAULT_CHARS_PER_TOKEN) as usize;
        let rendered = render_transcript(&transcript[start..], budget_chars);
        self.seen = transcript.len();
        let mut content = String::new();
        if !rendered.is_empty() {
            content.push_str(if start == 0 {
                "Transcript so far:\n"
            } else {
                "Transcript since your last advice:\n"
            });
            content.push_str(&rendered);
            content.push_str("\n\n");
        }
        content.push_str("Question: ");
        content.push_str(question.trim());
        self.history.push(ChatMessage::user(content));
    }

    /// Ask the advisor. Serialized with main-model turns through `inference_semaphore`.
    pub(super) async fn consult(
        &mut self,
        question: &str,
        transcript: &[ChatMessage],
        inference_semaphore: &Semaphore,
    ) -> Result<AdviceOutcome, CoreError> {
        if self.calls >= self.cfg.max_calls {
            return Ok(AdviceOutcome {
                text: format!(
                    "assistant budget used ({0}/{0} calls); continue on your own.",
                    self.cfg.max_calls
                ),
                stats: None,
                consulted: false,
            });
        }
        self.calls += 1;
        let (seen, turns) = (self.seen, self.history.len());
        self.push_consultation(transcript, question);

        let req = ChatRequest {
            model: self.model.clone(),
            messages: Arc::new(self.history.clone()),
            num_ctx: self.cfg.context_tokens.saturating_mul(4).clamp(8192, 32768),
            num_thread: self.num_thread,
            keep_alive: None,
            id_slot: self.id_slot,
            cache_prompt: true,
            reasoning_effort: Some(self.cfg.reasoning),
            preserve_thinking: false,
            sampling: SamplingParams {
                temperature: 0.3,
                top_p: 0.9,
                max_tokens: Some(self.cfg.max_tokens),
                ..SamplingParams::default()
            },
            tools: Arc::new(Vec::new()),
            tools_raw_json: None,
            tool_choice: None,
            response_format: None,
            grammar: None,
            stop: Vec::new(),
            chat_template_kwargs: std::collections::BTreeMap::new(),
        };

        let permit = inference_semaphore
            .acquire()
            .await
            .map_err(|_| CoreError::Internal("inference semaphore closed".to_string()))?;
        let answered = match self.provider.stream_chat(req).await {
            Ok(rx) => collect_stream_events(rx, |_| Ok(())).await,
            Err(e) => Err(e),
        };
        drop(permit);
        let collected = match answered {
            Ok(c) => c,
            Err(e) => {
                // Forget the unanswered question, so the next one sends this part again.
                self.history.truncate(turns);
                self.seen = seen;
                return Err(e);
            }
        };

        let text = collected.text.trim().to_string();
        self.history
            .push(ChatMessage::assistant(text.clone(), None, Vec::new()));
        Ok(AdviceOutcome {
            text: if text.is_empty() {
                "(the assistant returned no advice)".to_string()
            } else {
                text
            },
            stats: collected.stats,
            consulted: true,
        })
    }
}

/// Render chat messages as plain text for the advisor, keeping the newest part within `budget_chars`.
fn render_transcript(msgs: &[ChatMessage], budget_chars: usize) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(msgs.len());
    for m in msgs {
        let line = match m.role.as_str() {
            "system" => continue,
            "tool" => {
                let (body, _) = truncate_tool_output(&m.content, 10, 20, 2048);
                format!("[tool result]\n{body}")
            }
            "assistant" => {
                let mut out = String::new();
                if !m.content.trim().is_empty() {
                    out.push_str("[assistant] ");
                    out.push_str(m.content.trim());
                }
                for tc in &m.tool_calls {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    let (args, _) = truncate_tool_output(&tc.arguments, 5, 5, 600);
                    out.push_str(&format!("[call] {}({args})", tc.name));
                }
                out
            }
            role => format!("[{role}] {}", m.content.trim()),
        };
        if !line.is_empty() {
            parts.push(line);
        }
    }

    // Keep the newest messages that fit; note what was dropped.
    let mut kept: Vec<&str> = Vec::new();
    let mut used = 0usize;
    for p in parts.iter().rev() {
        if used + p.len() + 1 > budget_chars && !kept.is_empty() {
            break;
        }
        used += p.len() + 1;
        kept.push(p);
    }
    let dropped = parts.len() - kept.len();
    kept.reverse();
    let mut out = String::new();
    if dropped > 0 {
        out.push_str(&format!("[... {dropped} earlier messages omitted]\n"));
    }
    out.push_str(&kept.join("\n"));
    if out.len() > budget_chars {
        let mut cut = budget_chars;
        while !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
    }
    out
}

/// JSON schema of the tool main gets for its assistant: `ask_assistant` (thinker) or
/// `delegate` (worker).
pub(super) fn assistant_tool_schema(works_as: WorksAs) -> serde_json::Value {
    match works_as {
        WorksAs::Thinker => ask_assistant_schema(),
        WorksAs::Worker => delegate_schema(),
    }
}

fn delegate_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": DELEGATE_TOOL,
            "description": "Hand a well-defined sub-task to a faster worker model. It uses the same tools (read, edit, run) and replies with a short report. Give it everything it needs: the goal, the files, and how to check the result.",
            "parameters": {
                "type": "object",
                "required": ["task"],
                "properties": {
                    "task": { "type": "string", "description": "What to do, precisely." },
                    "files": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Files the task is about (optional)."
                    }
                }
            }
        }
    })
}

fn ask_assistant_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": ASK_ASSISTANT_TOOL,
            "description": "Ask a bigger, slower model for advice when unsure how to proceed or after repeated failures. It sees your transcript. Use sparingly.",
            "parameters": {
                "type": "object",
                "required": ["question"],
                "properties": {
                    "question": { "type": "string", "description": "What you need help with." }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackendConfig;
    use crate::inference::MockProvider;
    use wisp_proto::{ReasoningEffort, WorksAs};

    fn cfg(max_calls: u32) -> AdvisorConfig {
        AdvisorConfig {
            model_key: "big".to_string(),
            backend: BackendConfig::primary_default(),
            on_ask: true,
            on_stuck: true,
            max_calls,
            max_tokens: 256,
            reasoning: ReasoningEffort::High,
            context_tokens: 4096,
            after: None,
            keep_on_error: false,
            works_as: WorksAs::Thinker,
            max_steps: 8,
        }
    }

    #[test]
    fn a_managed_assistant_on_its_own_server_is_started_on_demand() {
        let policy = |after, preload, file: Option<&str>, shared| {
            let mut c = cfg(1);
            c.after = after;
            c.backend.llama.model = file.map(str::to_string);
            c.backend.llama.auto_start = preload;
            let provider = Arc::new(MockProvider::new(Vec::new(), Vec::new()));
            Advisor::new(c, provider, shared, 1)
                .on_demand()
                .map(|(p, _)| p)
        };
        let gguf = Some("/m/big.gguf");
        let keep = ChildLifelinePolicy::WaitForUser;
        let free = ChildLifelinePolicy::FreeImmediately;
        assert_eq!(policy(None, false, gguf, false), Some(keep));
        assert_eq!(policy(Some(free), false, gguf, false), Some(free));
        assert_eq!(policy(None, true, gguf, false), Some(keep));
        assert_eq!(policy(None, false, gguf, true), None);
        assert_eq!(policy(None, false, None, false), None);
    }

    #[tokio::test]
    async fn consultations_are_append_only_and_budgeted() -> Result<(), Box<dyn std::error::Error>>
    {
        let provider = Arc::new(MockProvider::sample(vec![
            "check foo.rs".to_string(),
            "run cargo test".to_string(),
        ]));
        let mut adv = Advisor::new(cfg(2), provider, false, 4);
        let sem = Semaphore::new(1);
        let mut transcript = vec![
            ChatMessage::system("main system"),
            ChatMessage::user("fix the bug"),
        ];

        let first = adv.consult("where is it?", &transcript, &sem).await?;
        assert!(first.consulted);
        assert!(!first.text.is_empty());
        let after_first = adv.history.clone();
        assert_eq!(after_first.len(), 3);
        assert!(after_first[1].content.contains("[user] fix the bug"));
        assert!(!after_first[1].content.contains("main system"));

        transcript.push(ChatMessage::assistant("I edited foo.rs", None, Vec::new()));
        let second = adv.consult("still failing", &transcript, &sem).await?;
        assert!(second.consulted);
        // The second request starts with exactly the messages of the first exchange.
        assert_eq!(&adv.history[..3], after_first.as_slice());
        assert!(adv.history[3].content.contains("since your last advice"));
        assert!(adv.history[3].content.contains("I edited foo.rs"));
        assert!(!adv.history[3].content.contains("fix the bug"));

        let third = adv.consult("again?", &transcript, &sem).await?;
        assert!(!third.consulted);
        assert!(third.text.contains("budget used"));
        assert!(!adv.can_consult());
        Ok(())
    }

    #[test]
    fn transcript_rendering_keeps_newest_within_budget() {
        let msgs: Vec<ChatMessage> = (0..50)
            .map(|i| ChatMessage::user(format!("message number {i} {}", "x".repeat(80))))
            .collect();
        let out = render_transcript(&msgs, 1000);
        assert!(out.len() <= 1000);
        assert!(out.contains("message number 49"));
        assert!(!out.contains("message number 0 "));
        assert!(out.starts_with("[... "));
    }
}
