//! Assistant role: a second model next to main, as a thinker (main asks it for advice) or a
//! worker (main hands it a task). Both kinds share one call path, driven by [`AssistantTask`].
//!
//! Prefill of a big model on CPU is the expensive part of a thinker call, so the thinker
//! conversation is append-only: each call adds one user message (the transcript since the
//! previous call plus the question) and is sent with `cache_prompt` on a fixed slot, letting
//! `llama-server` reuse the KV cache for everything sent before.

use std::sync::Arc;

use wisp_proto::{ChildLifelinePolicy, InferenceStats, SamplingParams, WorksAs};

use super::step::{index_after_compaction, reclaim_history};
use crate::config::{AssistantConfig, BackendConfig};
use crate::context::budget::{DEFAULT_CHARS_PER_TOKEN, truncate_tool_output};
use crate::error::CoreError;
use crate::gates::{Gate, GatePermit};
use crate::inference::{ChatMessage, ChatRequest, InferenceProvider, collect_stream_events};

/// Tool a thinker assistant gives main: ask for advice.
pub(super) const ASK_ASSISTANT_TOOL: &str = "ask_assistant";

/// Tool a worker assistant gives main: hand it a task.
pub(super) const DELEGATE_TOOL: &str = "delegate";

const WORKER_SYSTEM_PROMPT: &str = "\
You are a worker model. The main model handed you one task. Do exactly that task with the tools, \
then stop calling tools and reply with a short report: what you changed (files), what you checked, \
and anything left undone. Do not ask questions back.";

const THINKER_SYSTEM_PROMPT: &str = "\
You are a senior engineer advising a smaller coding model that is working on a task with tools. \
You see its transcript. Reply with concrete next steps only: what to inspect or change (files, \
functions, lines), what to verify, and what it got wrong, if anything. At most 12 short lines. \
Do not write whole files and do not call tools.";

/// Why a thinker is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AdviceTrigger {
    /// The main model called `ask_assistant`.
    Ask,
    /// Repeated verification failures.
    Stuck,
}

/// What main wants from the assistant.
#[derive(Debug, Clone, Copy)]
pub(super) enum AssistantTask<'a> {
    /// Thinker: answer a question (main called `ask_assistant`, or verification is stuck).
    Advise {
        /// What main needs help with.
        question: &'a str,
        /// Why the thinker is asked.
        trigger: AdviceTrigger,
    },
    /// Worker: do a task with main's tools, then report back.
    Delegate {
        /// What to do.
        task: &'a str,
        /// Files the task is about.
        files: &'a [String],
    },
}

impl AssistantTask<'_> {
    /// The kind of assistant that can do this task.
    pub(super) const fn works_as(&self) -> WorksAs {
        match self {
            Self::Advise { .. } => WorksAs::Thinker,
            Self::Delegate { .. } => WorksAs::Worker,
        }
    }

    /// Event/hook trigger label: `ask`, `stuck`, or `delegate`.
    pub(super) const fn trigger(&self) -> &'static str {
        match self {
            Self::Advise {
                trigger: AdviceTrigger::Ask,
                ..
            } => "ask",
            Self::Advise {
                trigger: AdviceTrigger::Stuck,
                ..
            } => "stuck",
            Self::Delegate { .. } => "delegate",
        }
    }

    /// The question or task text (recorded in `AssistantDone`).
    pub(super) const fn text(&self) -> &str {
        match self {
            Self::Advise { question, .. } => question,
            Self::Delegate { task, .. } => task,
        }
    }
}

/// What came back from one assistant call.
pub(super) struct AssistantOutcome {
    /// Text handed to main: the advice, the worker's report, or why nothing ran.
    pub(super) text: String,
    /// Files a worker edited (main verifies them as if it had edited them).
    pub(super) edited_files: Vec<String>,
    /// Assistant inference stats, when a call was made and reported them.
    pub(super) stats: Option<InferenceStats>,
    /// `false` when nothing ran (budget spent, or the task does not fit `works_as`).
    pub(super) ran: bool,
}

impl AssistantOutcome {
    /// A call that did not run; `text` tells main why.
    pub(super) fn skipped(text: String) -> Self {
        Self {
            text,
            edited_files: Vec::new(),
            stats: None,
            ran: false,
        }
    }
}

/// Per-session assistant state.
pub(super) struct Assistant {
    cfg: AssistantConfig,
    provider: Arc<dyn InferenceProvider>,
    model: String,
    id_slot: Option<i32>,
    num_thread: Option<usize>,
    /// Local hardware this model's server runs on (`None` = remote, nothing to wait for).
    gate: Option<Gate>,
    /// End an answer that only repeats itself (`agent.stop_repeats`).
    stop_repeats: bool,
    history: Vec<ChatMessage>,
    calls: u32,
    seen: usize,
}

impl Assistant {
    /// Build assistant state. `shares_main_server` avoids pinning a slot the main loop uses;
    /// `gate` is the hardware its server runs on (see `InferenceGates::for_endpoint`).
    pub(super) fn new(
        cfg: AssistantConfig,
        provider: Arc<dyn InferenceProvider>,
        shares_main_server: bool,
        num_thread: Option<usize>,
        gate: Option<Gate>,
        stop_repeats: bool,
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
            num_thread,
            gate,
            stop_repeats,
            history: Vec::new(),
            calls: 0,
            seen: 0,
        }
    }

    /// Assistant model identifier.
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

    /// Use `provider` for the next calls (e.g. one bound to a just-started server).
    pub(super) fn set_provider(&mut self, provider: Arc<dyn InferenceProvider>) {
        self.provider = provider;
    }

    /// Whether main gets the assistant tool (`ask_assistant` or `delegate`).
    pub(super) const fn on_ask(&self) -> bool {
        self.cfg.on_ask
    }

    /// A thinker with calls left (Lua `on_verify_fail` can still force a stuck call).
    pub(super) fn can_advise(&self) -> bool {
        self.cfg.works_as == WorksAs::Thinker && self.calls < self.cfg.max_calls
    }

    /// `roles.assistant.when` includes `"stuck"` (the built-in trigger).
    pub(super) const fn consults_on_stuck(&self) -> bool {
        self.cfg.on_stuck
    }

    /// `thinker` or `worker`.
    pub(super) const fn works_as(&self) -> WorksAs {
        self.cfg.works_as
    }

    /// Step cap for one delegated task.
    pub(super) const fn max_steps(&self) -> Option<u32> {
        self.cfg.max_steps
    }

    /// Count one call against `max_calls`; once the per-run budget is used, `Err` holds the
    /// text to hand main instead.
    pub(super) fn take_call(&mut self) -> Result<(), String> {
        if self.calls >= self.cfg.max_calls {
            return Err(format!(
                "assistant budget used ({0}/{0} calls this run); continue on your own.",
                self.cfg.max_calls
            ));
        }
        self.calls += 1;
        Ok(())
    }

    /// Wait for the hardware this assistant's server runs on (no wait for a remote server).
    pub(super) async fn acquire(gate: Option<&Gate>) -> Option<GatePermit> {
        match gate {
            Some(g) => Some(g.acquire().await),
            None => None,
        }
    }

    /// The hardware it runs on (see [`Assistant::acquire`]).
    pub(super) fn gate(&self) -> Option<Gate> {
        self.gate.clone()
    }

    /// One request on the assistant's model; thinker and worker differ only in the arguments.
    fn request(
        &self,
        messages: Arc<Vec<ChatMessage>>,
        tools: Arc<Vec<serde_json::Value>>,
        num_ctx: u32,
        sampling: SamplingParams,
        preserve_thinking: bool,
    ) -> ChatRequest {
        ChatRequest {
            model: self.model.clone(),
            messages,
            num_ctx,
            num_thread: self.num_thread,
            keep_alive: None,
            id_slot: self.id_slot,
            cache_prompt: true,
            reasoning_effort: Some(self.cfg.reasoning),
            preserve_thinking,
            sampling,
            tools,
            tools_raw_json: None,
            tool_choice: None,
            response_format: None,
            grammar: None,
            stop: Vec::new(),
            chat_template_kwargs: std::collections::BTreeMap::new(),
        }
    }

    /// One worker turn with main's tools (minus the assistant tools). The context size is the
    /// worker server's own `ctx` when set, else main's.
    pub(super) fn worker_request(
        &self,
        messages: Arc<Vec<ChatMessage>>,
        tools: Arc<Vec<serde_json::Value>>,
        main_num_ctx: u32,
    ) -> ChatRequest {
        let num_ctx = self.cfg.backend.llama.ctx_size.unwrap_or(main_num_ctx);
        let sampling = SamplingParams {
            temperature: 0.2,
            top_p: 0.9,
            ..SamplingParams::default()
        };
        self.request(messages, tools, num_ctx, sampling, true)
    }

    /// System prompt for a worker: main's (tool rules, project) plus the worker brief.
    pub(super) fn worker_system_prompt(&self, main_system: &str) -> String {
        format!("{main_system}\n\n{}", self.brief(WORKER_SYSTEM_PROMPT))
    }

    /// What the assistant is told to do: `roles.assistant.system_prompt`, else `built_in`.
    fn brief<'a>(&'a self, built_in: &'a str) -> &'a str {
        self.cfg.system_prompt.as_deref().unwrap_or(built_in)
    }

    /// Main's history was compacted: `dropped` messages after the system prompt became one
    /// summary. Keeps `seen` on the same message, or on the summary when it covers unseen ones.
    pub(super) fn transcript_compacted(&mut self, dropped: usize) {
        self.seen = index_after_compaction(self.seen, dropped);
    }

    /// Append the next thinker turn (append-only so the thinker's KV prefix stays valid).
    fn push_question(&mut self, transcript: &[ChatMessage], question: &str) {
        if self.history.is_empty() {
            let system = ChatMessage::system(self.brief(THINKER_SYSTEM_PROMPT));
            self.history.push(system);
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

    /// Ask the thinker. The caller has already counted the call ([`Assistant::take_call`]).
    pub(super) async fn advise(
        &mut self,
        question: &str,
        transcript: &[ChatMessage],
    ) -> Result<(String, Option<InferenceStats>), CoreError> {
        let (seen, turns) = (self.seen, self.history.len());
        self.push_question(transcript, question);
        let sampling = SamplingParams {
            temperature: 0.3,
            top_p: 0.9,
            max_tokens: Some(self.cfg.max_tokens),
            ..SamplingParams::default()
        };
        // Lend the history to the request; it comes back once the stream is done.
        let history = Arc::new(std::mem::take(&mut self.history));
        let num_ctx = self.cfg.context_tokens.saturating_mul(4).clamp(8192, 32768);
        let req = self.request(
            Arc::clone(&history),
            Arc::new(Vec::new()),
            num_ctx,
            sampling,
            false,
        );

        let gate = self.gate.clone();
        let permit = Self::acquire(gate.as_ref()).await;
        let collected = match self.provider.stream_chat(req).await {
            Ok(rx) => {
                collect_stream_events(rx, self.stop_repeats, |_| Ok::<(), CoreError>(())).await
            }
            Err(e) => Err(e.into()),
        };
        drop(permit);
        self.history = reclaim_history(history);
        let collected = match collected {
            Ok(c) => c,
            Err(e) => {
                // Forget the unanswered question, so the next one sends this part again.
                self.history.truncate(turns);
                self.seen = seen;
                return Err(e);
            }
        };

        let text = collected.answer();
        self.history
            .push(ChatMessage::assistant(text.clone(), None, Vec::new()));
        let text = if text.is_empty() {
            "(the assistant returned no advice)".to_string()
        } else {
            text
        };
        Ok((text, collected.stats))
    }
}

/// Render chat messages as plain text for the thinker, keeping the newest part within `budget_chars`.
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
    use crate::config::{BackendConfig, WispConfig};
    use crate::gates::InferenceGates;
    use crate::inference::MockProvider;
    use wisp_proto::{ReasoningEffort, WorksAs};

    fn cfg(max_calls: u32) -> AssistantConfig {
        AssistantConfig {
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
            max_steps: Some(8),
            system_prompt: None,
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
            Assistant::new(c, provider, shared, Some(1), None, true)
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
        let gate = InferenceGates::default().for_main(&WispConfig::baseline());
        let mut adv = Assistant::new(cfg(2), provider, false, Some(4), Some(gate), true);
        let mut transcript = vec![
            ChatMessage::system("main system"),
            ChatMessage::user("fix the bug"),
        ];

        adv.take_call()?;
        let (first, _) = adv.advise("where is it?", &transcript).await?;
        assert!(!first.is_empty());
        let after_first = adv.history.clone();
        assert_eq!(after_first.len(), 3);
        assert!(after_first[1].content.contains("[user] fix the bug"));
        assert!(!after_first[1].content.contains("main system"));

        transcript.push(ChatMessage::assistant("I edited foo.rs", None, Vec::new()));
        adv.take_call()?;
        adv.advise("still failing", &transcript).await?;
        // The second request starts with exactly the messages of the first exchange.
        assert_eq!(&adv.history[..3], after_first.as_slice());
        assert!(adv.history[3].content.contains("since your last advice"));
        assert!(adv.history[3].content.contains("I edited foo.rs"));
        assert!(!adv.history[3].content.contains("fix the bug"));

        let spent = adv.take_call().err().ok_or("budget should be spent")?;
        assert!(spent.contains("budget used"));
        assert!(!adv.can_advise());
        Ok(())
    }

    #[tokio::test]
    async fn the_thinker_still_sees_new_messages_after_a_compaction()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::context::budget::apply_compaction;
        // (messages added after the first consultation, kept by the compaction, summary is new)
        for (added, keep, summary_is_new) in [(0, 2, false), (4, 2, true)] {
            let provider = Arc::new(MockProvider::sample(vec!["a".into(), "b".into()]));
            let mut adv = Assistant::new(cfg(2), provider, false, Some(1), None, true);
            let note = |i: usize| ChatMessage::assistant(format!("note {i}."), None, Vec::new());
            let mut transcript = vec![ChatMessage::system("main"), ChatMessage::user("fix it")];
            transcript.extend((0..8).map(note));
            adv.advise("first?", &transcript).await?;

            transcript.extend((8..8 + added).map(note));
            let dropped = apply_compaction(&mut transcript, "SUMMARY", keep);
            adv.transcript_compacted(dropped);
            transcript.push(note(99));
            adv.advise("second?", &transcript).await?;

            let asked = &adv.history[3].content;
            assert!(asked.contains("note 99."), "{asked}");
            assert_eq!(asked.contains("SUMMARY"), summary_is_new, "{asked}");
            assert!(!asked.contains("note 7."), "already seen: {asked}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn advice_waits_on_its_own_gate_only() -> Result<(), Box<dyn std::error::Error>> {
        let provider = Arc::new(MockProvider::sample(vec!["a".to_string(), "b".to_string()]));
        let gate = InferenceGates::default().for_main(&WispConfig::baseline());
        let mut adv = Assistant::new(cfg(4), provider, false, Some(4), Some(gate.clone()), true);
        let transcript = vec![ChatMessage::user("fix the bug")];

        // Its cores are busy: the call waits.
        let held = gate.acquire().await;
        let waited = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            adv.advise("where?", &transcript),
        )
        .await;
        assert!(waited.is_err(), "advice must wait for its gate");
        drop(held);
        adv.advise("where?", &transcript).await?;

        // A remote assistant (no gate) never waits on local cores.
        let provider = Arc::new(MockProvider::sample(vec!["c".to_string()]));
        let mut remote = Assistant::new(cfg(4), provider, false, None, None, true);
        let _busy = gate.acquire().await;
        remote.advise("where?", &transcript).await?;
        Ok(())
    }

    #[test]
    fn worker_requests_use_the_worker_server_context() {
        let provider = Arc::new(MockProvider::sample(Vec::new()));
        let mut c = cfg(1);
        c.works_as = WorksAs::Worker;
        let msgs = Arc::new(vec![ChatMessage::user("do it")]);
        let tools = Arc::new(Vec::new());

        let main_ctx = Assistant::new(c.clone(), provider.clone(), false, Some(2), None, true);
        let req = main_ctx.worker_request(Arc::clone(&msgs), Arc::clone(&tools), 16384);
        assert_eq!(req.num_ctx, 16384, "no own ctx: main's");

        c.backend.llama.ctx_size = Some(4096);
        let own_ctx = Assistant::new(c, provider, false, Some(2), None, true);
        let req = own_ctx.worker_request(msgs, tools, 16384);
        assert_eq!(req.num_ctx, 4096);
    }

    #[tokio::test]
    async fn a_configured_system_prompt_replaces_the_built_in_brief()
    -> Result<(), Box<dyn std::error::Error>> {
        let provider = Arc::new(MockProvider::sample(vec!["ok".to_string()]));
        let mut c = cfg(1);
        let built_in = Assistant::new(c.clone(), provider.clone(), false, Some(1), None, true);
        assert_eq!(
            built_in.worker_system_prompt("MAIN"),
            format!("MAIN\n\n{WORKER_SYSTEM_PROMPT}")
        );
        c.system_prompt = Some("MY BRIEF".to_string());
        let mut own = Assistant::new(c, provider.clone(), false, Some(1), None, true);
        assert_eq!(own.worker_system_prompt("MAIN"), "MAIN\n\nMY BRIEF");
        own.advise("where?", &[]).await?;
        assert_eq!(
            provider.recorded_requests()?[0].messages[0].content,
            "MY BRIEF"
        );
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
