//! Inference backend abstractions, local HTTP/UDS transport, and zero-copy stream helpers.

pub mod child_manager;
pub mod error;
mod factory;
mod leftovers;
pub mod llamacpp;
pub mod local_http;
pub mod ollama;
pub mod openai;
pub mod openai_sse;
mod repeats;
pub mod sampling;

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::sync::mpsc;
use wisp_proto::{
    BackendKind, InferenceStats, MessageOrigin, ModelClass, ModelProfile, ReasoningEffort,
    SamplingParams,
};

pub use error::InferenceError;
pub use factory::{build_provider, build_provider_for_backend};
pub use leftovers::stop_leftover_servers;
pub use repeats::REPEAT_NOTICE;
use repeats::Repeats;

/// Maximum buffered line length allowed while parsing streaming HTTP responses (1 MiB).
pub const MAX_STREAM_LINE_BYTES: usize = 1024 * 1024;

/// Structured function/tool call emitted by an inference backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Correlation ID assigned by the backend or synthesized from call index.
    pub id: String,
    /// Tool function name.
    pub name: String,
    /// JSON-encoded arguments string.
    pub arguments: String,
}

/// An id for a tool call the server gave none. Unique across answers, since the history of a run
/// links each result to its call by id.
fn new_call_id() -> String {
    use std::hash::{BuildHasher, Hasher, RandomState};
    format!("call_{:016x}", RandomState::new().build_hasher().finish())
}

/// The server died or dropped the connection: half an answer is not an answer.
fn ended_early() -> InferenceError {
    InferenceError::Backend("the model server's reply ended early".to_string())
}

/// Single chat message passed to an inference backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Role name (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// Message text content.
    pub content: String,
    /// Optional chain-of-thought reasoning trace preserved during multi-step tool loops.
    pub reasoning_content: Option<String>,
    /// Matching `ToolCall::id` when `role == "tool"`.
    pub tool_call_id: Option<String>,
    /// Assistant tool calls requested in this message.
    pub tool_calls: Vec<ToolCall>,
    /// Who a `user` message really comes from. For wisp only: no backend is sent this.
    pub origin: MessageOrigin,
}

impl ChatMessage {
    /// Construct a plain `system` message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            origin: MessageOrigin::Plain,
        }
    }

    /// Construct a plain `user` message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            origin: MessageOrigin::Plain,
        }
    }

    /// Construct an `assistant` message with optional reasoning and tool calls.
    #[must_use]
    pub fn assistant(
        content: impl Into<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            reasoning_content,
            tool_call_id: None,
            tool_calls,
            origin: MessageOrigin::Plain,
        }
    }

    /// Mark a `user` message that is not a prompt by the user.
    #[must_use]
    pub fn with_origin(mut self, origin: MessageOrigin) -> Self {
        self.origin = origin;
        self
    }

    /// Construct a `tool` result message linked to `tool_call_id`.
    #[must_use]
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: content.into(),
            reasoning_content: None,
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: Vec::new(),
            origin: MessageOrigin::Plain,
        }
    }
}

/// Parameters controlling a streaming chat completion request.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    /// Model identifier to invoke.
    pub model: String,
    /// Ordered chat messages (system prefix first for KV-cache reuse), shared with the caller (which takes its history back after the call) to avoid cloning.
    pub messages: Arc<Vec<ChatMessage>>,
    /// Context window (`num_ctx`) computed by the adaptive governor.
    pub num_ctx: u32,
    /// CPU inference threads, for servers that take them per request (`None` = the server decides).
    pub num_thread: Option<usize>,
    /// Optional keep-alive duration (e.g., `"5m"` or `"0"` to unload).
    pub keep_alive: Option<String>,
    /// Optional `llama-server` KV slot ID (e.g., `Some(0)` to pin Slot 0).
    pub id_slot: Option<i32>,
    /// Whether to reuse cached KV prompt prefix across turns.
    pub cache_prompt: bool,
    /// Dynamic reasoning effort (`off`, `low`, `high`) if supported by the model.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Preserve thinking traces inside an active multi-step tool loop.
    pub preserve_thinking: bool,
    /// Paired sampling configuration.
    pub sampling: SamplingParams,
    /// Optional OpenAI-compatible JSON tool schemas (shared `Arc` avoids per-turn clones).
    pub tools: Arc<Vec<serde_json::Value>>,
    /// Optional pre-serialized JSON array of `tools` (`RawValue`) for zero-overhead serialization.
    pub tools_raw_json: Option<Arc<RawValue>>,
    /// Optional tool choice constraint.
    pub tool_choice: Option<serde_json::Value>,
    /// Optional OpenAI-compatible `response_format` (`json_schema`).
    pub response_format: Option<serde_json::Value>,
    /// Optional raw GBNF grammar string for `llama-server`.
    pub grammar: Option<String>,
    /// Optional stop sequences to cut generation immediately after structured outputs.
    pub stop: Vec<String>,
    /// Optional extra `chat_template_kwargs` forwarded to `llama-server`.
    pub chat_template_kwargs: BTreeMap<String, serde_json::Value>,
}

/// Pre-serialize a slice of JSON tool schemas into a cached [`RawValue`].
#[must_use]
pub fn pre_serialize_tools(tools: &[serde_json::Value]) -> Option<Arc<RawValue>> {
    if tools.is_empty() {
        return None;
    }
    let json = serde_json::to_string(tools).ok()?;
    let raw: Box<RawValue> = RawValue::from_string(json).ok()?;
    Some(Arc::from(raw))
}

/// Event emitted on a bounded inference stream.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Incremental reasoning/thinking UTF-8 delta.
    ReasoningDelta(String),
    /// Incremental generated UTF-8 answer delta.
    Delta(String),
    /// Incremental tool call delta emitted while arguments stream.
    ToolCallDelta {
        /// Tool call index within the completion choice.
        index: usize,
        /// Tool call ID if announced in this chunk.
        id: Option<String>,
        /// Function name if announced in this chunk.
        name: Option<String>,
        /// Incremental JSON argument fragment.
        arguments_delta: String,
    },
    /// Complete assembled tool calls emitted when generation finishes tool-calling.
    ToolCallsReady(Vec<ToolCall>),
    /// The answer stopped at the context or output token limit, not at its end.
    CutOff,
    /// Terminal completion telemetry emitted once generation ends.
    Done(InferenceStats),
}

/// Assembled output collected from a streaming inference turn.
#[derive(Debug, Clone, Default)]
pub struct CollectedTurn {
    /// Concatenated answer text.
    pub text: String,
    /// Concatenated reasoning trace.
    pub reasoning: String,
    /// Assembled tool calls emitted during the turn.
    pub tool_calls: Vec<ToolCall>,
    /// Completion telemetry if reported by the backend.
    pub stats: Option<InferenceStats>,
    /// The model kept repeating itself, so the answer was stopped. The repeated copies are not in
    /// `text` or `reasoning`, and there are no tool calls and no telemetry.
    pub stuck: bool,
    /// The answer hit the context or output token limit. A tool call may be only half there, so
    /// `tool_calls` is empty.
    pub cut_off: bool,
}

/// What a reader without notices is told about an answer that hit a token limit.
const CUT_OFF_NOTE: &str = "the answer was cut off at the context or output token limit";

impl CollectedTurn {
    /// The trimmed answer, saying so when it was stopped: for readers that see no notices.
    #[must_use]
    pub fn answer(&self) -> String {
        let text = self.text.trim();
        let note = match (self.stuck, self.cut_off) {
            (true, _) => REPEAT_NOTICE,
            (_, true) => CUT_OFF_NOTE,
            _ => return text.to_string(),
        };
        format!("{text}\n({note})").trim_start().to_string()
    }
}

/// Incremental text chunk forwarded to callers by [`collect_stream_events`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectedDelta {
    /// Incremental reasoning/thinking UTF-8 chunk.
    Reasoning(String),
    /// Incremental assistant answer UTF-8 chunk.
    Token(String),
}

impl CollectedDelta {
    /// The streamed [`wisp_proto::AgentEvent`] for this chunk in `session_id`.
    #[must_use]
    pub fn into_event(self, session_id: &str) -> wisp_proto::AgentEvent {
        let session_id = session_id.to_string();
        match self {
            Self::Reasoning(text) => wisp_proto::AgentEvent::ReasoningDelta { session_id, text },
            Self::Token(text) => wisp_proto::AgentEvent::TokenDelta { session_id, text },
        }
    }
}

/// Drain an inference stream, invoking a callback for deltas while assembling [`CollectedTurn`].
///
/// With `stop_repeats` it ends the stream, and so the generation, when the model is stuck
/// repeating itself (see [`CollectedTurn::stuck`]).
pub async fn collect_stream_events<F, E>(
    mut rx: mpsc::Receiver<Result<StreamEvent, InferenceError>>,
    stop_repeats: bool,
    mut on_delta: F,
) -> Result<CollectedTurn, E>
where
    F: FnMut(CollectedDelta) -> Result<(), E>,
    E: From<InferenceError>,
{
    let mut out = CollectedTurn::default();
    let (mut in_reasoning, mut in_text) = (Repeats::in_text(), Repeats::in_text());
    let (mut in_call, mut call) = (Repeats::in_arguments(), 0);
    while let Some(item) = rx.recv().await {
        match item? {
            StreamEvent::ReasoningDelta(r) => {
                out.reasoning.push_str(&r);
                let found = stop_repeats.then(|| in_reasoning.push(&r)).flatten();
                on_delta(CollectedDelta::Reasoning(r))?;
                if let Some(found) = found {
                    found.cut(&mut out.reasoning);
                    out.stuck = true;
                    break;
                }
            }
            StreamEvent::Delta(t) => {
                out.text.push_str(&t);
                let found = stop_repeats.then(|| in_text.push(&t)).flatten();
                on_delta(CollectedDelta::Token(t))?;
                if let Some(found) = found {
                    found.cut(&mut out.text);
                    out.stuck = true;
                    break;
                }
            }
            StreamEvent::ToolCallDelta {
                index,
                arguments_delta,
                ..
            } => {
                if index != call {
                    (in_call, call) = (Repeats::in_arguments(), index);
                }
                if stop_repeats && in_call.push(&arguments_delta).is_some() {
                    out.stuck = true;
                    break;
                }
            }
            StreamEvent::ToolCallsReady(calls) => {
                out.tool_calls = calls;
            }
            StreamEvent::CutOff => out.cut_off = true,
            StreamEvent::Done(stats) => {
                out.stats = Some(stats);
            }
        }
    }
    if out.cut_off {
        out.tool_calls.clear();
    }
    Ok(out)
}

/// Provider abstraction across local CPU inference servers.
#[async_trait]
pub trait InferenceProvider: Send + Sync {
    /// Backend kind identifier.
    fn kind(&self) -> BackendKind;

    /// Base endpoint URL or URI.
    fn base_url(&self) -> &str;

    /// Probe the backend and return normalized metadata for all available models.
    async fn discover_models(&self) -> Result<Vec<ModelProfile>, InferenceError>;

    /// Start a streaming chat completion and return a bounded receiver of deltas + stats.
    async fn stream_chat(
        &self,
        req: ChatRequest,
    ) -> Result<mpsc::Receiver<Result<StreamEvent, InferenceError>>, InferenceError>;

    /// Run a 1-token, non-streaming warm-up that prefills the KV prefix (and faults in mmap'd
    /// pages). Returns the prompt's token count when the backend reports it.
    ///
    /// The request may take as long as a full prefill: implementations must not cut it short,
    /// since a dropped connection makes the server discard the half-filled slot.
    async fn warmup(&self, _req: ChatRequest) -> Result<Option<u32>, InferenceError> {
        Ok(None)
    }

    /// Best-effort hint to erase a specific KV slot (e.g., Slot 0 under memory pressure).
    async fn erase_slot(&self, _slot_id: i32) -> Result<(), InferenceError> {
        Ok(())
    }

    /// Ask the server to unload `model`.
    ///
    /// # Errors
    /// Returns [`InferenceError`] when the server refuses or has no way to unload a model.
    async fn unload_model(&self, _model: &str) -> Result<(), InferenceError> {
        Err(InferenceError::Backend(format!(
            "a {} server cannot unload models",
            self.kind()
        )))
    }

    /// Names the server says it serves, or `None` when it has no model list.
    ///
    /// # Errors
    /// Returns [`InferenceError`] when the server cannot be reached.
    async fn served_models(&self) -> Result<Option<Vec<String>>, InferenceError> {
        let names: Vec<String> = self
            .discover_models()
            .await?
            .into_iter()
            .map(|m| m.name)
            .collect();
        Ok((!names.is_empty()).then_some(names))
    }
}

/// Longest a warm-up request may run: a cold prefill of a long prefix on a slow CPU, with room
/// to spare. Cutting it shorter would make the server drop the half-filled slot.
pub const WARMUP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(900);

/// Prompt tokens of a non-streaming OpenAI-style reply (`usage.prompt_tokens`), if present.
#[must_use]
pub fn reply_prompt_tokens(body: &[u8]) -> Option<u32> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let n = v.get("usage")?.get("prompt_tokens")?.as_u64()?;
    u32::try_from(n).ok()
}

/// Parse parameter strings like `"4B"`, `"1.5B"`, `"500M"` into billions of parameters.
#[must_use]
pub fn parse_param_billions(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(num) = lower.strip_suffix('b') {
        return num.trim().parse::<f32>().ok().filter(|v| *v > 0.0);
    }
    if let Some(num) = lower.strip_suffix('m') {
        return num
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| *v > 0.0)
            .map(|m| m / 1000.0);
    }
    None
}

/// Parameter count in billions from a model name, else from the size of its weights. `None` when
/// neither tells, as with most cloud models.
#[must_use]
pub fn estimate_params_billions(name: &str, size_bytes: u64) -> Option<f32> {
    let named = name
        .split(&[':', '-', '_', '/'][..])
        .find_map(parse_param_billions);
    // Q4 weights occupy roughly ~650-750 MiB per billion parameters.
    named.or_else(|| {
        let size_mib = (size_bytes > 0).then(|| (size_bytes / (1024 * 1024)).max(256) as f32)?;
        Some((size_mib / 700.0).max(0.5))
    })
}

/// Size class of a model. One of unknown size is taken for a capable one: small local models are
/// recognized by their file, so it is most likely in the cloud.
fn class_of(params: Option<f32>) -> ModelClass {
    params.map_or(ModelClass::Large, ModelClass::from_params_billions)
}

/// Scan complete `\n`-terminated UTF-8 lines in-place without allocating per-line buffers,
/// draining consumed bytes once at the end.
pub fn for_each_complete_line<F>(
    buf: &mut Vec<u8>,
    max_line_bytes: usize,
    mut on_line: F,
) -> Result<(), InferenceError>
where
    F: FnMut(&str) -> Result<(), InferenceError>,
{
    let mut start = 0usize;
    let res = (|| -> Result<(), InferenceError> {
        while let Some(rel_nl) = buf[start..].iter().position(|&b| b == b'\n') {
            let nl_idx = start + rel_nl;
            if nl_idx - start > max_line_bytes {
                return Err(InferenceError::Backend(format!(
                    "streaming response line exceeded {max_line_bytes} bytes"
                )));
            }
            let end = if nl_idx > start && buf[nl_idx - 1] == b'\r' {
                nl_idx - 1
            } else {
                nl_idx
            };
            let text = std::str::from_utf8(&buf[start..end]).map_err(|e| {
                InferenceError::Backend(format!("invalid UTF-8 in stream line: {e}"))
            })?;
            on_line(text)?;
            start = nl_idx + 1;
        }
        if buf.len() - start > max_line_bytes {
            return Err(InferenceError::Backend(format!(
                "streaming response line exceeded {max_line_bytes} bytes"
            )));
        }
        Ok(())
    })();

    if start > 0 {
        buf.drain(..start);
    }
    res
}

/// Scripted single turn emitted by [`MockProvider`].
#[derive(Debug, Clone)]
pub struct MockTurn {
    /// Reasoning deltas emitted before answer/tool calls.
    pub reasoning_chunks: Vec<String>,
    /// Text answer chunks emitted during the turn.
    pub chunks: Vec<String>,
    /// Tool calls emitted during the turn.
    pub tool_calls: Vec<ToolCall>,
    /// Reported prompt token count.
    pub prompt_tokens: u32,
    /// Reported cached prefix token count.
    pub cache_hit_tokens: Option<u32>,
    /// The answer ends at a token limit.
    pub cut_off: bool,
    /// When set, the request fails with this inference error instead of streaming.
    pub error: Option<String>,
}

impl Default for MockTurn {
    fn default() -> Self {
        Self {
            reasoning_chunks: Vec::new(),
            chunks: Vec::new(),
            tool_calls: Vec::new(),
            prompt_tokens: 64,
            cache_hit_tokens: Some(48),
            cut_off: false,
            error: None,
        }
    }
}

/// Deterministic in-memory provider used for unit, daemon integration, and replay tests.
#[derive(Debug, Clone)]
pub struct MockProvider {
    models: Vec<ModelProfile>,
    fallback_chunks: Vec<String>,
    scripted_turns: Arc<Mutex<VecDeque<MockTurn>>>,
    requests: Arc<Mutex<Vec<ChatRequest>>>,
    warmups: Arc<Mutex<Vec<ChatRequest>>>,
}

impl MockProvider {
    /// Create a mock provider yielding fixed models and token chunks.
    #[must_use]
    pub fn new(models: Vec<ModelProfile>, chunks: Vec<String>) -> Self {
        Self {
            models,
            fallback_chunks: chunks,
            scripted_turns: Arc::new(Mutex::new(VecDeque::new())),
            requests: Arc::new(Mutex::new(Vec::new())),
            warmups: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Create a scripted mock provider yielding a sequence of [`MockTurn`] responses.
    #[must_use]
    pub fn scripted(models: Vec<ModelProfile>, turns: Vec<MockTurn>) -> Self {
        Self {
            models,
            fallback_chunks: Vec::new(),
            scripted_turns: Arc::new(Mutex::new(turns.into())),
            requests: Arc::new(Mutex::new(Vec::new())),
            warmups: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Create a sensible default mock provider with one `Micro` and one `Small` model.
    #[must_use]
    pub fn sample(chunks: Vec<String>) -> Self {
        let models = vec![
            ModelProfile {
                name: "mock-fast:0.6b".to_string(),
                backend: BackendKind::Mock,
                param_billions: 0.6,
                quantization: Some("Q4_K_M".to_string()),
                size_mib: 480,
                max_ctx_trained: Some(32768),
                served_ctx: None,
                ctx_mib_per_1k: None,
                fits_ctx: None,
                class: ModelClass::Micro,
                supports_tools: true,
            },
            ModelProfile {
                name: "mock-think:4b".to_string(),
                backend: BackendKind::Mock,
                param_billions: 4.0,
                quantization: Some("Q4_K_M".to_string()),
                size_mib: 3200,
                max_ctx_trained: Some(32768),
                served_ctx: None,
                ctx_mib_per_1k: None,
                fits_ctx: None,
                class: ModelClass::Small,
                supports_tools: true,
            },
        ];
        Self::new(models, chunks)
    }

    /// Inspect recorded requests received by this mock provider.
    pub fn recorded_requests(&self) -> Result<Vec<ChatRequest>, InferenceError> {
        let guard = self
            .requests
            .lock()
            .map_err(|_| InferenceError::Internal("mock request mutex poisoned".to_string()))?;
        Ok(guard.clone())
    }

    /// Inspect recorded warm-up requests.
    pub fn recorded_warmups(&self) -> Result<Vec<ChatRequest>, InferenceError> {
        let guard = self
            .warmups
            .lock()
            .map_err(|_| InferenceError::Internal("mock warm-up mutex poisoned".to_string()))?;
        Ok(guard.clone())
    }
}

#[async_trait]
impl InferenceProvider for MockProvider {
    fn kind(&self) -> BackendKind {
        BackendKind::Mock
    }

    fn base_url(&self) -> &str {
        "mock://localhost"
    }

    async fn discover_models(&self) -> Result<Vec<ModelProfile>, InferenceError> {
        Ok(self.models.clone())
    }

    async fn warmup(&self, req: ChatRequest) -> Result<Option<u32>, InferenceError> {
        self.warmups
            .lock()
            .map_err(|_| InferenceError::Internal("mock warm-up mutex poisoned".to_string()))?
            .push(req);
        Ok(None)
    }

    async fn stream_chat(
        &self,
        req: ChatRequest,
    ) -> Result<mpsc::Receiver<Result<StreamEvent, InferenceError>>, InferenceError> {
        {
            let mut guard = self
                .requests
                .lock()
                .map_err(|_| InferenceError::Internal("mock request mutex poisoned".to_string()))?;
            guard.push(req.clone());
        }

        let turn = {
            let mut queue = self
                .scripted_turns
                .lock()
                .map_err(|_| InferenceError::Internal("mock turns mutex poisoned".to_string()))?;
            queue.pop_front().unwrap_or_else(|| MockTurn {
                chunks: self.fallback_chunks.clone(),
                ..MockTurn::default()
            })
        };
        if let Some(err) = turn.error {
            return Err(InferenceError::Backend(err));
        }

        let (tx, rx) = mpsc::channel(32);
        let model = req.model;
        tokio::spawn(async move {
            let decode_tokens = (turn.chunks.len() + turn.reasoning_chunks.len()) as u32;
            for r in turn.reasoning_chunks {
                if tx.send(Ok(StreamEvent::ReasoningDelta(r))).await.is_err() {
                    return;
                }
            }
            for chunk in turn.chunks {
                if tx.send(Ok(StreamEvent::Delta(chunk))).await.is_err() {
                    return;
                }
            }
            if !turn.tool_calls.is_empty() {
                for (idx, tc) in turn.tool_calls.iter().enumerate() {
                    let _ = tx
                        .send(Ok(StreamEvent::ToolCallDelta {
                            index: idx,
                            id: Some(tc.id.clone()),
                            name: Some(tc.name.clone()),
                            arguments_delta: tc.arguments.clone(),
                        }))
                        .await;
                }
                if tx
                    .send(Ok(StreamEvent::ToolCallsReady(turn.tool_calls)))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            if turn.cut_off {
                let _ = tx.send(Ok(StreamEvent::CutOff)).await;
            }
            let stats = InferenceStats {
                model,
                backend: BackendKind::Mock,
                ttft_ms: 5,
                prompt_tokens: turn.prompt_tokens,
                prompt_eval_ms: 10,
                decode_tokens,
                decode_ms: 20,
                cache_hit_tokens: turn.cache_hit_tokens,
            };
            let _ = tx.send(Ok(StreamEvent::Done(stats))).await;
        });

        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_parsing_and_estimation_handles_variants() {
        assert_eq!(parse_param_billions("4B"), Some(4.0));
        assert_eq!(parse_param_billions("1.5b"), Some(1.5));
        assert_eq!(parse_param_billions("500M"), Some(0.5));
        assert_eq!(parse_param_billions("unknown"), None);

        assert_eq!(estimate_params_billions("qwen3.5:4b-q4_K_M", 0), Some(4.0));
        let by_size = estimate_params_billions("custom-model", 1_400 * 1024 * 1024);
        assert_eq!(by_size, Some(2.0));
        for name in ["gpt-5", "claude-sonnet-5-6", "deepseek-chat"] {
            assert_eq!(estimate_params_billions(name, 0), None);
            assert_eq!(class_of(None), ModelClass::Large);
        }
    }

    #[test]
    fn in_place_line_scanner_handles_partial_chunks_and_caps_size() -> Result<(), InferenceError> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"{\"a\":1}\r\n{\"b\":");
        let mut seen = Vec::new();
        for_each_complete_line(&mut buf, 1024, |line| {
            seen.push(line.to_string());
            Ok(())
        })?;
        assert_eq!(seen, vec!["{\"a\":1}"]);

        buf.extend_from_slice(b"2}\n");
        for_each_complete_line(&mut buf, 1024, |line| {
            seen.push(line.to_string());
            Ok(())
        })?;
        assert_eq!(seen, vec!["{\"a\":1}", "{\"b\":2}"]);
        assert!(buf.is_empty());

        buf.extend_from_slice(b"0123456789");
        let err = for_each_complete_line(&mut buf, 5, |_| Ok(()));
        assert!(err.is_err());
        Ok(())
    }
}
