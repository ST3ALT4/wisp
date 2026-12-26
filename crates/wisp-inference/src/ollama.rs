//! Ollama HTTP streaming and model metadata discovery adapter over `hyper`-backed [`LocalHttpClient`].

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::sync::mpsc;
use wisp_proto::{BackendKind, InferenceStats, ModelProfile, ReasoningEffort};

use super::local_http::LocalHttpClient;
use super::{
    ChatMessage, ChatRequest, InferenceProvider, MAX_STREAM_LINE_BYTES, StreamEvent, ToolCall,
    class_of, ended_early, estimate_params_billions, for_each_complete_line, new_call_id,
    parse_param_billions,
};
use crate::InferenceError;
use crate::llamacpp::gguf::{Numbers, context_mib_per_1k};

/// Optional path, header, and capability overrides for [`OllamaProvider`].
#[derive(Debug, Clone)]
pub struct OllamaProviderOptions {
    /// Chat endpoint path (default `"/api/chat"`).
    pub chat_path: String,
    /// Model tags listing path (default `"/api/tags"`).
    pub models_path: String,
    /// Extra HTTP headers attached to every request.
    pub headers: BTreeMap<String, String>,
    /// Override whether discovered models advertise tool calling when `/api/show` omits it (`None` = inspect `/api/show`).
    pub supports_tools_override: Option<bool>,
}

impl Default for OllamaProviderOptions {
    fn default() -> Self {
        Self {
            chat_path: "/api/chat".to_string(),
            models_path: "/api/tags".to_string(),
            headers: BTreeMap::new(),
            supports_tools_override: None,
        }
    }
}

/// Inference provider targeting a local or remote Ollama server over HTTP, HTTPS, or Unix socket.
#[derive(Debug, Clone)]
pub struct OllamaProvider {
    client: LocalHttpClient,
    base_url: String,
    opts: OllamaProviderOptions,
}

impl OllamaProvider {
    /// Construct an Ollama provider with a Tailscale-resilient connect timeout.
    pub fn new(base_url: impl Into<String>) -> Result<Self, InferenceError> {
        Self::with_options(base_url, OllamaProviderOptions::default())
    }

    /// Construct an Ollama provider with custom headers and endpoint path overrides.
    pub fn with_options(
        base_url: impl Into<String>,
        opts: OllamaProviderOptions,
    ) -> Result<Self, InferenceError> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let client =
            LocalHttpClient::with_headers(&base_url, Duration::from_secs(5), &opts.headers)?;
        Ok(Self {
            client,
            base_url,
            opts,
        })
    }

    /// Context of each loaded model. Older versions do not tell; then none is known.
    async fn loaded_contexts(&self) -> BTreeMap<String, u32> {
        let reply = self
            .client
            .get_bytes("/api/ps", Duration::from_secs(8))
            .await;
        let parsed = reply
            .ok()
            .and_then(|b| serde_json::from_slice::<OllamaPsResponse>(&b).ok());
        parsed
            .into_iter()
            .flat_map(|p| p.models)
            .filter_map(|m| Some((m.name, m.context_length?)))
            .collect()
    }

    async fn fetch_show_metadata(&self, model: &str) -> Option<OllamaShowResponse> {
        let body = serde_json::to_vec(&serde_json::json!({ "model": model })).ok()?;
        let bytes = self
            .client
            .post_json_bytes("/api/show", &body, Duration::from_secs(8))
            .await
            .ok()?;
        serde_json::from_slice::<OllamaShowResponse>(&bytes).ok()
    }
}

#[async_trait]
impl InferenceProvider for OllamaProvider {
    fn kind(&self) -> BackendKind {
        BackendKind::Ollama
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn discover_models(&self) -> Result<Vec<ModelProfile>, InferenceError> {
        let bytes = self
            .client
            .get_bytes(&self.opts.models_path, Duration::from_secs(8))
            .await?;
        let tags: OllamaTagsResponse = serde_json::from_slice(&bytes)?;
        let loaded = self.loaded_contexts().await;
        let mut profiles = Vec::with_capacity(tags.models.len());
        for entry in tags.models {
            let show = self.fetch_show_metadata(&entry.name).await;
            let mut profile = build_model_profile(&entry, show.as_ref());
            // Its memory is not free now, so without this a loaded model would get a smaller
            // context, and Ollama would load it again.
            profile.fits_ctx = loaded.get(&entry.name).copied();
            if let Some(st) = self.opts.supports_tools_override {
                profile.supports_tools = st;
            }
            profiles.push(profile);
        }
        profiles.sort_by(|a, b| {
            a.param_billions
                .total_cmp(&b.param_billions)
                .then_with(|| a.size_mib.cmp(&b.size_mib))
        });
        Ok(profiles)
    }

    async fn stream_chat(
        &self,
        req: ChatRequest,
    ) -> Result<mpsc::Receiver<Result<StreamEvent, InferenceError>>, InferenceError> {
        let body = {
            let send_tools = self.opts.supports_tools_override != Some(false);
            let ignored = unsupported_fields(&req);
            if !ignored.is_empty() {
                tracing::warn!(
                    model = %req.model,
                    fields = %ignored.join(", "),
                    "Ollama has no such request fields; they are not sent"
                );
            }
            let payload = OllamaChatRequest {
                model: &req.model,
                messages: ollama_messages(&req.messages, req.preserve_thinking),
                stream: true,
                keep_alive: req.keep_alive.as_deref(),
                tools: if send_tools {
                    req.tools_raw_json.as_deref()
                } else {
                    None
                },
                think: req.reasoning_effort.map(|e| e != ReasoningEffort::Off),
                format: req
                    .response_format
                    .as_ref()
                    .map(ollama_format)
                    .transpose()?
                    .flatten(),
                options: OllamaChatOptions {
                    num_ctx: req.num_ctx,
                    num_thread: req.num_thread,
                    temperature: req.sampling.temperature,
                    top_p: req.sampling.top_p,
                    top_k: req.sampling.top_k,
                    presence_penalty: (req.sampling.presence_penalty != 0.0)
                        .then_some(req.sampling.presence_penalty),
                    min_p: req.sampling.min_p,
                    repeat_penalty: req.sampling.repeat_penalty,
                    num_predict: req.sampling.max_tokens,
                    stop: &req.stop,
                },
            };
            serde_json::to_vec(&payload)?
        };

        let stream = self
            .client
            .post_json_stream(&self.opts.chat_path, &body)
            .await?;
        Ok(spawn_ollama_stream(stream, req.model))
    }

    async fn unload_model(&self, model: &str) -> Result<(), InferenceError> {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": model,
            "messages": [],
            "stream": false,
            "keep_alive": 0
        }))?;
        self.client
            .post_json_bytes(&self.opts.chat_path, &body, Duration::from_secs(5))
            .await
            .map(drop)
    }
}

/// Decode raw NDJSON chunks into [`StreamEvent`]s in a bounded background task.
fn spawn_ollama_stream(
    mut stream: mpsc::Receiver<Result<Bytes, InferenceError>>,
    model_name: String,
) -> mpsc::Receiver<Result<StreamEvent, InferenceError>> {
    let (tx, rx) = mpsc::channel(64);
    tokio::spawn(async move {
        let started = Instant::now();
        let mut ttft_ms: Option<u64> = None;
        let mut buf = Vec::with_capacity(4096);
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut done = false;

        loop {
            let next = tokio::select! {
                // The reader is gone: dropping `stream` ends the request.
                () = tx.closed() => return,
                next = stream.recv() => next,
            };
            let last = next.is_none();
            match next {
                Some(Ok(bytes)) => buf.extend_from_slice(&bytes),
                // After `done` the answer is complete, however the connection ends.
                Some(Err(_)) if done => return,
                Some(Err(e)) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
                // The last line may come without its newline.
                None if buf.is_empty() => {}
                None => buf.push(b'\n'),
            }

            let mut pending = Vec::new();
            let res = for_each_complete_line(&mut buf, MAX_STREAM_LINE_BYTES, |line| {
                if done || line.trim().is_empty() {
                    return Ok(());
                }
                let events =
                    parse_ollama_chat_line(line, &model_name, started, &mut ttft_ms, &mut calls)?;
                done = matches!(events.last(), Some(StreamEvent::Done(_)));
                pending.extend(events);
                Ok(())
            });

            for ev in pending {
                if tx.send(Ok(ev)).await.is_err() {
                    return;
                }
            }
            if let Err(e) = res {
                let _ = tx.send(Err(e)).await;
                return;
            }
            if last {
                if !done {
                    let _ = tx.send(Err(ended_early())).await;
                }
                return;
            }
        }
    });
    rx
}

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagEntry>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagEntry {
    name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    details: Option<OllamaDetails>,
}

#[derive(Debug, Deserialize)]
struct OllamaDetails {
    parameter_size: Option<String>,
    quantization_level: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaShowResponse {
    #[serde(default)]
    details: Option<OllamaDetails>,
    #[serde(default)]
    model_info: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    capabilities: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaPsResponse {
    #[serde(default)]
    models: Vec<OllamaLoadedModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaLoadedModel {
    name: String,
    #[serde(default)]
    context_length: Option<u32>,
}

#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: Vec<OllamaChatMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    /// `"json"`, or the JSON schema the answer must follow.
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<serde_json::Value>,
    options: OllamaChatOptions<'a>,
}

#[derive(Debug, Serialize)]
struct OllamaChatMessage<'a> {
    role: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<OllamaToolCall>,
    /// Ollama links tool results by function name rather than by call id.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_name: Option<&'a str>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaToolCall {
    function: OllamaToolFunction,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaToolFunction {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

/// Map wisp chat history onto Ollama's `/api/chat` shape: tool calls carry JSON objects and
/// tool results carry the called function's `tool_name`.
fn ollama_messages(
    messages: &[ChatMessage],
    preserve_thinking: bool,
) -> Vec<OllamaChatMessage<'_>> {
    messages
        .iter()
        .enumerate()
        .map(|(at, m)| {
            // The nearest call before it: saved sessions may hold the same id more than once.
            let tool_name = m.tool_call_id.as_deref().and_then(|id| {
                messages[..at]
                    .iter()
                    .rev()
                    .flat_map(|prev| prev.tool_calls.iter())
                    .find(|tc| tc.id == id)
                    .map(|tc| tc.name.as_str())
            });
            OllamaChatMessage {
                role: &m.role,
                content: &m.content,
                thinking: if preserve_thinking {
                    m.reasoning_content.as_deref()
                } else {
                    None
                },
                tool_calls: m
                    .tool_calls
                    .iter()
                    .map(|tc| OllamaToolCall {
                        function: OllamaToolFunction {
                            name: tc.name.clone(),
                            arguments: serde_json::from_str(&tc.arguments)
                                .unwrap_or_else(|_| serde_json::json!({})),
                        },
                    })
                    .collect(),
                tool_name,
            }
        })
        .collect()
}

#[derive(Debug, Serialize)]
struct OllamaChatOptions<'a> {
    num_ctx: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_thread: Option<usize>,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repeat_penalty: Option<f32>,
    /// Most tokens to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    num_predict: Option<u32>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop: &'a [String],
}

/// Fields of `req` that Ollama's `/api/chat` has no counterpart for.
fn unsupported_fields(req: &ChatRequest) -> Vec<&'static str> {
    [
        ("grammar", req.grammar.is_some()),
        ("tool_choice", req.tool_choice.is_some()),
        ("chat_template_kwargs", !req.chat_template_kwargs.is_empty()),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect()
}

/// Ollama's `format` for an OpenAI `response_format` (`None` = free text).
fn ollama_format(
    response_format: &serde_json::Value,
) -> Result<Option<serde_json::Value>, InferenceError> {
    // `llama-server` also takes a `schema` next to `json_object`.
    let schema = response_format
        .pointer("/json_schema/schema")
        .or_else(|| response_format.get("schema"));
    let kind = response_format
        .get("type")
        .and_then(serde_json::Value::as_str);
    match (kind, schema) {
        (Some("text"), _) => Ok(None),
        (Some("json_schema" | "json_object"), Some(schema)) => Ok(Some(schema.clone())),
        (Some("json_object"), None) => Ok(Some("json".into())),
        _ => Err(InferenceError::Config(format!(
            "response_format {response_format} has no counterpart in Ollama (use `json_object`, \
             or `json_schema` with a `schema`)"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct OllamaChatStreamChunk {
    #[serde(default)]
    message: Option<OllamaChunkMessage>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<u32>,
    #[serde(default)]
    prompt_eval_duration: Option<u64>,
    #[serde(default)]
    eval_count: Option<u32>,
    #[serde(default)]
    eval_duration: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct OllamaChunkMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    thinking: String,
    #[serde(default)]
    tool_calls: Vec<OllamaToolCall>,
}

/// The numbers of the GGUF header, which Ollama passes on.
fn header_numbers(show: &OllamaShowResponse) -> Numbers {
    let known = show.model_info.iter().filter_map(|(key, value)| {
        let (_, name) = key.split_once('.')?;
        let list = match value {
            serde_json::Value::Array(items) => items.iter().filter_map(|v| v.as_u64()).collect(),
            one => vec![one.as_u64()?],
        };
        Some((name.to_string(), list))
    });
    known
        .filter(|(_, list): &(_, Vec<u64>)| !list.is_empty())
        .collect()
}

fn build_model_profile(entry: &OllamaTagEntry, show: Option<&OllamaShowResponse>) -> ModelProfile {
    let details = show
        .and_then(|s| s.details.as_ref())
        .or(entry.details.as_ref());

    let param_billions = details
        .and_then(|d| d.parameter_size.as_deref())
        .and_then(parse_param_billions)
        .or_else(|| estimate_params_billions(&entry.name, entry.size));

    let quantization = details.and_then(|d| d.quantization_level.clone());

    let max_ctx_trained = show.and_then(|s| {
        s.model_info.iter().find_map(|(k, v)| {
            if k.ends_with(".context_length") {
                v.as_u64().and_then(|n| u32::try_from(n).ok())
            } else {
                None
            }
        })
    });

    let supports_tools = show.is_some_and(|s| s.capabilities.iter().any(|c| c == "tools"));

    ModelProfile {
        name: entry.name.clone(),
        backend: BackendKind::Ollama,
        param_billions: param_billions.unwrap_or_default(),
        quantization,
        size_mib: entry.size / (1024 * 1024),
        max_ctx_trained,
        served_ctx: None,
        ctx_mib_per_1k: show.and_then(|s| context_mib_per_1k(&header_numbers(s), None, None)),
        fits_ctx: None,
        class: class_of(param_billions),
        supports_tools,
    }
}

fn parse_ollama_chat_line(
    line: &str,
    model_name: &str,
    started: Instant,
    ttft_ms: &mut Option<u64>,
    calls: &mut Vec<ToolCall>,
) -> Result<Vec<StreamEvent>, InferenceError> {
    let chunk: OllamaChatStreamChunk = serde_json::from_str(line)?;
    if let Some(err) = chunk.error {
        return Err(InferenceError::Backend(err));
    }

    let mut events = Vec::new();
    if let Some(msg) = chunk.message {
        if ttft_ms.is_none() && !(msg.content.is_empty() && msg.thinking.is_empty()) {
            *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        }
        if !msg.thinking.is_empty() {
            events.push(StreamEvent::ReasoningDelta(msg.thinking));
        }
        if !msg.content.is_empty() {
            events.push(StreamEvent::Delta(msg.content));
        }
        for tc in msg.tool_calls {
            let arguments = match tc.function.arguments {
                serde_json::Value::String(s) => s,
                serde_json::Value::Null => "{}".to_string(),
                other => other.to_string(),
            };
            calls.push(ToolCall {
                id: new_call_id(),
                name: tc.function.name,
                arguments,
            });
        }
    }

    if chunk.done {
        if chunk.done_reason.as_deref() == Some("length") {
            events.push(StreamEvent::CutOff);
        }
        // Ollama sends whole tool calls (not deltas); emit them once, just before `Done`,
        // because the collector replaces its call list on every `ToolCallsReady`.
        if !calls.is_empty() {
            events.push(StreamEvent::ToolCallsReady(std::mem::take(calls)));
        }
        let stats = InferenceStats {
            model: model_name.to_string(),
            backend: BackendKind::Ollama,
            ttft_ms: ttft_ms.unwrap_or(0),
            prompt_tokens: chunk.prompt_eval_count.unwrap_or(0),
            prompt_eval_ms: chunk.prompt_eval_duration.unwrap_or(0) / 1_000_000,
            decode_tokens: chunk.eval_count.unwrap_or(0),
            decode_ms: chunk.eval_duration.unwrap_or(0) / 1_000_000,
            cache_hit_tokens: None,
        };
        events.push(StreamEvent::Done(stats));
    }

    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wisp_proto::ModelClass;

    #[test]
    fn parses_ollama_tags_and_show_metadata() -> Result<(), Box<dyn std::error::Error>> {
        let tags_json = r#"{
            "models": [
                {
                    "name": "qwen3.5:4b-q4_K_M",
                    "size": 3460300800,
                    "details": { "parameter_size": "4.0B", "quantization_level": "Q4_K_M" }
                }
            ]
        }"#;
        let show_json = r#"{
            "details": { "parameter_size": "4.0B", "quantization_level": "Q4_K_M" },
            "model_info": {
                "general.architecture": "qwen2",
                "qwen2.context_length": 32768,
                "qwen2.block_count": 28,
                "qwen2.embedding_length": 1536,
                "qwen2.attention.head_count": 12,
                "qwen2.attention.head_count_kv": [2]
            },
            "capabilities": ["completion", "tools"]
        }"#;
        let tags: OllamaTagsResponse = serde_json::from_str(tags_json)?;
        let show: OllamaShowResponse = serde_json::from_str(show_json)?;
        let profile = build_model_profile(&tags.models[0], Some(&show));

        assert_eq!(profile.name, "qwen3.5:4b-q4_K_M");
        assert_eq!(profile.class, ModelClass::Small);
        assert_eq!(profile.size_mib, 3300);
        assert_eq!(profile.max_ctx_trained, Some(32768));
        assert_eq!(profile.ctx_mib_per_1k, Some(28.0), "896 MiB for 32768");
        assert!(profile.supports_tools);
        Ok(())
    }

    #[test]
    fn parses_ollama_streaming_deltas_and_stats() -> Result<(), Box<dyn std::error::Error>> {
        let started = Instant::now();
        let mut ttft = None;

        let line1 = r#"{"model":"qwen2.5:1.5b","message":{"role":"assistant","content":"Hello"},"done":false}"#;
        let mut calls = Vec::new();
        let ev1 = parse_ollama_chat_line(line1, "qwen2.5:1.5b", started, &mut ttft, &mut calls)?;
        assert_eq!(ev1, vec![StreamEvent::Delta("Hello".to_string())]);
        assert!(ttft.is_some());

        let line2 = r#"{"model":"qwen2.5:1.5b","message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":120,"prompt_eval_duration":250000000,"eval_count":40,"eval_duration":1000000000}"#;
        let ev2 = parse_ollama_chat_line(line2, "qwen2.5:1.5b", started, &mut ttft, &mut calls)?;
        assert_eq!(ev2.len(), 1);
        match &ev2[0] {
            StreamEvent::Done(stats) => {
                assert_eq!(stats.prompt_tokens, 120);
                assert_eq!(stats.prompt_eval_ms, 250);
                assert_eq!(stats.decode_tokens, 40);
                assert_eq!(stats.decode_ms, 1000);
            }
            other => return Err(format!("expected Done event, got {other:?}").into()),
        }
        Ok(())
    }

    #[test]
    fn parses_ollama_tool_calls_and_thinking() -> Result<(), Box<dyn std::error::Error>> {
        let started = Instant::now();
        let mut ttft = None;
        let mut calls = Vec::new();
        let l1 =
            r#"{"message":{"role":"assistant","content":"","thinking":"need file"},"done":false}"#;
        let l2 = r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"a.rs"}}}]},"done":false}"#;
        let l3 = r#"{"message":{"role":"assistant","content":""},"done":true,"eval_count":3}"#;
        let ev1 = parse_ollama_chat_line(l1, "m", started, &mut ttft, &mut calls)?;
        assert_eq!(
            ev1,
            vec![StreamEvent::ReasoningDelta("need file".to_string())]
        );
        assert!(parse_ollama_chat_line(l2, "m", started, &mut ttft, &mut calls)?.is_empty());
        let ev3 = parse_ollama_chat_line(l3, "m", started, &mut ttft, &mut calls)?;
        match &ev3[0] {
            StreamEvent::ToolCallsReady(c) => {
                assert_eq!(c.len(), 1);
                assert_eq!(c[0].name, "read_file");
                let args: serde_json::Value = serde_json::from_str(&c[0].arguments)?;
                assert_eq!(args["path"], "a.rs");
            }
            other => return Err(format!("expected ToolCallsReady, got {other:?}").into()),
        }
        assert!(matches!(ev3[1], StreamEvent::Done(_)));
        Ok(())
    }

    #[tokio::test]
    async fn a_reply_without_done_fails_the_turn() -> Result<(), InferenceError> {
        let collect = async |chunks: &[&str]| {
            let (tx, rx) = mpsc::channel(8);
            for c in chunks {
                let _ = tx.send(Ok(Bytes::from((*c).to_string()))).await;
            }
            drop(tx);
            let events = spawn_ollama_stream(rx, "m".to_string());
            crate::collect_stream_events(events, true, |_| Ok::<(), InferenceError>(())).await
        };
        let text = "{\"message\":{\"content\":\"hi\"},\"done\":false}\n";
        let end = "{\"message\":{\"content\":\"\"},\"done\":true}";
        // The last line may come in pieces and without a newline.
        assert_eq!(collect(&[text, &end[..9], &end[9..]]).await?.text, "hi");
        for cut in [&[text][..], &[text, &end[..9]], &[]] {
            assert!(collect(cut).await.is_err(), "{cut:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn sends_the_limits_and_the_format() -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        let server = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await?;
                let mut seen = Vec::new();
                let mut buf = [0u8; 4096];
                // The body is one JSON object, so the request ends when it parses.
                let body: serde_json::Value = loop {
                    let n = sock.read(&mut buf).await?;
                    seen.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&seen);
                    let body = text.split_once("\r\n\r\n").map(|(_, body)| body);
                    if let Some(body) = body.and_then(|b| serde_json::from_str(b).ok()) {
                        break body;
                    }
                    if n == 0 {
                        return Err(std::io::ErrorKind::UnexpectedEof.into());
                    }
                };
                bodies.push(body);
                sock.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 14\r\nConnection: close\r\n\r\n{\"done\":true}\n",
                )
                .await?;
            }
            Ok::<_, std::io::Error>(bodies)
        });
        let schema = serde_json::json!({ "type": "object" });
        let mut req = ChatRequest {
            model: "m".to_string(),
            messages: std::sync::Arc::new(vec![ChatMessage::user("hi")]),
            num_ctx: 4096,
            num_thread: Some(2),
            keep_alive: None,
            id_slot: None,
            cache_prompt: true,
            reasoning_effort: None,
            preserve_thinking: false,
            sampling: wisp_proto::SamplingParams {
                presence_penalty: 0.5,
                min_p: Some(0.25),
                repeat_penalty: Some(1.5),
                max_tokens: Some(64),
                ..Default::default()
            },
            tools: std::sync::Arc::new(Vec::new()),
            tools_raw_json: None,
            tool_choice: None,
            response_format: Some(serde_json::json!({
                "type": "json_schema", "json_schema": { "name": "x", "schema": schema.clone() }
            })),
            grammar: Some("root ::= \"a\"".to_string()),
            stop: vec!["END".to_string()],
            chat_template_kwargs: BTreeMap::new(),
        };
        assert_eq!(unsupported_fields(&req), ["grammar"]);
        let provider = OllamaProvider::new(url)?;
        drop(provider.stream_chat(req.clone()).await?);
        req.sampling = wisp_proto::SamplingParams {
            presence_penalty: 0.0,
            ..Default::default()
        };
        (req.response_format, req.stop) = (None, Vec::new());
        req.num_thread = None;
        drop(provider.stream_chat(req.clone()).await?);

        let bodies = server.await??;
        let options = &bodies[0]["options"];
        assert_eq!(options["num_predict"], 64);
        assert_eq!(options["num_thread"], 2);
        assert_eq!(options["min_p"], 0.25);
        assert_eq!(options["repeat_penalty"], 1.5);
        assert_eq!(options["presence_penalty"], 0.5);
        assert_eq!(options["stop"], serde_json::json!(["END"]));
        assert_eq!(bodies[0]["format"], schema);
        // What is not set is left to the model's own defaults.
        assert!(bodies[1].get("format").is_none());
        for name in [
            "num_thread",
            "num_predict",
            "min_p",
            "repeat_penalty",
            "presence_penalty",
            "stop",
        ] {
            assert!(bodies[1]["options"].get(name).is_none(), "{name}");
        }

        assert_eq!(
            ollama_format(&serde_json::json!({ "type": "json_object" }))?,
            Some("json".into())
        );
        req.response_format = Some(serde_json::json!({ "type": "regex" }));
        assert!(provider.stream_chat(req).await.is_err());
        Ok(())
    }

    #[test]
    fn a_result_belongs_to_the_nearest_call() -> Result<(), Box<dyn std::error::Error>> {
        // Sessions saved by older versions hold `call_0` once per answer.
        let call = |name: &str| {
            let call = ToolCall {
                id: "call_0".to_string(),
                name: name.to_string(),
                arguments: "{}".to_string(),
            };
            ChatMessage::assistant("", None, vec![call])
        };
        let result = || ChatMessage::tool("call_0", "ok");
        let history = [call("read_file"), result(), call("search"), result()];
        let json = serde_json::to_value(ollama_messages(&history, false))?;
        assert_eq!(json[1]["tool_name"], "read_file");
        assert_eq!(json[3]["tool_name"], "search");

        let line = r#"{"message":{"tool_calls":[{"function":{"name":"a"}},{"function":{"name":"b"}}]},"done":false}"#;
        let mut calls = Vec::new();
        for _ in 0..2 {
            parse_ollama_chat_line(line, "m", Instant::now(), &mut None, &mut calls)?;
        }
        let ids: std::collections::BTreeSet<_> = calls.iter().map(|c| &c.id).collect();
        assert_eq!(ids.len(), 4);
        Ok(())
    }

    #[test]
    fn serializes_tool_history_for_ollama() -> Result<(), Box<dyn std::error::Error>> {
        let history = vec![
            ChatMessage::user("hi"),
            ChatMessage::assistant(
                "",
                Some("plan".to_string()),
                vec![ToolCall {
                    id: "call_0".to_string(),
                    name: "read_file".to_string(),
                    arguments: r#"{"path":"a.rs"}"#.to_string(),
                }],
            ),
            ChatMessage::tool("call_0", "fn main() {}"),
        ];
        let json = serde_json::to_value(ollama_messages(&history, true))?;
        assert_eq!(
            json[1]["tool_calls"][0]["function"]["arguments"]["path"],
            "a.rs"
        );
        assert_eq!(json[1]["thinking"], "plan");
        assert_eq!(json[2]["tool_name"], "read_file");
        assert!(json[0].get("tool_calls").is_none());
        Ok(())
    }
}
