//! `llama.cpp` HTTP server (`llama-server`) OpenAI-compatible zero-bloat local SSE adapter.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::sync::mpsc;
use wisp_proto::{BackendKind, InferenceStats, ModelClass, ModelProfile, ReasoningEffort};

use super::local_http::LocalHttpClient;
use super::{
    ChatMessage, ChatRequest, InferenceProvider, MAX_STREAM_LINE_BYTES, StreamEvent, ToolCall,
    estimate_params_billions, for_each_complete_line,
};
use crate::config::{LlamaServerConfig, format_cpu_list};
use crate::error::CoreError;

/// Inference provider targeting a local `llama-server` instance over pooled TCP or Unix socket.
#[derive(Debug, Clone)]
pub struct LlamaCppProvider {
    client: LocalHttpClient,
    base_url: String,
}

impl LlamaCppProvider {
    /// Construct a `llama-server` provider backed by a persistent keep-alive `hyper` connection pool.
    pub fn new(base_url: impl Into<String>) -> Result<Self, CoreError> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let client = LocalHttpClient::new(&base_url, Duration::from_secs(5))?;
        Ok(Self { client, base_url })
    }

    /// Probe `/health` on `llama-server` to check readiness during managed child launch.
    pub async fn health_check(&self) -> Result<bool, CoreError> {
        Ok(self
            .client
            .get_bytes("/health", Duration::from_secs(2))
            .await
            .is_ok())
    }

    async fn fetch_props(&self) -> Option<LlamaPropsResponse> {
        let bytes = self
            .client
            .get_bytes("/props", Duration::from_secs(8))
            .await
            .ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Inspect live `llama-server` `/props` and `/slots` KV cache state.
    pub async fn inspect_server_state(&self) -> Result<LlamaServerInfo, CoreError> {
        let props = self.fetch_props().await;
        let slots = match self
            .client
            .get_bytes("/slots", Duration::from_secs(8))
            .await
        {
            Ok(bytes) => serde_json::from_slice::<Vec<LlamaSlotStatus>>(&bytes).unwrap_or_default(),
            Err(_) => Vec::new(),
        };

        Ok(LlamaServerInfo {
            n_ctx: props
                .as_ref()
                .and_then(|p| p.default_generation_settings.as_ref())
                .and_then(|s| s.n_ctx),
            total_slots: props.as_ref().and_then(|p| p.total_slots),
            slots,
        })
    }
}

/// Live `llama-server` `/props` and `/slots` diagnostic summary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlamaServerInfo {
    /// Configured server context length (`n_ctx`).
    pub n_ctx: Option<u32>,
    /// Total allocated KV slots.
    pub total_slots: Option<u32>,
    /// Per-slot KV status entries.
    pub slots: Vec<LlamaSlotStatus>,
}

/// Status of a single KV cache slot reported by `llama-server /slots`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LlamaSlotStatus {
    /// Slot index (`0`, `1`, ...).
    pub id: i32,
    /// Whether the slot is currently generating.
    #[serde(default)]
    pub is_processing: bool,
    /// Slot context window size.
    #[serde(default)]
    pub n_ctx: Option<u32>,
    /// Number of tokens currently cached in this slot.
    #[serde(default)]
    pub n_past: Option<u32>,
}

/// Build a `taskset`-pinned `llama-server` `(program, args)` launch specification.
pub fn build_llama_server_argv(
    cfg: &LlamaServerConfig,
    cpus: &[usize],
    default_threads: usize,
    default_ctx: u32,
) -> Result<(String, Vec<String>), CoreError> {
    let model = cfg.model.as_deref().ok_or_else(|| {
        CoreError::Config("missing [llama].model path in wisp.conf or init.lua".to_string())
    })?;

    let threads = cfg.threads.unwrap_or(default_threads).max(1);
    let ctx_size = cfg.ctx_size.unwrap_or(default_ctx).max(256);

    let raw_host = cfg.host.trim();
    let unix_sock = raw_host
        .strip_prefix("unix://")
        .or_else(|| raw_host.strip_prefix("http+unix://"))
        .or_else(|| raw_host.starts_with('/').then_some(raw_host));

    let mut server_args = vec![
        "-m".to_string(),
        model.to_string(),
        "--host".to_string(),
        unix_sock.unwrap_or(raw_host).to_string(),
    ];
    if unix_sock.is_none() {
        server_args.push("--port".to_string());
        server_args.push(cfg.port.to_string());
    }
    server_args.extend([
        "-t".to_string(),
        threads.to_string(),
        "-c".to_string(),
        ctx_size.to_string(),
        "-np".to_string(),
        cfg.parallel.max(1).to_string(),
    ]);
    if cfg.flash_attn {
        server_args.push("-fa".to_string());
        server_args.push("on".to_string());
    }
    if let Some(ctk) = cfg.cache_type_k.as_deref() {
        server_args.push("-ctk".to_string());
        server_args.push(ctk.to_string());
    }
    if let Some(ctv) = cfg.cache_type_v.as_deref() {
        server_args.push("-ctv".to_string());
        server_args.push(ctv.to_string());
    }
    if let Some(b) = cfg.batch_size {
        server_args.push("-b".to_string());
        server_args.push(b.to_string());
    }
    if let Some(ub) = cfg.ubatch_size {
        server_args.push("-ub".to_string());
        server_args.push(ub.to_string());
    }
    if cfg.lazy_mode {
        server_args.push("--lazy-mode".to_string());
        server_args.push("on".to_string());
    }
    server_args.extend(cfg.extra_args.iter().cloned());

    if !cpus.is_empty() && cfg!(target_os = "linux") {
        let mut args = vec!["-c".to_string(), format_cpu_list(cpus), cfg.bin.clone()];
        args.extend(server_args);
        return Ok(("taskset".to_string(), args));
    }

    Ok((cfg.bin.clone(), server_args))
}

/// Format `(program, args)` into a copy-pasteable shell string.
#[must_use]
pub fn format_launch_command(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(shell_quote(program));
    for a in args {
        parts.push(shell_quote(a));
    }
    parts.join(" ")
}

fn shell_quote(s: &str) -> String {
    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | ',' | '='))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}

#[async_trait]
impl InferenceProvider for LlamaCppProvider {
    fn kind(&self) -> BackendKind {
        BackendKind::LlamaCpp
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn discover_models(&self) -> Result<Vec<ModelProfile>, CoreError> {
        let body = self
            .client
            .get_bytes("/v1/models", Duration::from_secs(8))
            .await?;
        let models_resp: LlamaModelsResponse = serde_json::from_slice(&body)?;
        let props = self.fetch_props().await;
        let n_ctx_trained = props
            .as_ref()
            .and_then(|p| p.default_generation_settings.as_ref())
            .and_then(|s| s.n_ctx);

        let profiles = models_resp
            .data
            .into_iter()
            .map(|entry| {
                let size_bytes = entry.meta.as_ref().and_then(|m| m.size).unwrap_or(0);
                let params = estimate_params_billions(&entry.id, size_bytes);
                ModelProfile {
                    name: entry.id,
                    backend: BackendKind::LlamaCpp,
                    param_billions: params,
                    quantization: None,
                    size_mib: size_bytes / (1024 * 1024),
                    max_ctx_trained: n_ctx_trained,
                    class: ModelClass::from_params_billions(params),
                    supports_tools: true,
                }
            })
            .collect();

        Ok(profiles)
    }

    async fn stream_chat(
        &self,
        req: ChatRequest,
    ) -> Result<mpsc::Receiver<Result<StreamEvent, CoreError>>, CoreError> {
        let body_bytes = {
            let payload = build_llama_payload(&req, true, None);
            serde_json::to_vec(&payload)?
        };
        let model_name = req.model;
        let mut stream = self
            .client
            .post_json_stream("/v1/chat/completions", &body_bytes)
            .await?;

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let started = Instant::now();
            let mut ttft_ms: Option<u64> = None;
            let mut buf = Vec::with_capacity(4096);
            let mut final_stats: Option<InferenceStats> = None;
            let mut tool_acc = ToolCallAccumulator::default();
            let mut done = false;

            while let Some(chunk_res) = stream.recv().await {
                let bytes = match chunk_res {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);

                let mut pending_events = Vec::new();
                let parse_res = for_each_complete_line(&mut buf, MAX_STREAM_LINE_BYTES, |line| {
                    if done {
                        return Ok(());
                    }
                    let outcomes =
                        parse_sse_line(line, &model_name, started, &mut ttft_ms, &mut tool_acc)?;
                    for outcome in outcomes {
                        match outcome {
                            SseOutcome::ReasoningDelta(t) => {
                                pending_events.push(StreamEvent::ReasoningDelta(t));
                            }
                            SseOutcome::Delta(t) => pending_events.push(StreamEvent::Delta(t)),
                            SseOutcome::ToolCallDelta {
                                index,
                                id,
                                name,
                                arguments_delta,
                            } => {
                                pending_events.push(StreamEvent::ToolCallDelta {
                                    index,
                                    id,
                                    name,
                                    arguments_delta,
                                });
                            }
                            SseOutcome::Stats(stats) => final_stats = Some(stats),
                            SseOutcome::DoneMarker => {
                                done = true;
                            }
                        }
                    }
                    Ok(())
                });

                if let Err(e) = parse_res {
                    let _ = tx.send(Err(e)).await;
                    return;
                }

                for ev in pending_events {
                    if tx.send(Ok(ev)).await.is_err() {
                        return;
                    }
                }

                if done {
                    let assembled = tool_acc.take_all();
                    if !assembled.is_empty()
                        && tx
                            .send(Ok(StreamEvent::ToolCallsReady(assembled)))
                            .await
                            .is_err()
                    {
                        return;
                    }
                    let stats = final_stats.take().unwrap_or(InferenceStats {
                        model: model_name.clone(),
                        backend: BackendKind::LlamaCpp,
                        ttft_ms: ttft_ms.unwrap_or(0),
                        prompt_tokens: 0,
                        prompt_eval_ms: 0,
                        decode_tokens: 0,
                        decode_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                        cache_hit_tokens: None,
                    });
                    let _ = tx.send(Ok(StreamEvent::Done(stats))).await;
                    return;
                }
            }

            let assembled = tool_acc.take_all();
            if !assembled.is_empty() {
                let _ = tx.send(Ok(StreamEvent::ToolCallsReady(assembled))).await;
            }
            if let Some(stats) = final_stats {
                let _ = tx.send(Ok(StreamEvent::Done(stats))).await;
            }
        });

        Ok(rx)
    }

    async fn warmup(&self, req: ChatRequest) -> Result<(), CoreError> {
        let body_bytes = {
            let payload = build_llama_payload(&req, false, Some(1));
            serde_json::to_vec(&payload)?
        };
        let _ = self
            .client
            .post_json_bytes("/v1/chat/completions", &body_bytes, Duration::from_secs(30))
            .await?;
        Ok(())
    }

    async fn erase_slot(&self, slot_id: i32) -> Result<(), CoreError> {
        let path = format!("/slots/{slot_id}?action=erase");
        let _ = self
            .client
            .post_json_bytes(&path, b"{}", Duration::from_secs(5))
            .await?;
        Ok(())
    }

    async fn unload_model(&self, model: &str) -> Result<(), CoreError> {
        let body = serde_json::to_vec(&serde_json::json!({ "model": model }))?;
        let _ = self
            .client
            .post_json_bytes("/models/unload", &body, Duration::from_secs(5))
            .await;
        let _ = self.erase_slot(0).await;
        Ok(())
    }
}

fn build_llama_payload<'a>(
    req: &'a ChatRequest,
    stream: bool,
    max_tokens_override: Option<u32>,
) -> LlamaChatRequest<'a> {
    let chat_template_kwargs =
        if req.reasoning_effort.is_none() && req.chat_template_kwargs.is_empty() {
            None
        } else {
            let mut map = serde_json::Map::new();
            if let Some(effort) = req.reasoning_effort {
                map.insert(
                    "enable_thinking".to_string(),
                    serde_json::Value::Bool(effort != ReasoningEffort::Off),
                );
                map.insert(
                    "preserve_thinking".to_string(),
                    serde_json::Value::Bool(req.preserve_thinking),
                );
            }
            for (k, v) in &req.chat_template_kwargs {
                map.insert(k.clone(), v.clone());
            }
            Some(map)
        };

    let tools_raw = req.tools_raw_json.as_deref();
    let tools_fallback: &'a [serde_json::Value] = if tools_raw.is_none() {
        req.tools.as_slice()
    } else {
        &[]
    };

    LlamaChatRequest {
        model: &req.model,
        messages: req.messages.iter().map(to_llama_message).collect(),
        stream,
        cache_prompt: req.cache_prompt,
        id_slot: req.id_slot,
        reasoning_effort: req.reasoning_effort.map(reasoning_str),
        chat_template_kwargs,
        temperature: req.sampling.temperature,
        top_p: req.sampling.top_p,
        top_k: req.sampling.top_k,
        presence_penalty: req.sampling.presence_penalty,
        min_p: req.sampling.min_p,
        repeat_penalty: req.sampling.repeat_penalty,
        max_tokens: max_tokens_override.or(req.sampling.max_tokens),
        tools_raw,
        tools: tools_fallback,
        tool_choice: req.tool_choice.as_ref(),
        response_format: req.response_format.as_ref(),
        grammar: req.grammar.as_deref(),
        stop: &req.stop,
        stream_options: if stream {
            Some(LlamaStreamOptions {
                include_usage: true,
            })
        } else {
            None
        },
    }
}

const fn reasoning_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
    }
}

fn to_llama_message(msg: &ChatMessage) -> LlamaChatMessage<'_> {
    let tool_calls = msg
        .tool_calls
        .iter()
        .map(|tc| LlamaOutgoingToolCall {
            id: &tc.id,
            kind: "function",
            function: LlamaOutgoingFunction {
                name: &tc.name,
                arguments: &tc.arguments,
            },
        })
        .collect();

    LlamaChatMessage {
        role: &msg.role,
        content: &msg.content,
        reasoning_content: msg.reasoning_content.as_deref(),
        tool_call_id: msg.tool_call_id.as_deref(),
        tool_calls,
    }
}

#[derive(Debug, Default)]
struct PartialToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct ToolCallAccumulator {
    calls: BTreeMap<usize, PartialToolCall>,
}

impl ToolCallAccumulator {
    fn push(
        &mut self,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        args_delta: Option<&str>,
    ) {
        let entry = self.calls.entry(index).or_default();
        if let Some(id_val) = id
            && !id_val.is_empty()
        {
            entry.id = Some(id_val.to_string());
        }
        if let Some(name_val) = name
            && !name_val.is_empty()
        {
            entry.name.push_str(name_val);
        }
        if let Some(arg_val) = args_delta {
            entry.arguments.push_str(arg_val);
        }
    }

    fn take_all(&mut self) -> Vec<ToolCall> {
        let taken = std::mem::take(&mut self.calls);
        taken
            .into_iter()
            .filter(|(_, p)| !p.name.is_empty())
            .map(|(idx, p)| ToolCall {
                id: p.id.unwrap_or_else(|| format!("call_{idx}")),
                name: p.name,
                arguments: p.arguments,
            })
            .collect()
    }
}

#[derive(Debug, Deserialize)]
struct LlamaModelsResponse {
    #[serde(default)]
    data: Vec<LlamaModelEntry>,
}

#[derive(Debug, Deserialize)]
struct LlamaModelEntry {
    id: String,
    #[serde(default)]
    meta: Option<LlamaModelMeta>,
}

#[derive(Debug, Deserialize)]
struct LlamaModelMeta {
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct LlamaPropsResponse {
    default_generation_settings: Option<LlamaGenSettings>,
    total_slots: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct LlamaGenSettings {
    n_ctx: Option<u32>,
}

#[derive(Debug, Serialize)]
struct LlamaChatRequest<'a> {
    model: &'a str,
    messages: Vec<LlamaChatMessage<'a>>,
    stream: bool,
    cache_prompt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    id_slot: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    presence_penalty: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(rename = "tools", skip_serializing_if = "Option::is_none")]
    tools_raw: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "<[serde_json::Value]>::is_empty")]
    tools: &'a [serde_json::Value],
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<&'a serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grammar: Option<&'a str>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<LlamaStreamOptions>,
}

#[derive(Debug, Serialize)]
struct LlamaChatMessage<'a> {
    role: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<LlamaOutgoingToolCall<'a>>,
}

#[derive(Debug, Serialize)]
struct LlamaOutgoingToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: LlamaOutgoingFunction<'a>,
}

#[derive(Debug, Serialize)]
struct LlamaOutgoingFunction<'a> {
    name: &'a str,
    arguments: &'a str,
}

#[derive(Debug, Serialize)]
struct LlamaStreamOptions {
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct LlamaSseChunk {
    #[serde(default)]
    choices: Vec<LlamaSseChoice>,
    #[serde(default)]
    usage: Option<LlamaUsage>,
    #[serde(default)]
    timings: Option<LlamaTimings>,
}

#[derive(Debug, Deserialize)]
struct LlamaSseChoice {
    #[serde(default)]
    delta: Option<LlamaSseDelta>,
}

#[derive(Debug, Deserialize)]
struct LlamaSseDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<LlamaSseToolCallDelta>,
}

#[derive(Debug, Deserialize)]
struct LlamaSseToolCallDelta {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<LlamaSseFunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct LlamaSseFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LlamaUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct LlamaTimings {
    prompt_n: Option<u32>,
    prompt_ms: Option<f64>,
    predicted_n: Option<u32>,
    predicted_ms: Option<f64>,
    cache_n: Option<u32>,
}

#[derive(Debug, PartialEq)]
enum SseOutcome {
    ReasoningDelta(String),
    Delta(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: String,
    },
    Stats(InferenceStats),
    DoneMarker,
}

fn parse_sse_line(
    line: &str,
    model_name: &str,
    started: Instant,
    ttft_ms: &mut Option<u64>,
    tool_acc: &mut ToolCallAccumulator,
) -> Result<Vec<SseOutcome>, CoreError> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(Vec::new());
    }
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(Vec::new());
    };
    let payload = data.trim();
    if payload == "[DONE]" {
        return Ok(vec![SseOutcome::DoneMarker]);
    }

    let chunk: LlamaSseChunk = serde_json::from_str(payload)?;
    let mut outcomes = Vec::new();

    if let Some(choice) = chunk.choices.first()
        && let Some(delta) = choice.delta.as_ref()
    {
        if let Some(reasoning) = delta.reasoning_content.as_ref()
            && !reasoning.is_empty()
        {
            if ttft_ms.is_none() {
                *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            outcomes.push(SseOutcome::ReasoningDelta(reasoning.clone()));
        }

        if let Some(text) = delta.content.as_ref()
            && !text.is_empty()
        {
            if ttft_ms.is_none() {
                *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            outcomes.push(SseOutcome::Delta(text.clone()));
        }

        for tc in &delta.tool_calls {
            let fn_name = tc.function.as_ref().and_then(|f| f.name.as_deref());
            let fn_args = tc.function.as_ref().and_then(|f| f.arguments.as_deref());
            tool_acc.push(tc.index, tc.id.as_deref(), fn_name, fn_args);
            if ttft_ms.is_none() {
                *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            outcomes.push(SseOutcome::ToolCallDelta {
                index: tc.index,
                id: tc.id.clone(),
                name: fn_name.map(ToString::to_string),
                arguments_delta: fn_args.unwrap_or_default().to_string(),
            });
        }
    }

    if chunk.timings.is_some() || chunk.usage.is_some() {
        let t = chunk.timings.as_ref();
        let u = chunk.usage.as_ref();
        let stats = InferenceStats {
            model: model_name.to_string(),
            backend: BackendKind::LlamaCpp,
            ttft_ms: ttft_ms.unwrap_or(0),
            prompt_tokens: t
                .and_then(|v| v.prompt_n)
                .or_else(|| u.and_then(|v| v.prompt_tokens))
                .unwrap_or(0),
            prompt_eval_ms: t
                .and_then(|v| v.prompt_ms)
                .map(|v| v.round() as u64)
                .unwrap_or(0),
            decode_tokens: t
                .and_then(|v| v.predicted_n)
                .or_else(|| u.and_then(|v| v.completion_tokens))
                .unwrap_or(0),
            decode_ms: t
                .and_then(|v| v.predicted_ms)
                .map(|v| v.round() as u64)
                .unwrap_or(0),
            cache_hit_tokens: t.and_then(|v| v.cache_n),
        };
        outcomes.push(SseOutcome::Stats(stats));
    }

    Ok(outcomes)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use wisp_proto::SamplingParams;

    use super::*;
    use crate::inference::pre_serialize_tools;

    #[test]
    fn parses_llamacpp_sse_reasoning_tool_calls_timings_and_done()
    -> Result<(), Box<dyn std::error::Error>> {
        let started = Instant::now();
        let mut ttft = None;
        let mut acc = ToolCallAccumulator::default();

        let think_line = r#"data: {"choices":[{"delta":{"reasoning_content":"checking "}}]}"#;
        assert_eq!(
            parse_sse_line(think_line, "qwen4.gguf", started, &mut ttft, &mut acc)?,
            vec![SseOutcome::ReasoningDelta("checking ".to_string())]
        );

        let tc1 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"edit_file","arguments":"{\"path\":\"a.rs\""}}]}}]}"#;
        let tc2 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":",\"blocks\":[]}"}}]}}]}"#;
        let _ = parse_sse_line(tc1, "qwen4.gguf", started, &mut ttft, &mut acc)?;
        let _ = parse_sse_line(tc2, "qwen4.gguf", started, &mut ttft, &mut acc)?;

        let assembled = acc.take_all();
        assert_eq!(assembled.len(), 1);
        assert_eq!(assembled[0].id, "call_1");
        assert_eq!(assembled[0].name, "edit_file");
        assert_eq!(assembled[0].arguments, "{\"path\":\"a.rs\",\"blocks\":[]}");

        let delta_line = r#"data: {"choices":[{"delta":{"content":"fn main"}}]}"#;
        assert_eq!(
            parse_sse_line(delta_line, "qwen4.gguf", started, &mut ttft, &mut acc)?,
            vec![SseOutcome::Delta("fn main".to_string())]
        );
        assert!(ttft.is_some());

        let timing_line = r#"data: {"choices":[],"timings":{"prompt_n":200,"prompt_ms":140.2,"predicted_n":32,"predicted_ms":800.0,"cache_n":160}}"#;
        let outcomes = parse_sse_line(timing_line, "qwen4.gguf", started, &mut ttft, &mut acc)?;
        match outcomes.as_slice() {
            [SseOutcome::Stats(stats)] => {
                assert_eq!(stats.prompt_tokens, 200);
                assert_eq!(stats.prompt_eval_ms, 140);
                assert_eq!(stats.decode_tokens, 32);
                assert_eq!(stats.decode_ms, 800);
                assert_eq!(stats.cache_hit_tokens, Some(160));
            }
            other => return Err(format!("unexpected outcome: {other:?}").into()),
        }

        assert_eq!(
            parse_sse_line("data: [DONE]", "qwen4.gguf", started, &mut ttft, &mut acc)?,
            vec![SseOutcome::DoneMarker]
        );
        Ok(())
    }

    #[test]
    fn serializes_slot_pinning_reasoning_raw_tools_and_grammar_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"read_file"}})];
        let raw_tools = pre_serialize_tools(&tools);
        let req = ChatRequest {
            model: "qwen4-35b-a3b".to_string(),
            messages: Arc::from([ChatMessage::system("sys"), ChatMessage::user("hi")]),
            num_ctx: 12288,
            num_thread: 5,
            keep_alive: None,
            id_slot: Some(0),
            cache_prompt: true,
            reasoning_effort: Some(ReasoningEffort::Off),
            preserve_thinking: true,
            sampling: SamplingParams {
                temperature: 0.7,
                top_p: 0.80,
                top_k: 20,
                presence_penalty: 1.5,
                min_p: Some(0.05),
                repeat_penalty: Some(1.05),
                max_tokens: Some(128),
            },
            tools: Arc::new(tools),
            tools_raw_json: raw_tools,
            tool_choice: None,
            response_format: None,
            grammar: Some("root ::= \"ok\"".to_string()),
            stop: vec!["</tool_call>".to_string()],
            chat_template_kwargs: BTreeMap::new(),
        };
        let payload = build_llama_payload(&req, true, None);
        let json = serde_json::to_value(&payload)?;
        assert_eq!(json["id_slot"], 0);
        assert_eq!(json["cache_prompt"], true);
        assert_eq!(json["reasoning_effort"], "off");
        assert_eq!(json["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(json["chat_template_kwargs"]["preserve_thinking"], true);
        assert_eq!(json["presence_penalty"], 1.5);
        assert_eq!(json["top_k"], 20);
        assert_eq!(json["grammar"], "root ::= \"ok\"");
        assert_eq!(json["tools"][0]["function"]["name"], "read_file");
        Ok(())
    }

    #[test]
    fn builds_taskset_llama_server_launch_command() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = LlamaServerConfig::primary_default();
        cfg.model = Some("/models/qwen4.gguf".to_string());
        cfg.lazy_mode = true;
        cfg.extra_args = vec!["--jinja".to_string()];

        let (prog, args) = build_llama_server_argv(&cfg, &[0, 1, 2, 3, 4], 5, 12288)?;
        let rendered = format_launch_command(&prog, &args);
        assert!(rendered.contains("-m /models/qwen4.gguf"));
        assert!(rendered.contains("-t 5"));
        assert!(rendered.contains("-c 12288"));
        assert!(rendered.contains("-fa on"));
        assert!(rendered.contains("-ctk q8_0"));
        assert!(rendered.contains("--lazy-mode on"));
        assert!(rendered.contains("--jinja"));
        if cfg!(target_os = "linux") {
            assert!(!rendered.contains("--port"));
            assert!(cfg.endpoint_url().starts_with("unix://"));
        } else {
            assert!(rendered.contains("--port 8080"));
        }

        let mut tcp_cfg = cfg;
        tcp_cfg.host = "127.0.0.1".to_string();
        let (_, tcp_args) = build_llama_server_argv(&tcp_cfg, &[], 4, 4096)?;
        assert!(tcp_args.windows(2).any(|w| w == ["--port", "8080"]));
        assert_eq!(tcp_cfg.endpoint_url(), "http://127.0.0.1:8080");

        tcp_cfg.host = "0.0.0.0".to_string();
        let (_, all_if_args) = build_llama_server_argv(&tcp_cfg, &[], 4, 4096)?;
        assert!(all_if_args.windows(2).any(|w| w == ["--host", "0.0.0.0"]));
        assert_eq!(tcp_cfg.endpoint_url(), "http://127.0.0.1:8080");
        Ok(())
    }
}
