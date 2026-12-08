//! `llama-server` OpenAI-compatible wire serialization and SSE chunk parser.

use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use wisp_proto::{BackendKind, InferenceStats, ReasoningEffort};

use crate::error::CoreError;
use crate::inference::{ChatMessage, ChatRequest, ToolCall};

pub(super) fn build_llama_payload<'a>(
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
pub(super) struct ToolCallAccumulator {
    calls: BTreeMap<usize, PartialToolCall>,
}

impl ToolCallAccumulator {
    pub(super) fn push(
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

    pub(super) fn take_all(&mut self) -> Vec<ToolCall> {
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
pub(super) struct LlamaModelsResponse {
    #[serde(default)]
    pub(super) data: Vec<LlamaModelEntry>,
}

#[derive(Debug, Deserialize)]
pub(super) struct LlamaModelEntry {
    pub(super) id: String,
    #[serde(default)]
    pub(super) meta: Option<LlamaModelMeta>,
}

#[derive(Debug, Deserialize)]
pub(super) struct LlamaModelMeta {
    pub(super) size: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub(super) struct LlamaPropsResponse {
    pub(super) default_generation_settings: Option<LlamaGenSettings>,
    pub(super) total_slots: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(super) struct LlamaGenSettings {
    pub(super) n_ctx: Option<u32>,
}

#[derive(Debug, Serialize)]
pub(super) struct LlamaChatRequest<'a> {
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
pub(super) enum SseOutcome {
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

pub(super) fn parse_sse_line(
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
