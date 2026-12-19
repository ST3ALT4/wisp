//! `llama-server` OpenAI-compatible wire metadata types and SSE re-exports.

use serde::Deserialize;
#[cfg(test)]
use wisp_proto::BackendKind;

use super::super::openai::{OpenAiChatRequest, build_openai_payload};
use crate::ChatRequest;
use wisp_config::BackendCapabilitiesConfig;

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

/// GGUF facts `llama-server` reports per model in `/v1/models` (`data[].meta`).
#[derive(Debug, Deserialize)]
pub(super) struct LlamaModelMeta {
    /// Weight bytes.
    pub(super) size: Option<u64>,
    /// Total parameter count (all experts for MoE models).
    #[serde(default)]
    pub(super) n_params: Option<u64>,
    /// Context the server is running with (its `-c`).
    #[serde(default)]
    pub(super) n_ctx: Option<u32>,
    /// Context length the model was trained for (not the server's `-c`).
    #[serde(default)]
    pub(super) n_ctx_train: Option<u32>,
}

pub(super) fn build_llama_payload<'a>(
    req: &'a ChatRequest,
    caps: &BackendCapabilitiesConfig,
    stream: bool,
    max_tokens_override: Option<u32>,
) -> OpenAiChatRequest<'a> {
    let effective = BackendCapabilitiesConfig {
        supports_tools: caps.supports_tools,
        send_llama_fields: Some(caps.send_llama_fields.unwrap_or(true)),
        send_reasoning_effort: Some(caps.send_reasoning_effort.unwrap_or(true)),
    };
    build_openai_payload(req, &effective, stream, max_tokens_override)
}

#[cfg(test)]
pub(super) fn parse_llama_sse_line(
    line: &str,
    model_name: &str,
    started: std::time::Instant,
    ttft_ms: &mut Option<u64>,
    tool_acc: &mut crate::openai_sse::ToolCallAccumulator,
) -> Result<Vec<crate::openai_sse::SseOutcome>, crate::InferenceError> {
    crate::openai_sse::parse_sse_line(
        line,
        model_name,
        BackendKind::LlamaCpp,
        started,
        ttft_ms,
        tool_acc,
    )
}
