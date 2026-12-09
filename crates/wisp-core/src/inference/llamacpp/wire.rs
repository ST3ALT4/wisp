//! `llama-server` OpenAI-compatible wire metadata types and SSE re-exports.

use serde::Deserialize;
#[cfg(test)]
use wisp_proto::BackendKind;

use super::super::openai::{OpenAiChatRequest, build_openai_payload};
use crate::config::BackendCapabilitiesConfig;
use crate::inference::ChatRequest;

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
    tool_acc: &mut crate::inference::openai_sse::ToolCallAccumulator,
) -> Result<Vec<crate::inference::openai_sse::SseOutcome>, crate::error::CoreError> {
    crate::inference::openai_sse::parse_sse_line(
        line,
        model_name,
        BackendKind::LlamaCpp,
        started,
        ttft_ms,
        tool_acc,
    )
}
