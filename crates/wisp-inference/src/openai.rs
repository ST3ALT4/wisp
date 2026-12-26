//! Generic OpenAI-compatible HTTP/HTTPS/UDS inference provider (vLLM, LM Studio, OpenRouter, LiteLLM, OpenAI, custom servers).

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::sync::mpsc;
use wisp_proto::{BackendKind, ModelProfile, ReasoningEffort};

use super::local_http::LocalHttpClient;
use super::openai_sse::spawn_openai_sse_stream;
use super::{
    ChatMessage, ChatRequest, InferenceProvider, StreamEvent, class_of, estimate_params_billions,
};
use crate::InferenceError;
use wisp_config::BackendCapabilitiesConfig;

/// Configuration parameters customizing [`OpenAiProvider`] endpoint paths and dialect behavior.
#[derive(Debug, Clone)]
pub struct OpenAiProviderOptions {
    /// Relative chat completions path (e.g., `"/v1/chat/completions"` or `"/chat/completions"`).
    pub chat_path: String,
    /// Relative model listing path (e.g., `"/v1/models"` or `"/models"`).
    pub models_path: String,
    /// Relative health check path.
    pub health_path: String,
    /// Optional fallback model identifier when `/models` is unavailable or returns empty.
    pub configured_model: Option<String>,
    /// Protocol dialect capabilities.
    pub capabilities: BackendCapabilitiesConfig,
    /// Default HTTP headers attached to every request (including `Authorization` if configured).
    pub headers: BTreeMap<String, String>,
}

impl Default for OpenAiProviderOptions {
    fn default() -> Self {
        Self {
            chat_path: "/v1/chat/completions".to_string(),
            models_path: "/v1/models".to_string(),
            health_path: "/v1/models".to_string(),
            configured_model: None,
            capabilities: BackendCapabilitiesConfig::default(),
            headers: BTreeMap::new(),
        }
    }
}

/// Inference provider speaking standard OpenAI-compatible HTTP/HTTPS/UDS JSON + SSE.
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    client: LocalHttpClient,
    base_url: String,
    opts: OpenAiProviderOptions,
}

impl OpenAiProvider {
    /// Construct an OpenAI-compatible provider with default paths and no custom headers.
    pub fn new(base_url: impl Into<String>) -> Result<Self, InferenceError> {
        Self::with_options(base_url, OpenAiProviderOptions::default())
    }

    /// Construct an OpenAI-compatible provider with custom headers, paths, and capabilities.
    pub fn with_options(
        base_url: impl Into<String>,
        opts: OpenAiProviderOptions,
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
}

#[async_trait]
impl InferenceProvider for OpenAiProvider {
    fn kind(&self) -> BackendKind {
        BackendKind::OpenAi
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn served_models(&self) -> Result<Option<Vec<String>>, InferenceError> {
        match self
            .client
            .get_bytes(&self.opts.models_path, Duration::from_secs(8))
            .await
        {
            Ok(body) => {
                let parsed: OpenAiModelsResponse = serde_json::from_slice(&body)?;
                let names: Vec<String> = parsed.data.into_iter().map(|m| m.id).collect();
                Ok((!names.is_empty()).then_some(names))
            }
            Err(err @ InferenceError::Http(_)) => Err(err),
            // It answered, but not with a list.
            Err(_) => Ok(None),
        }
    }

    async fn discover_models(&self) -> Result<Vec<ModelProfile>, InferenceError> {
        let supports_tools = self.opts.capabilities.supports_tools;
        match self
            .client
            .get_bytes(&self.opts.models_path, Duration::from_secs(8))
            .await
        {
            Ok(body) => {
                let parsed: OpenAiModelsResponse = serde_json::from_slice(&body)?;
                let mut profiles: Vec<ModelProfile> = parsed
                    .data
                    .into_iter()
                    .map(|entry| {
                        let size_bytes = entry.meta.as_ref().and_then(|m| m.size).unwrap_or(0);
                        let params = estimate_params_billions(&entry.id, size_bytes);
                        let context = entry.context();
                        ModelProfile {
                            name: entry.id,
                            backend: BackendKind::OpenAi,
                            param_billions: params.unwrap_or_default(),
                            quantization: None,
                            size_mib: size_bytes / (1024 * 1024),
                            max_ctx_trained: context,
                            served_ctx: context,
                            ctx_mib_per_1k: None,
                            fits_ctx: None,
                            class: class_of(params),
                            supports_tools,
                        }
                    })
                    .collect();
                if profiles.is_empty()
                    && let Some(ref fallback) = self.opts.configured_model
                {
                    profiles.push(synthetic_profile(fallback, supports_tools));
                }
                Ok(profiles)
            }
            // Nobody answered: the server is down, whatever the config says it serves.
            Err(err @ InferenceError::Http(_)) => Err(err),
            Err(err) => {
                // Some OpenAI-compatible proxy gateways omit `/models`; synthesize a profile when `backend.model` is known.
                if let Some(ref fallback) = self.opts.configured_model {
                    Ok(vec![synthetic_profile(fallback, supports_tools)])
                } else {
                    Err(err)
                }
            }
        }
    }

    async fn stream_chat(
        &self,
        req: ChatRequest,
    ) -> Result<mpsc::Receiver<Result<StreamEvent, InferenceError>>, InferenceError> {
        let body_bytes = {
            let payload = build_openai_payload(&req, &self.opts.capabilities, true, None);
            serde_json::to_vec(&payload)?
        };
        let model_name = req.model;
        let stream = self
            .client
            .post_json_stream(&self.opts.chat_path, &body_bytes)
            .await?;
        Ok(spawn_openai_sse_stream(
            stream,
            model_name,
            BackendKind::OpenAi,
        ))
    }

    async fn warmup(&self, req: ChatRequest) -> Result<Option<u32>, InferenceError> {
        let body_bytes = {
            let payload = build_openai_payload(&req, &self.opts.capabilities, false, Some(1));
            serde_json::to_vec(&payload)?
        };
        let reply = self
            .client
            .post_json_bytes(&self.opts.chat_path, &body_bytes, crate::WARMUP_TIMEOUT)
            .await?;
        Ok(crate::reply_prompt_tokens(&reply))
    }
}

fn synthetic_profile(model: &str, supports_tools: bool) -> ModelProfile {
    let params = estimate_params_billions(model, 0);
    ModelProfile {
        name: model.to_string(),
        backend: BackendKind::OpenAi,
        param_billions: params.unwrap_or_default(),
        quantization: None,
        size_mib: 0,
        max_ctx_trained: None,
        served_ctx: None,
        ctx_mib_per_1k: None,
        fits_ctx: None,
        class: class_of(params),
        supports_tools,
    }
}

pub(crate) fn build_openai_payload<'a>(
    req: &'a ChatRequest,
    caps: &BackendCapabilitiesConfig,
    stream: bool,
    max_tokens_override: Option<u32>,
) -> OpenAiChatRequest<'a> {
    let send_llama = caps.send_llama_fields.unwrap_or(false);
    let send_reasoning = caps.send_reasoning_effort.unwrap_or_else(|| {
        req.reasoning_effort
            .is_some_and(|e| e != ReasoningEffort::Off)
    });

    let reasoning_effort = if send_reasoning {
        req.reasoning_effort.map(reasoning_str)
    } else {
        None
    };

    let chat_template_kwargs =
        if req.chat_template_kwargs.is_empty() && (!send_llama || req.reasoning_effort.is_none()) {
            None
        } else {
            let mut map = serde_json::Map::new();
            if send_llama && let Some(effort) = req.reasoning_effort {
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
            (!map.is_empty()).then_some(map)
        };

    let (tools_raw, tools_fallback): (Option<&'a RawValue>, &'a [serde_json::Value]) =
        if caps.supports_tools {
            let raw = req.tools_raw_json.as_deref();
            let fallback = if raw.is_none() {
                req.tools.as_slice()
            } else {
                &[]
            };
            (raw, fallback)
        } else {
            (None, &[])
        };

    OpenAiChatRequest {
        model: &req.model,
        messages: req
            .messages
            .iter()
            .map(|m| to_openai_message(m, send_llama))
            .collect(),
        stream,
        cache_prompt: send_llama.then_some(req.cache_prompt),
        id_slot: if send_llama { req.id_slot } else { None },
        reasoning_effort,
        chat_template_kwargs,
        temperature: req.sampling.temperature,
        top_p: req.sampling.top_p,
        top_k: if send_llama {
            Some(req.sampling.top_k)
        } else {
            None
        },
        presence_penalty: (req.sampling.presence_penalty != 0.0)
            .then_some(req.sampling.presence_penalty),
        min_p: if send_llama { req.sampling.min_p } else { None },
        repeat_penalty: if send_llama {
            req.sampling.repeat_penalty
        } else {
            None
        },
        max_tokens: max_tokens_override.or(req.sampling.max_tokens),
        tools_raw,
        tools: tools_fallback,
        tool_choice: if caps.supports_tools {
            req.tool_choice.as_ref()
        } else {
            None
        },
        response_format: req.response_format.as_ref(),
        grammar: if send_llama {
            req.grammar.as_deref()
        } else {
            None
        },
        stop: &req.stop,
        stream_options: stream.then_some(OpenAiStreamOptions {
            include_usage: true,
        }),
    }
}

const fn reasoning_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
    }
}

fn to_openai_message(msg: &ChatMessage, include_reasoning: bool) -> OpenAiChatMessage<'_> {
    let tool_calls = msg
        .tool_calls
        .iter()
        .map(|tc| OpenAiOutgoingToolCall {
            id: &tc.id,
            kind: "function",
            function: OpenAiOutgoingFunction {
                name: &tc.name,
                arguments: &tc.arguments,
            },
        })
        .collect();

    OpenAiChatMessage {
        role: &msg.role,
        content: &msg.content,
        reasoning_content: if include_reasoning {
            msg.reasoning_content.as_deref()
        } else {
            None
        },
        tool_call_id: msg.tool_call_id.as_deref(),
        tool_calls,
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsResponse {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelEntry {
    id: String,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    max_model_len: Option<u32>,
    #[serde(default)]
    meta: Option<OpenAiModelMeta>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelMeta {
    size: Option<u64>,
    n_ctx: Option<u32>,
}

impl OpenAiModelEntry {
    /// The context length, under the names that common servers give it.
    fn context(&self) -> Option<u32> {
        self.context_length
            .or(self.context_window)
            .or(self.max_model_len)
            .or_else(|| self.meta.as_ref()?.n_ctx)
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct OpenAiChatRequest<'a> {
    model: &'a str,
    messages: Vec<OpenAiChatMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    id_slot: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    temperature: f32,
    top_p: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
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
    stream_options: Option<OpenAiStreamOptions>,
}

#[derive(Debug, Serialize)]
struct OpenAiChatMessage<'a> {
    role: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<OpenAiOutgoingToolCall<'a>>,
}

#[derive(Debug, Serialize)]
struct OpenAiOutgoingToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiOutgoingFunction<'a>,
}

#[derive(Debug, Serialize)]
struct OpenAiOutgoingFunction<'a> {
    name: &'a str,
    arguments: &'a str,
}

#[derive(Debug, Serialize)]
struct OpenAiStreamOptions {
    include_usage: bool,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use wisp_proto::SamplingParams;

    use super::*;
    use crate::collect_stream_events;

    #[tokio::test]
    async fn only_a_server_that_answers_counts_as_found() -> Result<(), Box<dyn std::error::Error>>
    {
        let opts = || OpenAiProviderOptions {
            configured_model: Some("m".to_string()),
            ..OpenAiProviderOptions::default()
        };
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        let answer = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await?;
            sock.write_all(
                b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            )
            .await
        });
        // No `/models` page: the configured model is used.
        let provider = OpenAiProvider::with_options(&url, opts())?;
        let found = provider.discover_models().await?;
        assert_eq!(found[0].name, "m");
        answer.await??;
        // Without a list, any name may be right.
        assert!(provider.unload_model("m").await.is_err(), "no unload API");
        // Nothing listens there any more: that is an error, not a model.
        assert!(
            OpenAiProvider::with_options(&url, opts())?
                .discover_models()
                .await
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn strict_openai_payload_omits_llama_extensions_by_default()
    -> Result<(), Box<dyn std::error::Error>> {
        let req = ChatRequest {
            model: "gpt-4o-mini".to_string(),
            messages: Arc::new(vec![ChatMessage::system("sys"), ChatMessage::user("hi")]),
            num_ctx: 8192,
            num_thread: Some(4),
            keep_alive: None,
            id_slot: Some(0),
            cache_prompt: true,
            reasoning_effort: Some(ReasoningEffort::Off),
            preserve_thinking: true,
            sampling: SamplingParams {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 0.0,
                min_p: Some(0.05),
                repeat_penalty: Some(1.1),
                max_tokens: Some(64),
            },
            tools: Arc::new(Vec::new()),
            tools_raw_json: None,
            tool_choice: None,
            response_format: None,
            grammar: Some("root ::= \"a\"".to_string()),
            stop: Vec::new(),
            chat_template_kwargs: BTreeMap::new(),
        };
        let payload = build_openai_payload(&req, &BackendCapabilitiesConfig::default(), true, None);
        let json = serde_json::to_value(&payload)?;
        assert!(json.get("id_slot").is_none());
        assert!(json.get("cache_prompt").is_none());
        assert!(json.get("top_k").is_none());
        assert!(json.get("min_p").is_none());
        assert!(json.get("repeat_penalty").is_none());
        assert!(json.get("grammar").is_none());
        assert!(json.get("chat_template_kwargs").is_none());
        assert!(json.get("reasoning_effort").is_none());
        Ok(())
    }

    #[tokio::test]
    async fn openai_provider_sends_bearer_auth_discovers_models_and_streams()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;

        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await?;
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await?;
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(
                    req.contains("Authorization: Bearer secret-tok")
                        || req.contains("authorization: Bearer secret-tok")
                );
                if req.starts_with("GET /v1/models ") {
                    let body = r#"{"data":[{"id":"qwen3-coder:30b","context_length":65536}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    sock.write_all(resp.as_bytes()).await?;
                } else {
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"reasoning\":\"plan\",\"content\":\"hi\"}}]}\n\n",
                        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                        sse.len()
                    );
                    sock.write_all(resp.as_bytes()).await?;
                }
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let mut headers = BTreeMap::new();
        headers.insert("Authorization".to_string(), "Bearer secret-tok".to_string());
        let provider = OpenAiProvider::with_options(
            format!("http://{addr}/v1"),
            OpenAiProviderOptions {
                chat_path: "/chat/completions".to_string(),
                models_path: "/models".to_string(),
                health_path: "/models".to_string(),
                configured_model: Some("qwen3-coder:30b".to_string()),
                capabilities: BackendCapabilitiesConfig::default(),
                headers,
            },
        )?;

        let models = provider.discover_models().await?;
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "qwen3-coder:30b");
        assert_eq!(models[0].served_ctx, Some(65536));
        assert_eq!(models[0].backend, BackendKind::OpenAi);

        let rx = provider
            .stream_chat(ChatRequest {
                model: "qwen3-coder:30b".to_string(),
                messages: Arc::new(vec![ChatMessage::user("hi")]),
                num_ctx: 4096,
                num_thread: Some(4),
                keep_alive: None,
                id_slot: None,
                cache_prompt: false,
                reasoning_effort: Some(ReasoningEffort::Low),
                preserve_thinking: false,
                sampling: SamplingParams::default(),
                tools: Arc::new(Vec::new()),
                tools_raw_json: None,
                tool_choice: None,
                response_format: None,
                grammar: None,
                stop: Vec::new(),
                chat_template_kwargs: BTreeMap::new(),
            })
            .await?;
        let turn = collect_stream_events(rx, true, |_| Ok::<(), InferenceError>(())).await?;
        assert_eq!(turn.reasoning, "plan");
        assert_eq!(turn.text, "hi");
        assert_eq!(turn.stats.as_ref().map(|s| s.prompt_tokens), Some(10));
        server.await??;
        Ok(())
    }
}
