//! Ollama HTTP streaming and model metadata discovery adapter over `hyper`-backed [`LocalHttpClient`].

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use wisp_proto::{BackendKind, InferenceStats, ModelClass, ModelProfile};

use super::local_http::LocalHttpClient;
use super::{
    ChatRequest, InferenceProvider, MAX_STREAM_LINE_BYTES, StreamEvent, estimate_params_billions,
    for_each_complete_line, parse_param_billions,
};
use crate::error::CoreError;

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
    pub fn new(base_url: impl Into<String>) -> Result<Self, CoreError> {
        Self::with_options(base_url, OllamaProviderOptions::default())
    }

    /// Construct an Ollama provider with custom headers and endpoint path overrides.
    pub fn with_options(
        base_url: impl Into<String>,
        opts: OllamaProviderOptions,
    ) -> Result<Self, CoreError> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let client =
            LocalHttpClient::with_headers(&base_url, Duration::from_secs(5), &opts.headers)?;
        Ok(Self {
            client,
            base_url,
            opts,
        })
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

    async fn discover_models(&self) -> Result<Vec<ModelProfile>, CoreError> {
        let bytes = self
            .client
            .get_bytes(&self.opts.models_path, Duration::from_secs(8))
            .await?;
        let tags: OllamaTagsResponse = serde_json::from_slice(&bytes)?;
        let mut profiles = Vec::with_capacity(tags.models.len());
        for entry in tags.models {
            let show = self.fetch_show_metadata(&entry.name).await;
            let mut profile = build_model_profile(&entry, show.as_ref());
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
    ) -> Result<mpsc::Receiver<Result<StreamEvent, CoreError>>, CoreError> {
        let body = {
            let payload = OllamaChatRequest {
                model: &req.model,
                messages: req
                    .messages
                    .iter()
                    .map(|m| OllamaChatMessage {
                        role: &m.role,
                        content: &m.content,
                    })
                    .collect(),
                stream: true,
                keep_alive: req.keep_alive.as_deref(),
                options: OllamaChatOptions {
                    num_ctx: req.num_ctx,
                    num_thread: req.num_thread,
                    temperature: req.sampling.temperature,
                    top_p: req.sampling.top_p,
                    top_k: req.sampling.top_k,
                },
            };
            serde_json::to_vec(&payload)?
        };

        let mut stream = self
            .client
            .post_json_stream(&self.opts.chat_path, &body)
            .await?;
        let (tx, rx) = mpsc::channel(64);
        let model_name = req.model;
        tokio::spawn(async move {
            let started = Instant::now();
            let mut ttft_ms: Option<u64> = None;
            let mut buf = Vec::with_capacity(4096);

            while let Some(chunk_res) = stream.recv().await {
                let bytes = match chunk_res {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);

                let mut pending = Vec::new();
                let res = for_each_complete_line(&mut buf, MAX_STREAM_LINE_BYTES, |line| {
                    if line.trim().is_empty() {
                        return Ok(());
                    }
                    let events = parse_ollama_chat_line(line, &model_name, started, &mut ttft_ms)?;
                    pending.extend(events);
                    Ok(())
                });

                if let Err(e) = res {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
                for ev in pending {
                    if tx.send(Ok(ev)).await.is_err() {
                        return;
                    }
                }
            }

            if !buf.is_empty()
                && let Ok(tail) = std::str::from_utf8(&buf)
                && !tail.trim().is_empty()
                && let Ok(events) =
                    parse_ollama_chat_line(tail.trim(), &model_name, started, &mut ttft_ms)
            {
                for ev in events {
                    let _ = tx.send(Ok(ev)).await;
                }
            }
        });

        Ok(rx)
    }

    async fn unload_model(&self, model: &str) -> Result<(), CoreError> {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": model,
            "messages": [],
            "stream": false,
            "keep_alive": 0
        }))?;
        let _ = self
            .client
            .post_json_bytes(&self.opts.chat_path, &body, Duration::from_secs(5))
            .await;
        Ok(())
    }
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

#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: Vec<OllamaChatMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<&'a str>,
    options: OllamaChatOptions,
}

#[derive(Debug, Serialize)]
struct OllamaChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Serialize)]
struct OllamaChatOptions {
    num_ctx: u32,
    num_thread: usize,
    temperature: f32,
    top_p: f32,
    top_k: u32,
}

#[derive(Debug, Deserialize)]
struct OllamaChatStreamChunk {
    #[serde(default)]
    message: Option<OllamaChunkMessage>,
    #[serde(default)]
    done: bool,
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
}

fn build_model_profile(entry: &OllamaTagEntry, show: Option<&OllamaShowResponse>) -> ModelProfile {
    let details = show
        .and_then(|s| s.details.as_ref())
        .or(entry.details.as_ref());

    let param_billions = details
        .and_then(|d| d.parameter_size.as_deref())
        .and_then(parse_param_billions)
        .unwrap_or_else(|| estimate_params_billions(&entry.name, entry.size));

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
        param_billions,
        quantization,
        size_mib: entry.size / (1024 * 1024),
        max_ctx_trained,
        class: ModelClass::from_params_billions(param_billions),
        supports_tools,
    }
}

fn parse_ollama_chat_line(
    line: &str,
    model_name: &str,
    started: Instant,
    ttft_ms: &mut Option<u64>,
) -> Result<Vec<StreamEvent>, CoreError> {
    let chunk: OllamaChatStreamChunk = serde_json::from_str(line)?;
    if let Some(err) = chunk.error {
        return Err(CoreError::Inference(err));
    }

    let mut events = Vec::new();
    if let Some(msg) = chunk.message
        && !msg.content.is_empty()
    {
        if ttft_ms.is_none() {
            *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        }
        events.push(StreamEvent::Delta(msg.content));
    }

    if chunk.done {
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
            "model_info": { "qwen2.context_length": 32768 },
            "capabilities": ["completion", "tools"]
        }"#;
        let tags: OllamaTagsResponse = serde_json::from_str(tags_json)?;
        let show: OllamaShowResponse = serde_json::from_str(show_json)?;
        let profile = build_model_profile(&tags.models[0], Some(&show));

        assert_eq!(profile.name, "qwen3.5:4b-q4_K_M");
        assert_eq!(profile.class, ModelClass::Small);
        assert_eq!(profile.size_mib, 3300);
        assert_eq!(profile.max_ctx_trained, Some(32768));
        assert!(profile.supports_tools);
        Ok(())
    }

    #[test]
    fn parses_ollama_streaming_deltas_and_stats() -> Result<(), Box<dyn std::error::Error>> {
        let started = Instant::now();
        let mut ttft = None;

        let line1 = r#"{"model":"qwen2.5:1.5b","message":{"role":"assistant","content":"Hello"},"done":false}"#;
        let ev1 = parse_ollama_chat_line(line1, "qwen2.5:1.5b", started, &mut ttft)?;
        assert_eq!(ev1, vec![StreamEvent::Delta("Hello".to_string())]);
        assert!(ttft.is_some());

        let line2 = r#"{"model":"qwen2.5:1.5b","message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":120,"prompt_eval_duration":250000000,"eval_count":40,"eval_duration":1000000000}"#;
        let ev2 = parse_ollama_chat_line(line2, "qwen2.5:1.5b", started, &mut ttft)?;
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
}
