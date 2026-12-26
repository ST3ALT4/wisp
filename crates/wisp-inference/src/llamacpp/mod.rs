//! `llama.cpp` HTTP/UDS server (`llama-server`) streaming, KV slot management, and model discovery adapter.

mod devices;
pub(crate) mod gguf;
pub(crate) mod ownership;
mod running;
mod server;
mod wire;

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::mpsc;
use wisp_proto::{BackendKind, ModelProfile};

pub use crate::leftovers::process_start_time;
pub use devices::{
    ComputeUse, DevicePlan, GpuDevice, GpuOffload, draft_trial_device, known_devices,
    parse_list_devices, plan_devices, probe_devices, refresh_devices,
};
pub use ownership::{ManagedServer, backend_healthy};
pub use running::{RunsOn, runs_on, take_start_notices};
pub use server::{
    LlamaLaunchSpec, SPEC_TYPES, ServerPlacement, ServerStart, ServerTarget, ServerTuner,
    build_llama_server_argv, cpu_mask_hex, describe_placement, format_launch_command,
    launch_spec_for, mlock_limit_warning, remove_dead_socket, resolve_backend_launch_spec,
    resolve_placement, server_log_path_for, server_log_stdio, start_managed_server,
    tuned_launch_spec,
};
use wire::{LlamaModelsResponse, build_llama_payload};

use super::local_http::LocalHttpClient;
use super::openai_sse::spawn_openai_sse_stream;
use super::{ChatRequest, InferenceProvider, StreamEvent, class_of, estimate_params_billions};
use crate::InferenceError;
use wisp_config::BackendCapabilitiesConfig;

/// Optional path, header, and capability overrides for [`LlamaCppProvider`].
#[derive(Debug, Clone)]
pub struct LlamaCppProviderOptions {
    /// Chat completion endpoint path (default `"/v1/chat/completions"`).
    pub chat_path: String,
    /// Model listing endpoint path (default `"/v1/models"`).
    pub models_path: String,
    /// Health probe endpoint path (default `"/health"`).
    pub health_path: String,
    /// Optional fallback model identifier when `/v1/models` is empty/unavailable.
    pub configured_model: Option<String>,
    /// Dialect capabilities.
    pub capabilities: BackendCapabilitiesConfig,
    /// Extra HTTP headers attached to every request.
    pub headers: BTreeMap<String, String>,
}

impl Default for LlamaCppProviderOptions {
    fn default() -> Self {
        Self {
            chat_path: "/v1/chat/completions".to_string(),
            models_path: "/v1/models".to_string(),
            health_path: "/health".to_string(),
            configured_model: None,
            capabilities: BackendCapabilitiesConfig {
                supports_tools: true,
                send_llama_fields: Some(true),
                send_reasoning_effort: Some(true),
            },
            headers: BTreeMap::new(),
        }
    }
}

/// Inference provider targeting a `llama-server` instance over pooled HTTP, HTTPS, or Unix socket.
#[derive(Debug, Clone)]
pub struct LlamaCppProvider {
    client: LocalHttpClient,
    base_url: String,
    opts: LlamaCppProviderOptions,
}

impl LlamaCppProvider {
    /// Construct a `llama-server` provider backed by a persistent keep-alive `hyper` connection pool.
    pub fn new(base_url: impl Into<String>) -> Result<Self, InferenceError> {
        Self::with_options(base_url, LlamaCppProviderOptions::default())
    }

    /// Construct a `llama-server` provider with custom headers, paths, and capabilities.
    pub fn with_options(
        base_url: impl Into<String>,
        opts: LlamaCppProviderOptions,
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
impl InferenceProvider for LlamaCppProvider {
    fn kind(&self) -> BackendKind {
        BackendKind::LlamaCpp
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn discover_models(&self) -> Result<Vec<ModelProfile>, InferenceError> {
        let body = self
            .client
            .get_bytes(&self.opts.models_path, Duration::from_secs(8))
            .await?;
        let models_resp: LlamaModelsResponse = serde_json::from_slice(&body)?;

        let supports_tools = self.opts.capabilities.supports_tools;
        let mut profiles: Vec<ModelProfile> = models_resp
            .data
            .into_iter()
            .map(|entry| {
                let meta = entry.meta.as_ref();
                let size_bytes = meta.and_then(|m| m.size).unwrap_or(0);
                // The GGUF's own parameter count beats guessing from the name or file size.
                #[allow(clippy::cast_precision_loss)]
                let params = meta.and_then(|m| m.n_params).map_or_else(
                    || estimate_params_billions(&entry.id, size_bytes),
                    |n| Some(n as f32 / 1e9),
                );
                // `n_ctx_train`, not the running server's `n_ctx`: wisp picked that `-c` itself,
                // so reading it back would pin the context at whatever it first chose.
                let n_ctx_trained = meta.and_then(|m| m.n_ctx_train);
                ModelProfile {
                    name: entry.id,
                    backend: BackendKind::LlamaCpp,
                    param_billions: params.unwrap_or_default(),
                    quantization: None,
                    size_mib: size_bytes / (1024 * 1024),
                    max_ctx_trained: n_ctx_trained,
                    served_ctx: meta.and_then(|m| m.n_ctx),
                    ctx_mib_per_1k: None,
                    fits_ctx: None,
                    class: class_of(params),
                    supports_tools,
                }
            })
            .collect();

        if profiles.is_empty()
            && let Some(ref model) = self.opts.configured_model
        {
            let params = estimate_params_billions(model, 0);
            profiles.push(ModelProfile {
                name: model.clone(),
                backend: BackendKind::LlamaCpp,
                param_billions: params.unwrap_or_default(),
                quantization: None,
                size_mib: 0,
                max_ctx_trained: None,
                served_ctx: None,
                ctx_mib_per_1k: None,
                fits_ctx: None,
                class: class_of(params),
                supports_tools,
            });
        }

        Ok(profiles)
    }

    async fn stream_chat(
        &self,
        req: ChatRequest,
    ) -> Result<mpsc::Receiver<Result<StreamEvent, InferenceError>>, InferenceError> {
        let body_bytes = {
            let payload = build_llama_payload(&req, &self.opts.capabilities, true, None);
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
            BackendKind::LlamaCpp,
        ))
    }

    async fn warmup(&self, req: ChatRequest) -> Result<Option<u32>, InferenceError> {
        let body_bytes = {
            let payload = build_llama_payload(&req, &self.opts.capabilities, false, Some(1));
            serde_json::to_vec(&payload)?
        };
        let reply = self
            .client
            .post_json_bytes(&self.opts.chat_path, &body_bytes, crate::WARMUP_TIMEOUT)
            .await?;
        Ok(crate::reply_prompt_tokens(&reply))
    }

    async fn erase_slot(&self, slot_id: i32) -> Result<(), InferenceError> {
        let path = format!("/slots/{slot_id}?action=erase");
        let _ = self
            .client
            .post_json_bytes(&path, b"{}", Duration::from_secs(5))
            .await?;
        Ok(())
    }

    async fn unload_model(&self, model: &str) -> Result<(), InferenceError> {
        let body = serde_json::to_vec(&serde_json::json!({ "model": model }))?;
        // Only a router-mode server can unload; clearing the slot at least frees its cache.
        let unloaded = self
            .client
            .post_json_bytes("/models/unload", &body, Duration::from_secs(5))
            .await;
        let _ = self.erase_slot(0).await;
        unloaded.map(drop)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use wisp_proto::{ModelClass, ReasoningEffort, SamplingParams};

    use super::wire::parse_llama_sse_line;
    use super::*;
    use crate::openai_sse::{SseOutcome, ToolCallAccumulator};
    use crate::{ChatMessage, pre_serialize_tools};
    use wisp_config::LlamaServerConfig;

    #[tokio::test]
    async fn discovery_reads_trained_ctx_and_params_from_gguf_meta()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await?;
            // Recorded from llama-server serving a 35B-A3B GGUF with `-c 4096`.
            let body = r#"{"object":"list","data":[{"id":"/m/Qwen3.5-35B-A3B-Q4_K_M.gguf","meta":{"n_ctx":4096,"n_ctx_train":262144,"n_params":34660610688,"size":22005033472}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let models = LlamaCppProvider::new(format!("http://{addr}"))?
            .discover_models()
            .await?;
        server.await??;
        let m = models.first().ok_or("no model")?;
        // The trained length, not the running server's `-c 4096`.
        assert_eq!(m.max_ctx_trained, Some(262_144));
        assert!(
            (m.param_billions - 34.66).abs() < 0.01,
            "{}",
            m.param_billions
        );
        assert_eq!(m.class, ModelClass::Large);
        Ok(())
    }

    #[test]
    fn parses_llamacpp_sse_reasoning_tool_calls_timings_and_done()
    -> Result<(), Box<dyn std::error::Error>> {
        let started = Instant::now();
        let mut ttft = None;
        let mut acc = ToolCallAccumulator::default();

        let think_line = r#"data: {"choices":[{"delta":{"reasoning_content":"checking "}}]}"#;
        assert_eq!(
            parse_llama_sse_line(think_line, "qwen4.gguf", started, &mut ttft, &mut acc)?,
            vec![SseOutcome::ReasoningDelta("checking ".to_string())]
        );

        let tc1 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"edit_file","arguments":"{\"path\":\"a.rs\""}}]}}]}"#;
        let tc2 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":",\"blocks\":[]}"}}]}}]}"#;
        let _ = parse_llama_sse_line(tc1, "qwen4.gguf", started, &mut ttft, &mut acc)?;
        let _ = parse_llama_sse_line(tc2, "qwen4.gguf", started, &mut ttft, &mut acc)?;

        let assembled = acc.take_all();
        assert_eq!(assembled.len(), 1);
        assert_eq!(assembled[0].id, "call_1");
        assert_eq!(assembled[0].name, "edit_file");
        assert_eq!(assembled[0].arguments, "{\"path\":\"a.rs\",\"blocks\":[]}");

        let delta_line = r#"data: {"choices":[{"delta":{"content":"fn main"}}]}"#;
        assert_eq!(
            parse_llama_sse_line(delta_line, "qwen4.gguf", started, &mut ttft, &mut acc)?,
            vec![SseOutcome::Delta("fn main".to_string())]
        );
        assert!(ttft.is_some());

        let timing_line = r#"data: {"choices":[],"timings":{"prompt_n":200,"prompt_ms":140.2,"predicted_n":32,"predicted_ms":800.0,"cache_n":160}}"#;
        let outcomes =
            parse_llama_sse_line(timing_line, "qwen4.gguf", started, &mut ttft, &mut acc)?;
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
            parse_llama_sse_line("data: [DONE]", "qwen4.gguf", started, &mut ttft, &mut acc)?,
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
            messages: Arc::new(vec![ChatMessage::system("sys"), ChatMessage::user("hi")]),
            num_ctx: 12288,
            num_thread: Some(5),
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
        let payload = build_llama_payload(&req, &BackendCapabilitiesConfig::default(), true, None);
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
        cfg.flash_attn = true;
        cfg.cache_type_k = Some("q8_0".to_string());
        cfg.extra_args = vec!["--jinja".to_string()];

        let place = |cpus: Vec<usize>, threads: usize, ctx: u32| ServerPlacement {
            batch_cpus: cpus.clone(),
            cpus,
            threads,
            threads_batch: None,
            ctx,
            gpu: None,
            hide_gpus: false,
            draft_device: None,
        };
        let (prog, args) = build_llama_server_argv(&cfg, &place(vec![0, 1, 2, 3, 4], 5, 12288))?;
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
        let (_, tcp_args) = build_llama_server_argv(&tcp_cfg, &place(Vec::new(), 4, 4096))?;
        assert!(tcp_args.windows(2).any(|w| w == ["--port", "8080"]));
        assert_eq!(tcp_cfg.endpoint_url(), "http://127.0.0.1:8080");

        tcp_cfg.host = "0.0.0.0".to_string();
        let (_, all_if_args) = build_llama_server_argv(&tcp_cfg, &place(Vec::new(), 4, 4096))?;
        assert!(all_if_args.windows(2).any(|w| w == ["--host", "0.0.0.0"]));
        assert_eq!(tcp_cfg.endpoint_url(), "http://127.0.0.1:8080");
        Ok(())
    }
}
