//! Core adaptive governor, inference providers, plain-text store, and daemon runtime for `wisp`.

pub mod agent;
pub mod child_manager;
pub mod config;
pub mod context;
pub mod daemon;
pub mod error;
pub mod ide_adapters;
pub mod inference;
pub mod lua_bridge;
pub mod orchestrator;
pub mod router;
pub mod store;
pub mod sysprobe;
pub mod tools;

use std::sync::Arc;

use wisp_proto::BackendKind;

use crate::config::{BackendConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::llamacpp::{LlamaCppProvider, LlamaCppProviderOptions};
use crate::inference::ollama::{OllamaProvider, OllamaProviderOptions};
use crate::inference::openai::{OpenAiProvider, OpenAiProviderOptions};
use crate::inference::{InferenceProvider, MockProvider};

/// Instantiate an [`InferenceProvider`] from any unified [`BackendConfig`].
pub fn build_provider_for_backend(
    spec: &BackendConfig,
) -> Result<Arc<dyn InferenceProvider>, CoreError> {
    let url = spec.effective_url();
    let headers = spec.resolved_headers()?;
    match spec.kind {
        BackendKind::LlamaCpp => Ok(Arc::new(LlamaCppProvider::with_options(
            url,
            LlamaCppProviderOptions {
                chat_path: spec.effective_chat_path(),
                models_path: spec.effective_models_path(),
                health_path: spec.effective_health_path(),
                configured_model: spec.model.clone(),
                capabilities: spec.capabilities.clone(),
                headers,
            },
        )?)),
        BackendKind::Ollama => Ok(Arc::new(OllamaProvider::with_options(
            url,
            OllamaProviderOptions {
                chat_path: spec.effective_chat_path(),
                models_path: spec.effective_models_path(),
                headers,
                supports_tools_override: (!spec.capabilities.supports_tools).then_some(false),
            },
        )?)),
        BackendKind::OpenAi => Ok(Arc::new(OpenAiProvider::with_options(
            url,
            OpenAiProviderOptions {
                chat_path: spec.effective_chat_path(),
                models_path: spec.effective_models_path(),
                health_path: spec.effective_health_path(),
                configured_model: spec.model.clone(),
                capabilities: spec.capabilities.clone(),
                headers,
            },
        )?)),
        BackendKind::Mock => Ok(Arc::new(MockProvider::sample(vec![
            "mock ".to_string(),
            "response".to_string(),
        ]))),
    }
}

/// Instantiate the configured primary (`Think`) inference backend provider.
pub fn build_provider(config: &WispConfig) -> Result<Arc<dyn InferenceProvider>, CoreError> {
    build_provider_for_backend(&config.backend)
}

/// Instantiate the optional co-resident `Fast` sidecar provider if configured.
pub fn build_fast_provider(
    config: &WispConfig,
) -> Result<Option<Arc<dyn InferenceProvider>>, CoreError> {
    match config.fast_backend.as_ref() {
        Some(spec) => Ok(Some(build_provider_for_backend(spec)?)),
        None => Ok(None),
    }
}
