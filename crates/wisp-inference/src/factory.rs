//! Build an [`InferenceProvider`] from a configured backend.

use std::sync::Arc;

use wisp_proto::BackendKind;

use crate::InferenceError;
use crate::llamacpp::{LlamaCppProvider, LlamaCppProviderOptions};
use crate::ollama::{OllamaProvider, OllamaProviderOptions};
use crate::openai::{OpenAiProvider, OpenAiProviderOptions};
use crate::{InferenceProvider, MockProvider};
use wisp_config::{BackendConfig, WispConfig};

/// Instantiate an [`InferenceProvider`] from any unified [`BackendConfig`].
pub fn build_provider_for_backend(
    spec: &BackendConfig,
) -> Result<Arc<dyn InferenceProvider>, InferenceError> {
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
pub fn build_provider(config: &WispConfig) -> Result<Arc<dyn InferenceProvider>, InferenceError> {
    build_provider_for_backend(&config.backend)
}
