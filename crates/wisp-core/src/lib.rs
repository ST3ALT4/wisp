//! Core adaptive governor, orchestrator, tools, plain-text store, and daemon runtime for `wisp`.

pub mod agent;
pub mod child_manager;
pub mod conf;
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

use crate::config::WispConfig;
use crate::error::CoreError;
use crate::inference::llamacpp::LlamaCppProvider;
use crate::inference::ollama::OllamaProvider;
use crate::inference::{InferenceProvider, MockProvider};

/// Instantiate the configured primary (`Think`) inference backend provider.
pub fn build_provider(config: &WispConfig) -> Result<Arc<dyn InferenceProvider>, CoreError> {
    match config.backend {
        BackendKind::Ollama => Ok(Arc::new(OllamaProvider::new(&config.ollama_url)?)),
        BackendKind::LlamaCpp => Ok(Arc::new(LlamaCppProvider::new(&config.llamacpp_url)?)),
        BackendKind::Mock => Ok(Arc::new(MockProvider::sample(vec![
            "mock ".to_string(),
            "response".to_string(),
        ]))),
    }
}

/// Instantiate the optional co-resident `Fast` (`0.5B-1B`) sidecar provider if configured.
pub fn build_fast_provider(
    config: &WispConfig,
) -> Result<Option<Arc<dyn InferenceProvider>>, CoreError> {
    match config.fast_llamacpp_url.as_deref() {
        Some(url) => Ok(Some(Arc::new(LlamaCppProvider::new(url)?))),
        None => Ok(None),
    }
}
