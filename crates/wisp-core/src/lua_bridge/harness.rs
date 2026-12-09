//! Custom Lua harness runner (`wisp run --harness`) and SDK event draining helpers.

use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{Mutex, Semaphore, mpsc};
use wisp_ide::DynIdeBridge;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, DelegationRole, EditorSnapshot, HostCapabilities, InferenceStats,
    ReasoningEffort, RunRequest,
};

use super::sdk::CoreSdkBridge;
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::error::CoreError;
use crate::inference::InferenceProvider;
use crate::tools::build_tool_executor;

/// Result returned from a custom Lua harness run.
#[derive(Debug, Clone)]
pub struct CustomHarnessOutput {
    /// Total inference steps executed (`1` per harness invocation).
    pub steps: u32,
    /// Optional final telemetry stats.
    pub final_stats: Option<InferenceStats>,
    /// Recorded events emitted during the harness run.
    pub log_events: Vec<AgentEvent>,
}

/// Parameters for executing a custom Lua harness (`wisp run --harness ...`).
pub struct CustomHarnessRequest<'a> {
    /// Active session ID for event correlation.
    pub session_id: &'a str,
    /// Registered harness name or standalone `.lua` file path.
    pub harness_name: &'a str,
    /// Original CLI/RPC run request.
    pub run_req: &'a RunRequest,
    /// Layered runtime configuration snapshot.
    pub config: &'a WispConfig,
    /// Probed host hardware capabilities.
    pub host: &'a HostCapabilities,
    /// Computed adaptive execution profile.
    pub profile: &'a AdaptiveProfile,
    /// Logical CPU IDs pinned to harness/tool workloads.
    pub harness_cpus: &'a [usize],
    /// Primary `Think` provider.
    pub think_provider: Arc<dyn InferenceProvider>,
    /// Optional `Fast` sidecar provider.
    pub fast_provider: Option<Arc<dyn InferenceProvider>>,
    /// Primary `Think` model name.
    pub think_model: String,
    /// Optional `Fast` model name.
    pub fast_model: Option<String>,
    /// Inference semaphore for `Think` calls.
    pub inference_semaphore: Arc<Semaphore>,
    /// Subagent semaphore for concurrent `Fast` calls.
    pub fast_semaphore: Arc<Semaphore>,
    /// Loaded Lua worker handle.
    pub worker: Arc<LuaWorker>,
    /// Shared connected IDE bridge.
    pub ide: Arc<Mutex<Option<DynIdeBridge>>>,
    /// Orchestrator child lifecycle manager.
    pub child_manager: Arc<ChildLifecycleManager>,
    /// Initial editor snapshot captured at session start, if any.
    pub initial_snap: Option<&'a EditorSnapshot>,
}

/// Drive a future to completion while forwarding buffered SDK events to `emit` and `log_events`.
pub async fn drain_sdk_events<F, Fut, T, E>(
    fut: Fut,
    rx: &mut mpsc::Receiver<AgentEvent>,
    emit: &mut F,
    log_events: &mut Vec<AgentEvent>,
) -> Result<T, CoreError>
where
    Fut: std::future::Future<Output = Result<T, E>>,
    E: Into<CoreError>,
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    tokio::pin!(fut);
    loop {
        tokio::select! {
            biased;
            maybe_ev = rx.recv() => {
                if let Some(ev) = maybe_ev {
                    emit(ev.clone())?;
                    log_events.push(ev);
                }
            }
            res = &mut fut => {
                while let Ok(ev) = rx.try_recv() {
                    emit(ev.clone())?;
                    log_events.push(ev);
                }
                return res.map_err(Into::into);
            }
        }
    }
}

/// Execute a user-defined custom Lua harness (`--harness`), bridging SDK calls to Rust services.
pub async fn run_custom_lua_harness<F>(
    req: CustomHarnessRequest<'_>,
    mut emit: F,
) -> Result<CustomHarnessOutput, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let CustomHarnessRequest {
        session_id,
        harness_name,
        run_req,
        config,
        host,
        profile,
        harness_cpus,
        think_provider,
        fast_provider,
        think_model,
        fast_model,
        inference_semaphore,
        fast_semaphore,
        worker,
        ide,
        child_manager,
        initial_snap,
    } = req;

    let (tx, mut rx) = mpsc::channel::<AgentEvent>(64);
    let nice_level = config.effective_nice_level();
    let executor = build_tool_executor(
        &run_req.cwd,
        config,
        profile,
        harness_cpus,
        run_req.auto_approve || config.agent.auto_approve,
        nice_level,
    );
    let bridge = CoreSdkBridge {
        session_id: session_id.to_string(),
        cwd: run_req.cwd.clone(),
        config: config.clone(),
        host: host.clone(),
        think_provider,
        fast_provider,
        think_model: think_model.clone(),
        fast_model,
        profile: profile.clone(),
        primary_slot: config.models.primary_slot,
        harness_cpus: harness_cpus.to_vec(),
        executor,
        ide,
        child_manager,
        inference_semaphore,
        fast_semaphore,
        event_tx: tx,
        nice_level,
    };

    let ev_del = AgentEvent::Delegated {
        session_id: session_id.to_string(),
        role: DelegationRole::ThinkPrimary,
        model: think_model,
        reasoning: run_req.reasoning_override.unwrap_or(ReasoningEffort::Low),
        reason: format!("custom Lua harness '{harness_name}'"),
    };
    emit(ev_del.clone())?;
    let mut log_events = vec![ev_del];

    let ctx_json = serde_json::json!({
        "session_id": session_id,
        "prompt": run_req.prompt,
        "stdin_context": run_req.stdin_context,
        "cwd": run_req.cwd,
        "auto_approve": run_req.auto_approve || config.agent.auto_approve,
        "max_steps": run_req.max_steps,
        "editor": initial_snap,
    });

    let out = drain_sdk_events(
        worker.run_harness(harness_name, ctx_json, &bridge),
        &mut rx,
        &mut emit,
        &mut log_events,
    )
    .await?;

    if let Some(text) = out.get("text").and_then(Value::as_str)
        && !text.is_empty()
        && !log_events
            .iter()
            .any(|e| matches!(e, AgentEvent::TokenDelta { .. }))
    {
        let ev = AgentEvent::TokenDelta {
            session_id: session_id.to_string(),
            text: text.to_string(),
        };
        emit(ev.clone())?;
        log_events.push(ev);
    }

    Ok(CustomHarnessOutput {
        steps: 1,
        final_stats: None,
        log_events,
    })
}
