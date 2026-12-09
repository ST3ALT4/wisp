//! Initial session setup: IDE snapshot, git status, tool schemas, `PrefixManager`, and startup Lua hooks.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{Mutex, Semaphore, mpsc};
use tokio::time::timeout;
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, EditorSnapshot, HostCapabilities,
    OrchestrationMode, RunRequest,
};

use super::verify::{SdkDrain, build_suffix, call_hook_draining};
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::budget::ContextBudgeter;
use crate::context::prefix::{DEFAULT_AGENT_SYSTEM_PROMPT, PrefixManager};
use crate::error::CoreError;
use crate::inference::{ChatMessage, InferenceProvider};
use crate::lua_bridge::CoreSdkBridge;
use crate::orchestrator::{Orchestrator, OrchestratorPolicy};
use crate::sysprobe::build_pinned_command_with_nice;
use crate::tools::{ToolExecutor, build_tool_executor, tool_schemas_filtered};

pub(super) struct PreparedSession {
    pub(super) has_lsp_diagnostics: bool,
    pub(super) nice_level: Option<i8>,
    pub(super) executor: ToolExecutor,
    pub(super) lua_tool_names: BTreeSet<String>,
    pub(super) prefix: PrefixManager,
    pub(super) budgeter: ContextBudgeter,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) orchestrator: Orchestrator,
    pub(super) sdk_bridge: Arc<CoreSdkBridge>,
    pub(super) sdk_rx: mpsc::Receiver<AgentEvent>,
    pub(super) default_child_lifeline: ChildLifelinePolicy,
    pub(super) max_steps: u32,
    pub(super) force_think: bool,
    pub(super) initial_language_id: Option<String>,
    pub(super) log_events: Vec<AgentEvent>,
}

pub(super) struct PrepareSessionParams<'a> {
    pub(super) session_id: &'a str,
    pub(super) req: &'a RunRequest,
    pub(super) config: &'a WispConfig,
    pub(super) host: &'a HostCapabilities,
    pub(super) profile: &'a AdaptiveProfile,
    pub(super) harness_cpus: &'a [usize],
    pub(super) think_provider: Arc<dyn InferenceProvider>,
    pub(super) fast_provider: Option<Arc<dyn InferenceProvider>>,
    pub(super) think_model: String,
    pub(super) fast_model: Option<String>,
    pub(super) inference_semaphore: Arc<Semaphore>,
    pub(super) fast_semaphore: Arc<Semaphore>,
    pub(super) lua_worker: Option<&'a Arc<LuaWorker>>,
    pub(super) ide: Arc<Mutex<Option<DynIdeBridge>>>,
    pub(super) child_manager: Arc<ChildLifecycleManager>,
    pub(super) initial_snap: Option<&'a EditorSnapshot>,
}

pub(super) async fn prepare_agent_session<F>(
    params: PrepareSessionParams<'_>,
    emit: &mut F,
) -> Result<PreparedSession, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let PrepareSessionParams {
        session_id,
        req,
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
        lua_worker,
        ide,
        child_manager,
        initial_snap,
    } = params;

    let has_lsp_diagnostics = initial_snap.is_some_and(|s| !s.diagnostics.is_empty());
    let initial_language_id = initial_snap.and_then(|s| s.language_id.clone());
    let nice_level = config.effective_nice_level();
    let git_status = collect_git_status(&req.cwd, harness_cpus, nice_level).await;
    let mut suffix = build_suffix(
        &req.cwd,
        git_status,
        initial_snap,
        config.ide.max_diagnostics,
    );

    let mut tools = tool_schemas_filtered(
        profile.max_tools_exposed,
        config.tools.enabled.as_deref(),
        &config.tools.disabled,
    );
    let mut lua_tool_names = BTreeSet::new();
    if let Some(worker) = lua_worker {
        let state = worker.loaded_state().await;
        for lt in state.tools {
            lua_tool_names.insert(lt.name.clone());
            tools.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": lt.name,
                    "description": lt.description,
                    "parameters": lt.parameters,
                }
            }));
        }
    }

    let auto_approve = req.auto_approve || config.agent.auto_approve;
    let executor = build_tool_executor(
        &req.cwd,
        config,
        profile,
        harness_cpus,
        auto_approve,
        nice_level,
    );

    let (sdk_tx, mut sdk_rx) = mpsc::channel::<AgentEvent>(64);
    let sdk_bridge = Arc::new(CoreSdkBridge {
        session_id: session_id.to_string(),
        cwd: req.cwd.clone(),
        config: config.clone(),
        host: host.clone(),
        think_provider: Arc::clone(&think_provider),
        fast_provider: fast_provider.clone(),
        think_model: think_model.clone(),
        fast_model: fast_model.clone(),
        profile: profile.clone(),
        primary_slot: config.models.primary_slot,
        harness_cpus: harness_cpus.to_vec(),
        executor: executor.clone(),
        ide,
        child_manager,
        inference_semaphore,
        fast_semaphore,
        event_tx: sdk_tx,
        nice_level,
    });

    let mut log_events = Vec::new();

    if let Some(worker) = lua_worker
        && worker.has_hook(HookEvent::OnSessionStart)
    {
        let _ = call_hook_draining(
            worker,
            HookEvent::OnSessionStart,
            serde_json::json!({
                "session_id": session_id,
                "cwd": req.cwd,
                "prompt": req.prompt,
                "editor": initial_snap,
            }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sdk_rx,
                emit,
                log_events: &mut log_events,
            },
        )
        .await;
    }

    if let Some(worker) = lua_worker
        && worker.has_hook(HookEvent::OnContextPack)
        && let Ok(Some(ctx_patch)) = call_hook_draining(
            worker,
            HookEvent::OnContextPack,
            serde_json::json!({
                "cwd": req.cwd,
                "git_status": suffix.git_status,
                "editor": suffix.editor_snapshot,
                "diagnostics": suffix.diagnostics,
            }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sdk_rx,
                emit,
                log_events: &mut log_events,
            },
        )
        .await
        && let Some(extra) = ctx_patch.get("diagnostics").and_then(Value::as_str)
    {
        suffix.diagnostics = Some(extra.to_string());
    }

    let mut system_prompt = config
        .prompt
        .system
        .clone()
        .unwrap_or_else(|| DEFAULT_AGENT_SYSTEM_PROMPT.to_string());
    if let Some(append) = config.prompt.append.as_deref()
        && !append.trim().is_empty()
    {
        system_prompt.push('\n');
        system_prompt.push_str(append.trim());
    }

    let prefix = PrefixManager::new(system_prompt, tools, config.models.primary_slot);
    let budgeter =
        ContextBudgeter::new(profile.max_num_ctx, config.agent.compaction_trigger_tokens);

    let raw_prompt = match req.stdin_context.as_deref() {
        Some(ctx) if !ctx.trim().is_empty() => {
            format!("{}\n\n```text\n{}\n```", req.prompt.trim(), ctx.trim_end())
        }
        _ => req.prompt.trim().to_string(),
    };
    let full_prompt = config.prompt.format_user_prompt(&raw_prompt);
    let mut messages = prefix.build_initial_messages(&full_prompt, &suffix);

    if let Some(worker) = lua_worker
        && worker.has_hook(HookEvent::PrePrompt)
        && let Ok(Some(pre)) = call_hook_draining(
            worker,
            HookEvent::PrePrompt,
            serde_json::json!({ "prompt": full_prompt, "system": prefix.system_prompt() }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sdk_rx,
                emit,
                log_events: &mut log_events,
            },
        )
        .await
        && let Some(user_override) = pre.get("prompt").and_then(Value::as_str)
        && let Some(last_msg) = messages.last_mut()
    {
        last_msg.content = user_override.to_string();
    }

    let effective_mode = req
        .orchestration_mode
        .unwrap_or_else(|| config.effective_orchestration_mode(fast_provider.is_some()));
    let default_child_lifeline = req
        .child_lifeline
        .unwrap_or(config.orchestrator.child_lifeline);
    let mem_reserve_mib = config.effective_min_avail_ram_mib(0);
    let orchestrator = Orchestrator::with_policy(
        think_provider,
        fast_provider,
        think_model,
        fast_model,
        profile.clone(),
        OrchestratorPolicy {
            primary_slot: config.models.primary_slot,
            min_avail_ram_mib: mem_reserve_mib,
            mode: effective_mode,
            roles: config.orchestrator.roles.clone(),
        },
    );

    let requested_steps = if req.max_steps == 0 {
        config.agent.max_steps
    } else {
        req.max_steps
    };
    let max_steps = requested_steps.clamp(1, 24);
    let force_think = effective_mode == OrchestrationMode::SingleModel
        || req.tier == Some(wisp_proto::ModelTier::Think)
        || req.model_override.is_some();

    Ok(PreparedSession {
        has_lsp_diagnostics,
        nice_level,
        executor,
        lua_tool_names,
        prefix,
        budgeter,
        messages,
        orchestrator,
        sdk_bridge,
        sdk_rx,
        default_child_lifeline,
        max_steps,
        force_think,
        initial_language_id,
        log_events,
    })
}

async fn collect_git_status(
    cwd: &str,
    harness_cpus: &[usize],
    nice_level: Option<i8>,
) -> Option<String> {
    if !Path::new(cwd).join(".git").exists() {
        return None;
    }
    let mut std_cmd =
        build_pinned_command_with_nice(std::ffi::OsStr::new("git"), harness_cpus, nice_level);
    std_cmd
        .args(["status", "--short"])
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut cmd = tokio::process::Command::from(std_cmd);
    let out = timeout(Duration::from_secs(2), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let trimmed: Vec<&str> = text.lines().take(20).collect();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.join("\n"))
    }
}
