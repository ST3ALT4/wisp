//! Initial session setup: IDE snapshot, git status, tool schemas, `PrefixManager`, and startup Lua hooks.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{Mutex, mpsc};
use tokio::time::timeout;
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, EditorSnapshot, HostCapabilities, RunRequest,
};

use super::advisor::{Advisor, assistant_tool_schema};
use super::verify::{SdkDrain, build_suffix, call_hook_draining};
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::budget::ContextBudgeter;
use crate::context::instructions::{
    append_to_system_prompt, instructions_event, load_session_instructions,
};
use crate::context::prefix::{DEFAULT_AGENT_SYSTEM_PROMPT, PrefixManager};
use crate::error::CoreError;
use crate::inference::{ChatMessage, InferenceProvider};
use crate::lua_bridge::CoreSdkBridge;
use crate::routing::RoleRegistry;
use crate::store::ChatTurn;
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
    pub(super) roles: Arc<RoleRegistry>,
    pub(super) sdk_bridge: Arc<CoreSdkBridge>,
    pub(super) sdk_rx: mpsc::Receiver<AgentEvent>,
    /// `RunRequest.child_lifeline`: overrides every role's lifeline for this run.
    pub(super) lifeline_override: Option<ChildLifelinePolicy>,
    pub(super) max_steps: u32,
    pub(super) advisor: Option<Advisor>,
    pub(super) verify_fail_streak: u32,
    pub(super) initial_language_id: Option<String>,
    pub(super) log_events: Vec<AgentEvent>,
    /// Role that adds notes to compaction digests (`agent.compaction_summarizer`).
    pub(super) compaction_summarizer: Option<String>,
    /// Longest wait for the compaction summarizer.
    pub(super) compaction_timeout: std::time::Duration,
    /// Acts on memory pressure once per episode instead of on every step.
    pub(super) mem_latch: crate::sysprobe::PressureLatch,
}

pub(super) struct PrepareSessionParams<'a> {
    pub(super) session_id: &'a str,
    pub(super) req: &'a RunRequest,
    pub(super) config: &'a WispConfig,
    pub(super) host: &'a HostCapabilities,
    pub(super) profile: &'a AdaptiveProfile,
    pub(super) harness_cpus: &'a [usize],
    pub(super) roles: Arc<RoleRegistry>,
    pub(super) advisor_provider: Option<Arc<dyn InferenceProvider>>,
    pub(super) lua_worker: Option<&'a Arc<LuaWorker>>,
    pub(super) ide: Arc<Mutex<Option<DynIdeBridge>>>,
    pub(super) child_manager: Arc<ChildLifecycleManager>,
    pub(super) initial_snap: Option<&'a EditorSnapshot>,
    /// Earlier chat turns to put before this run's prompt.
    pub(super) prior_chat: &'a [ChatTurn],
    /// Terminal approver for edits and commands (`None` = IDE or auto-approve only).
    pub(super) approver: Option<crate::tools::approval::SharedApprover>,
    /// Journal of file writes for `wisp undo`.
    pub(super) edit_journal: Option<crate::store::journal::EditJournal>,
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
        roles,
        advisor_provider,
        lua_worker,
        ide,
        child_manager,
        initial_snap,
        prior_chat,
        approver,
        edit_journal,
    } = params;

    let advisor = match (config.advisor.as_ref(), advisor_provider) {
        (Some(acfg), Some(provider)) => {
            let shares_main = config.role_keys.main.as_deref() == Some(acfg.model_key.as_str());
            Some(Advisor::new(
                acfg.clone(),
                provider,
                shares_main,
                profile.inference_threads,
            ))
        }
        _ => None,
    };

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
    if req.read_only {
        // Plan mode: don't offer tools that would only be refused.
        let keep_shell = !config.tools.allow_commands.is_empty();
        tools.retain(|t| match t["function"]["name"].as_str() {
            Some("edit_file" | "write_file") => false,
            Some("run_command") => keep_shell,
            _ => true,
        });
    }
    if advisor.as_ref().is_some_and(Advisor::on_ask) {
        tools.push(assistant_tool_schema(
            advisor
                .as_ref()
                .map_or(wisp_proto::WorksAs::Thinker, Advisor::works_as),
        ));
    }
    let mut lua_tool_names = BTreeSet::new();
    if let Some(worker) = lua_worker {
        let state = worker.loaded_state().await;
        for lt in state.tools {
            // Lua tools obey the same `tools.enabled` / `tools.disabled` lists as built-ins.
            let allowed = config
                .tools
                .enabled
                .as_ref()
                .is_none_or(|list| list.contains(&lt.name))
                && !config.tools.disabled.contains(&lt.name);
            if !allowed {
                continue;
            }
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
    )
    .with_approver(approver)
    .with_approval_hook(
        lua_worker
            .filter(|w| w.has_hook(HookEvent::OnApproval))
            .map(|w| crate::tools::approval::ApprovalHook(Arc::clone(w))),
    )
    .with_journal(edit_journal)
    .with_read_only(req.read_only);

    let (sdk_tx, mut sdk_rx) = mpsc::channel::<AgentEvent>(64);
    let sdk_bridge = Arc::new(CoreSdkBridge {
        session_id: session_id.to_string(),
        cwd: req.cwd.clone(),
        config: config.clone(),
        host: host.clone(),
        roles: Arc::clone(&roles),
        profile: profile.clone(),
        harness_cpus: harness_cpus.to_vec(),
        executor: executor.clone(),
        ide,
        child_manager,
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
    // Project instructions live in the static system prompt, so they stay in the KV prefix
    // for the whole session instead of being re-sent with every turn.
    let instructions = load_session_instructions(config, &req.cwd, profile.max_num_ctx);
    append_to_system_prompt(&mut system_prompt, &instructions);
    if !instructions.sources.is_empty() {
        let ev = instructions_event(session_id, &instructions);
        emit(ev.clone())?;
        log_events.push(ev);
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
    // Earlier turns of a continued chat go between the system prompt and this prompt.
    let prior = prior_chat.iter().map(|t| match t.role.as_str() {
        "assistant" => ChatMessage::assistant(t.content.clone(), None, Vec::new()),
        _ => ChatMessage::user(t.content.clone()),
    });
    messages.splice(1..1, prior);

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

    let requested_steps = if req.max_steps == 0 {
        config.agent.max_steps
    } else {
        req.max_steps
    };
    let max_steps = requested_steps.clamp(1, 24);

    Ok(PreparedSession {
        has_lsp_diagnostics,
        nice_level,
        executor,
        lua_tool_names,
        prefix,
        budgeter,
        messages,
        roles,
        sdk_bridge,
        sdk_rx,
        lifeline_override: req.child_lifeline,
        max_steps,
        advisor,
        verify_fail_streak: 0,
        initial_language_id,
        log_events,
        compaction_summarizer: config.agent.compaction_summarizer.clone(),
        compaction_timeout: std::time::Duration::from_secs(config.agent.compaction_timeout_secs),
        mem_latch: crate::sysprobe::PressureLatch::default(),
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
    // A timed-out `git` must not outlive the call.
    cmd.kill_on_drop(true);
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
