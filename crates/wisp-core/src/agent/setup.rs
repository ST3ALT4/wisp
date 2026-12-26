//! Initial session setup: IDE snapshot, git status, tool schemas, `PrefixManager`, and startup Lua hooks.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{Mutex, mpsc};
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, EditorSnapshot, HostCapabilities, RunRequest, WorksAs,
};

use super::assistant::{Assistant, assistant_tool_schema};
use super::verify::{SdkDrain, build_suffix, call_hook_draining, has_errors};
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::budget::ContextBudgeter;
use crate::context::instructions::{
    ProjectInstructions, instructions_event, load_session_instructions,
};
use crate::context::prefix::{DEFAULT_AGENT_SYSTEM_PROMPT, PrefixManager};
use crate::error::CoreError;
use crate::gates::InferenceGates;
use crate::inference::{ChatMessage, InferenceProvider};
use crate::lua_bridge::{CoreSdkBridge, PrefixParts, PrefixTarget, apply_prefix_hook};
use crate::routing::{RoleRegistry, main_threads, threads_for};
use crate::store::ChatTurn;
use crate::tools::{ToolExecutor, build_tool_executor, tool_schemas_filtered};

use super::repeat_calls::RepeatedCalls;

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
    /// Steps after which the run stops (`None` = no limit).
    pub(super) max_steps: Option<u32>,
    pub(super) assistant: Option<Assistant>,
    pub(super) verify_fail_streak: u32,
    pub(super) initial_language_id: Option<String>,
    pub(super) log_events: Vec<AgentEvent>,
    /// Role that adds notes to compaction digests (`agent.compaction.summarizer`).
    pub(super) compaction_summarizer: Option<String>,
    /// Longest wait for the compaction summarizer.
    pub(super) compaction_timeout: std::time::Duration,
    /// Newest messages an ordinary compaction keeps word for word.
    pub(super) compaction_keep_recent: usize,
    /// The summarizer may run on main's server.
    pub(super) compaction_summarizer_on_main: bool,
    /// Replaces the summarizer's built-in system prompt.
    pub(super) compaction_system_prompt: Option<String>,
    /// Acts on memory pressure once per episode instead of on every step.
    pub(super) mem_latch: crate::sysprobe::PressureLatch,
    /// Diagnostics last written into history, so an identical set is not repeated.
    pub(super) last_diagnostics: Option<String>,
    /// Where this run's messages start in `messages`: at its prompt, or at the summary that
    /// took it in.
    pub(super) run_start: usize,
    /// A compaction changed `messages` and the chat was not reported since.
    pub(super) compacted: bool,
    /// The "summarizer shares main's server" notice was already shown this session.
    pub(super) summarizer_skip_noticed: bool,
    /// Tool calls the model repeats without getting anywhere.
    pub(super) repeated: RepeatedCalls,
}

pub(super) struct PrepareSessionParams<'a> {
    pub(super) session_id: &'a str,
    pub(super) req: &'a RunRequest,
    pub(super) config: &'a WispConfig,
    pub(super) host: &'a HostCapabilities,
    pub(super) profile: &'a AdaptiveProfile,
    pub(super) harness_cpus: &'a [usize],
    pub(super) roles: Arc<RoleRegistry>,
    pub(super) assistant_provider: Option<Arc<dyn InferenceProvider>>,
    /// Daemon-wide core permits; the assistant waits on the one its server runs on.
    pub(super) gates: &'a InferenceGates,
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
        assistant_provider,
        gates,
        lua_worker,
        ide,
        child_manager,
        initial_snap,
        prior_chat,
        approver,
        edit_journal,
    } = params;

    let assistant = match (config.assistant.as_ref(), assistant_provider) {
        (Some(acfg), Some(provider)) => {
            let shares_main = config.role_keys.main.as_deref() == Some(acfg.model_key.as_str());
            // On main's server it waits on main's hardware; otherwise on its own.
            let (threads, gate) = if shares_main {
                (
                    main_threads(config, profile),
                    Some(gates.for_main(config).in_line()),
                )
            } else {
                (
                    threads_for(&acfg.backend, profile),
                    gates.for_endpoint(&acfg.backend),
                )
            };
            Some(Assistant::new(
                acfg.clone(),
                provider,
                shares_main,
                threads,
                gate,
                config.agent.stop_repeats,
            ))
        }
        _ => None,
    };

    let has_lsp_diagnostics = initial_snap.is_some_and(has_errors);
    let initial_language_id = initial_snap.and_then(|s| s.language_id.clone());
    let nice_level = config.effective_nice_level();
    let mut suffix = build_suffix(&req.cwd, initial_snap, config.ide.max_diagnostics);

    let MainPrefix {
        prefix,
        lua_tool_names,
        instructions,
        hook_error,
    } = build_main_prefix(&PrefixInputs {
        config,
        profile,
        model: &roles.main().model,
        cwd: &req.cwd,
        read_only: req.read_only,
        assistant_tool: assistant
            .as_ref()
            .filter(|a| a.on_ask())
            .map(Assistant::works_as),
        lua_worker,
    })
    .await;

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
    .with_read_only(req.read_only)
    .with_context_window(profile.max_num_ctx);

    let (sdk_tx, mut sdk_rx) = mpsc::channel::<AgentEvent>(64);
    let sdk_bridge = Arc::new(CoreSdkBridge {
        session_id: session_id.to_string(),
        cwd: req.cwd.clone(),
        config: config.clone(),
        host: host.clone(),
        roles: Arc::clone(&roles),
        profile: profile.clone(),
        harness_cpus: harness_cpus.to_vec(),
        // Lua's own tool calls run while Lua waits for them, so it cannot be asked to approve
        // them: the hook would deadlock.
        executor: executor.clone().with_approval_hook(None),
        ide,
        child_manager,
        event_tx: sdk_tx,
        nice_level,
        read_only: req.read_only,
    });

    let mut log_events = Vec::new();
    if let Some(text) = hook_error {
        let ev = AgentEvent::Notice {
            session_id: session_id.to_string(),
            text,
        };
        emit(ev.clone())?;
        log_events.push(ev);
    }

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
                session_id,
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
                "editor": suffix.editor_snapshot,
                "diagnostics": suffix.diagnostics,
            }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                session_id,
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

    // With nobody approving commands, the sandbox is the only guard: say when it is missing.
    if auto_approve && let Some(text) = crate::tools::sandbox_warning(&config.tools.shell) {
        let ev = AgentEvent::Notice {
            session_id: session_id.to_string(),
            text,
        };
        emit(ev.clone())?;
        log_events.push(ev);
    }

    if !instructions.sources.is_empty() {
        let ev = instructions_event(session_id, &instructions);
        emit(ev.clone())?;
        log_events.push(ev);
    }

    // The tool schemas go out with every request, so they count against the window too.
    let schema_chars = prefix.tools_raw_json().map_or(0, |raw| raw.get().len());
    let budgeter = ContextBudgeter::new(profile.max_num_ctx, &config.agent, config.tools.output)
        .with_fixed_overhead(schema_chars);

    let raw_prompt = match req.stdin_context.as_deref() {
        Some(ctx) if !ctx.trim().is_empty() => {
            format!("{}\n\n```text\n{}\n```", req.prompt.trim(), ctx.trim_end())
        }
        _ => req.prompt.trim().to_string(),
    };
    let full_prompt = config.prompt.format_user_prompt(&raw_prompt);
    let mut messages = prefix.build_initial_messages(&full_prompt, &suffix);
    // Earlier turns of a continued chat go between the system prompt and this prompt.
    let prior = prior_chat.iter().map(super::message_from_turn);
    messages.splice(1..1, prior);

    if let Some(worker) = lua_worker
        && worker.has_hook(HookEvent::OnPrompt)
        && let Ok(Some(pre)) = call_hook_draining(
            worker,
            HookEvent::OnPrompt,
            serde_json::json!({ "prompt": full_prompt, "system": prefix.system_prompt() }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                session_id,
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

    let max_steps = effective_max_steps(req, config);

    let run_start = messages.len().saturating_sub(1);

    Ok(PreparedSession {
        run_start,
        compacted: false,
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
        max_steps,
        assistant,
        verify_fail_streak: 0,
        initial_language_id,
        log_events,
        compaction_summarizer: config.agent.compaction_summarizer.clone(),
        compaction_timeout: std::time::Duration::from_secs(config.agent.compaction_timeout_secs),
        compaction_keep_recent: config.agent.compaction_keep_recent,
        compaction_summarizer_on_main: config.agent.compaction_summarizer_on_main,
        compaction_system_prompt: config.agent.compaction_system_prompt.clone(),
        mem_latch: crate::sysprobe::PressureLatch::default(),
        last_diagnostics: suffix.diagnostics,
        summarizer_skip_noticed: false,
        repeated: RepeatedCalls::new(config.agent.stop_repeats),
    })
}

/// Everything that decides main's KV prefix for a session: what ends up in the system prompt
/// or the tool schemas. Runs and warm-ups both build their prefix from it, so a warm-up
/// prefills exactly the bytes the next run sends.
pub(crate) struct PrefixInputs<'a> {
    pub(crate) config: &'a WispConfig,
    pub(crate) profile: &'a AdaptiveProfile,
    /// Main's model name.
    pub(crate) model: &'a str,
    /// Session working directory (selects project instructions).
    pub(crate) cwd: &'a str,
    /// Plan mode: no edit tools, and `run_command` only with an allow-list.
    pub(crate) read_only: bool,
    /// How the assistant tool offered to main works (`None` = no assistant tool).
    pub(crate) assistant_tool: Option<WorksAs>,
    /// Workspace Lua runtime whose custom tools are offered.
    pub(crate) lua_worker: Option<&'a Arc<LuaWorker>>,
}

/// Main's static prefix and what went into it.
pub(crate) struct MainPrefix {
    pub(crate) prefix: PrefixManager,
    /// Custom Lua tools included in the schemas.
    pub(crate) lua_tool_names: BTreeSet<String>,
    /// Project instructions found for the session (`on_prefix` may have changed their text).
    pub(crate) instructions: ProjectInstructions,
    /// Why the answer of `on_prefix` was not used.
    pub(crate) hook_error: Option<String>,
}

/// The assistant tool main is offered under `config` alone (no per-run overrides).
pub(crate) fn assistant_tool_for(config: &WispConfig) -> Option<WorksAs> {
    config
        .assistant
        .as_ref()
        .filter(|a| a.on_ask)
        .map(|a| a.works_as)
}

/// Build main's system prompt and tool schemas for a session.
pub(crate) async fn build_main_prefix(inp: &PrefixInputs<'_>) -> MainPrefix {
    let PrefixInputs {
        config,
        profile,
        model,
        cwd,
        read_only,
        assistant_tool,
        lua_worker,
    } = *inp;
    let mut tools = tool_schemas_filtered(
        profile.max_tools_exposed,
        config.tools.enabled.as_deref(),
        &config.tools.disabled,
    );
    if read_only {
        // Plan mode: don't offer tools that would only be refused.
        let keep_shell = !config.tools.allow_commands.is_empty();
        tools.retain(|t| match t["function"]["name"].as_str() {
            Some("edit_file" | "write_file") => false,
            Some("run_command") => keep_shell,
            _ => true,
        });
    }
    if let Some(works_as) = assistant_tool {
        tools.push(assistant_tool_schema(works_as));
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

    let target = PrefixTarget {
        kind: "run",
        cwd,
        model,
        ctx: profile.max_num_ctx,
        read_only,
    };
    let built = build_system_prompt(
        config,
        DEFAULT_AGENT_SYSTEM_PROMPT,
        target,
        tools,
        lua_worker.map(AsRef::as_ref),
    )
    .await;

    MainPrefix {
        prefix: PrefixManager::new(built.system, built.tools, config.models.primary_slot),
        lua_tool_names,
        instructions: built.instructions,
        hook_error: built.hook_error,
    }
}

/// The static text of a prompt and the tools that go with it.
pub(crate) struct SystemPrompt {
    pub(crate) system: String,
    pub(crate) tools: Vec<Value>,
    pub(crate) instructions: ProjectInstructions,
    /// Why the answer of `on_prefix` was not used.
    pub(crate) hook_error: Option<String>,
}

/// Build the system prompt from `prompt.system` (else `built_in`), `prompt.append` and the
/// project instructions, after `on_prefix` had its say.
pub(crate) async fn build_system_prompt(
    config: &WispConfig,
    built_in: &str,
    target: PrefixTarget<'_>,
    tools: Vec<Value>,
    lua_worker: Option<&LuaWorker>,
) -> SystemPrompt {
    let mut system = config
        .prompt
        .system
        .clone()
        .unwrap_or_else(|| built_in.to_string());
    if let Some(append) = config.prompt.append.as_deref()
        && !append.trim().is_empty()
    {
        system.push('\n');
        system.push_str(append.trim());
    }
    // Project instructions live in the static system prompt, so they stay in the KV prefix
    // for the whole session instead of being re-sent with every turn.
    let instructions = load_session_instructions(config, target.cwd, target.ctx);
    let mut parts = PrefixParts {
        system,
        instructions: instructions.text.trim_end().to_string(),
        tools,
    };
    let mut hook_error = None;
    if let Some(worker) = lua_worker
        && let Err(e) = apply_prefix_hook(worker, target, &mut parts).await
    {
        hook_error = Some(format!("on_prefix: {e}; using the default prefix"));
    }
    if !parts.instructions.is_empty() {
        if !parts.system.is_empty() {
            parts.system.push_str("\n\n");
        }
        parts.system.push_str(&parts.instructions);
    }
    SystemPrompt {
        system: parts.system,
        tools: parts.tools,
        instructions,
        hook_error,
    }
}

/// Identity of the KV prefix a request to `model` with `prefix` leaves in the slot: the
/// prefix bytes plus what else changes their tokens (model and chat-template arguments).
pub(crate) fn prefix_key(prefix: &PrefixManager, model: &str, config: &WispConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    prefix.fingerprint().hash(&mut h);
    model.hash(&mut h);
    for (k, v) in &config.prompt.chat_template_kwargs {
        k.hash(&mut h);
        v.to_string().hash(&mut h);
    }
    h.finish()
}

/// The run's step limit: the request's, else the configured one. `None` = no limit.
pub(crate) fn effective_max_steps(req: &RunRequest, config: &WispConfig) -> Option<u32> {
    (req.max_steps > 0)
        .then_some(req.max_steps)
        .or(config.agent.max_steps)
}
