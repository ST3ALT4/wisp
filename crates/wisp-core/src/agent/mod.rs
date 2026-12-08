//! Multi-turn CPU-first agent loop wiring orchestration, Lua hooks, prefix caching, tools, and Neovim LSP.

mod verify;

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::sync::{Mutex, Semaphore, mpsc};
use tokio::time::timeout;
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, DelegationRole, InferenceStats,
    OrchestrationMode, RunRequest, SubagentSchedulingMode,
};

use self::verify::{
    RouteHookInput, SdkDrain, VerifyContext, apply_lua_route_hook, apply_pre_tool_hook,
    build_suffix, call_hook_draining, verify_after_edits,
};
use crate::child_manager::{ChildAcquireRequest, ChildFinishOutcome, ChildLifecycleManager};
use crate::config::{WispConfig, parse_child_lifeline};
use crate::context::budget::ContextBudgeter;
use crate::context::prefix::{DEFAULT_AGENT_SYSTEM_PROMPT, PrefixManager};
use crate::error::CoreError;
use crate::ide_adapters::connect_ide_bridge;
use crate::inference::{ChatRequest, CollectedDelta, InferenceProvider, collect_stream_events};
use crate::lua_bridge::{
    CoreSdkBridge, CustomHarnessRequest, drain_sdk_events, run_custom_lua_harness,
};
use crate::orchestrator::{Orchestrator, OrchestratorPolicy};
use crate::router::strip_reasoning_from_history;
use crate::sysprobe::{
    build_pinned_command_with_nice, probe_host_for_config, probe_memory_snapshot,
};
use crate::tools::{build_tool_executor, tool_schemas_filtered};

/// Dependencies and runtime configuration passed to [`run_agent_loop`].
pub struct AgentLoopContext<'a> {
    /// Unique session ID correlating transcripts and emitted events.
    pub session_id: &'a str,
    /// Original run request (`prompt`, `cwd`, overrides, and step limits).
    pub req: &'a RunRequest,
    /// Effective layered configuration (`wisp.conf` + Lua `wisp.setup`).
    pub config: &'a WispConfig,
    /// Pre-computed adaptive hardware/model profile.
    pub profile: &'a AdaptiveProfile,
    /// Logical CPU IDs reserved for harness and tool child processes.
    pub harness_cpus: &'a [usize],
    /// Primary `Think` inference provider.
    pub think_provider: Arc<dyn InferenceProvider>,
    /// Optional co-resident `Fast` sidecar inference provider.
    pub fast_provider: Option<Arc<dyn InferenceProvider>>,
    /// Primary `Think` model identifier.
    pub think_model: String,
    /// Optional `Fast` model identifier.
    pub fast_model: Option<String>,
    /// Concurrency permit bounding primary `Think` inference turns.
    pub inference_semaphore: Arc<Semaphore>,
    /// Concurrency permit bounding concurrent `Fast` worker turns.
    pub fast_semaphore: Arc<Semaphore>,
    /// Optional LuaJIT worker handling hooks, tools, and custom harnesses.
    pub lua_worker: Option<Arc<LuaWorker>>,
    /// Optional orchestrator child lifecycle manager.
    pub child_manager: Option<Arc<ChildLifecycleManager>>,
}

/// Execution result returned once an agent run finishes.
#[derive(Debug, Clone)]
pub struct AgentRunResult {
    /// Total inference steps executed.
    pub steps: u32,
    /// Statistics from the final inference step, if reported.
    pub final_stats: Option<InferenceStats>,
    /// Recorded events emitted during the run.
    pub log_events: Vec<AgentEvent>,
}

/// Execute either a custom Lua harness (`--harness`) or the built-in CPU-first Rust agent loop.
pub async fn run_agent_loop<F>(
    ctx: AgentLoopContext<'_>,
    mut emit: F,
) -> Result<AgentRunResult, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let AgentLoopContext {
        session_id,
        req,
        config,
        profile,
        harness_cpus,
        think_provider,
        fast_provider,
        think_model,
        fast_model,
        inference_semaphore,
        fast_semaphore,
        lua_worker,
        child_manager,
    } = ctx;

    let host = probe_host_for_config(config);
    let child_mgr = child_manager.unwrap_or_else(|| Arc::new(ChildLifecycleManager::new()));
    let ide_conn: Option<DynIdeBridge> = connect_ide_bridge(config, req).await;
    let ide = Arc::new(Mutex::new(ide_conn));
    let initial_snap = {
        let mut guard = ide.lock().await;
        match guard.as_deref_mut() {
            Some(bridge) => bridge.fetch_snapshot().await.ok(),
            None => None,
        }
    };

    let selected_harness = req
        .harness
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or(config.default_harness.as_deref());
    if let Some(harness_name) = selected_harness {
        let worker = lua_worker.ok_or_else(|| {
            CoreError::Config(format!(
                "custom harness '{harness_name}' requested but Lua runtime is disabled"
            ))
        })?;
        let out = run_custom_lua_harness(
            CustomHarnessRequest {
                session_id,
                harness_name,
                run_req: req,
                config,
                host: &host,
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
                child_manager: child_mgr,
                initial_snap: initial_snap.as_ref(),
            },
            emit,
        )
        .await?;
        return Ok(AgentRunResult {
            steps: out.steps,
            final_stats: out.final_stats,
            log_events: out.log_events,
        });
    }

    let mut has_lsp_diagnostics = initial_snap
        .as_ref()
        .is_some_and(|s| !s.diagnostics.is_empty());

    let nice_level = config.effective_nice_level();
    let git_status = collect_git_status(&req.cwd, harness_cpus, nice_level).await;
    let mut suffix = build_suffix(
        &req.cwd,
        git_status,
        initial_snap.as_ref(),
        config.ide.max_diagnostics,
    );

    let mut tools = tool_schemas_filtered(
        profile.max_tools_exposed,
        config.tools.enabled.as_deref(),
        &config.tools.disabled,
    );
    let mut lua_tool_names = BTreeSet::new();
    if let Some(worker) = lua_worker.as_ref() {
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

    let auto_approve = req.auto_approve || config.auto_approve_default;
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
        primary_slot: config.primary_slot,
        harness_cpus: harness_cpus.to_vec(),
        executor: executor.clone(),
        ide: Arc::clone(&ide),
        child_manager: Arc::clone(&child_mgr),
        inference_semaphore: Arc::clone(&inference_semaphore),
        fast_semaphore: Arc::clone(&fast_semaphore),
        event_tx: sdk_tx,
        nice_level,
    });

    let mut log_events = Vec::new();

    if let Some(worker) = lua_worker.as_ref()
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
                emit: &mut emit,
                log_events: &mut log_events,
            },
        )
        .await;
    }

    if let Some(worker) = lua_worker.as_ref()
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
                emit: &mut emit,
                log_events: &mut log_events,
            },
        )
        .await
        && let Some(extra) = ctx_patch.get("diagnostics").and_then(Value::as_str)
    {
        suffix.diagnostics = Some(extra.to_string());
    }

    let mut system_prompt = config
        .system_prompt_override
        .clone()
        .unwrap_or_else(|| DEFAULT_AGENT_SYSTEM_PROMPT.to_string());
    if let Some(append) = config.system_prompt_append.as_deref()
        && !append.trim().is_empty()
    {
        system_prompt.push('\n');
        system_prompt.push_str(append.trim());
    }

    let prefix = PrefixManager::new(system_prompt, tools, config.primary_slot);
    let mut budgeter = ContextBudgeter::new(profile.max_num_ctx, config.compaction_trigger_tokens);

    let raw_prompt = match req.stdin_context.as_deref() {
        Some(ctx) if !ctx.trim().is_empty() => {
            format!("{}\n\n```text\n{}\n```", req.prompt.trim(), ctx.trim_end())
        }
        _ => req.prompt.trim().to_string(),
    };
    let full_prompt = config.prompt.format_user_prompt(&raw_prompt);
    let mut messages = prefix.build_initial_messages(&full_prompt, &suffix);

    if let Some(worker) = lua_worker.as_ref()
        && worker.has_hook(HookEvent::PrePrompt)
        && let Ok(Some(pre)) = call_hook_draining(
            worker,
            HookEvent::PrePrompt,
            serde_json::json!({ "prompt": full_prompt, "system": prefix.system_prompt() }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sdk_rx,
                emit: &mut emit,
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
        Arc::clone(&think_provider),
        fast_provider,
        think_model.clone(),
        fast_model,
        profile.clone(),
        OrchestratorPolicy {
            primary_slot: config.primary_slot,
            min_avail_ram_mib: mem_reserve_mib,
            mode: effective_mode,
            roles: config.orchestrator.roles.clone(),
        },
    );

    let requested_steps = if req.max_steps == 0 {
        config.max_steps_default
    } else {
        req.max_steps
    };
    let max_steps = requested_steps.clamp(1, 24);
    let mut final_stats: Option<InferenceStats> = None;
    let mut repair_attempt = 0u32;
    let mut force_think = effective_mode == OrchestrationMode::SingleModel
        || req.tier == Some(wisp_proto::ModelTier::Think)
        || req.model_override.is_some();
    let mut last_role: Option<DelegationRole> = None;
    let mut steps_taken = 0u32;

    for step in 1..=max_steps {
        steps_taken = step;

        let mem = probe_memory_snapshot();
        let active_floor = config.effective_min_avail_ram_mib(mem.total_mib);
        let under_ram_pressure = mem.available_mib > 0 && mem.available_mib < active_floor;
        let under_swap_pressure =
            config.max_swap_used_mib > 0 && mem.swap_used_mib > config.max_swap_used_mib;

        if under_ram_pressure || under_swap_pressure {
            let mut action = if under_swap_pressure {
                format!(
                    "swap_pressure({}MiB)->emergency_compaction",
                    mem.swap_used_mib
                )
            } else {
                "emergency_compaction".to_string()
            };
            budgeter.clamp_max_ctx((profile.max_num_ctx / 2).max(2048));
            if let Some((before, after, dropped, delegated_to_fast)) = orchestrator
                .compact_if_needed(&budgeter, &mut messages, 2, true)
                .await
            {
                let ev_comp = AgentEvent::ContextCompacted {
                    session_id: session_id.to_string(),
                    before_tokens: before,
                    after_tokens: after,
                    dropped_turns: dropped,
                    delegated_to_fast,
                };
                emit(ev_comp.clone())?;
                log_events.push(ev_comp);
            }
            for (cid, cmodel, reason) in child_mgr.reap_idle_and_pressure(true).await {
                let ev_rel = AgentEvent::ChildReleased {
                    session_id: session_id.to_string(),
                    child_id: cid,
                    model: cmodel,
                    reason,
                };
                emit(ev_rel.clone())?;
                log_events.push(ev_rel);
            }
            if under_ram_pressure && mem.available_mib < active_floor.saturating_sub(512).max(1024)
            {
                let _ = think_provider.erase_slot(config.primary_slot).await;
                action.push_str("+erase_slot");
            }
            let ev_mem = AgentEvent::MemoryPressure {
                session_id: Some(session_id.to_string()),
                available_ram_mib: mem.available_mib,
                threshold_mib: active_floor,
                action_taken: action,
            };
            emit(ev_mem.clone())?;
            log_events.push(ev_mem);
        }

        if let Some((before, after, dropped, delegated_to_fast)) = orchestrator
            .compact_if_needed(&budgeter, &mut messages, 4, false)
            .await
        {
            let ev_comp = AgentEvent::ContextCompacted {
                session_id: session_id.to_string(),
                before_tokens: before,
                after_tokens: after,
                dropped_turns: dropped,
                delegated_to_fast,
            };
            emit(ev_comp.clone())?;
            log_events.push(ev_comp);
        }

        let mut assignment = orchestrator
            .assign_turn(
                &req.prompt,
                req.stdin_context.as_deref(),
                has_lsp_diagnostics,
                repair_attempt,
                req.reasoning_override,
                force_think,
            )
            .await;

        let mut step_lifeline = default_child_lifeline;
        if let Some(worker) = lua_worker.as_ref()
            && worker.has_hook(HookEvent::OnRoute)
            && let Some(life_override) = apply_lua_route_hook(
                worker,
                &orchestrator,
                &mut assignment,
                RouteHookInput {
                    prompt: &req.prompt,
                    step,
                    has_lsp_diagnostics,
                    language_id: initial_snap.as_ref().and_then(|s| s.language_id.as_deref()),
                },
                sdk_bridge.as_ref(),
                &mut SdkDrain {
                    rx: &mut sdk_rx,
                    emit: &mut emit,
                    log_events: &mut log_events,
                },
            )
            .await
        {
            step_lifeline = life_override;
        }

        let mut active_child_id: Option<(String, Instant, ChildLifelinePolicy)> = None;
        if assignment.role == DelegationRole::FastWorker {
            let mut cancel_child = false;
            if let Some(worker) = lua_worker.as_ref()
                && worker.has_hook(HookEvent::OnChildStart)
                && let Ok(Some(patch)) = call_hook_draining(
                    worker,
                    HookEvent::OnChildStart,
                    serde_json::json!({
                        "child_id": "fast_sidecar",
                        "role": "fast_worker",
                        "model": assignment.model,
                        "prompt": req.prompt,
                        "lifeline": step_lifeline.to_string(),
                        "step": step,
                    }),
                    sdk_bridge.as_ref(),
                    &mut SdkDrain {
                        rx: &mut sdk_rx,
                        emit: &mut emit,
                        log_events: &mut log_events,
                    },
                )
                .await
            {
                if patch.get("cancel").and_then(Value::as_bool) == Some(true) {
                    cancel_child = true;
                }
                if let Some(raw_life) = patch.get("lifeline").and_then(Value::as_str) {
                    let ttl = patch.get("idle_ttl_secs").and_then(Value::as_u64);
                    step_lifeline = parse_child_lifeline(raw_life, ttl);
                }
                if let Some(model_over) = patch.get("model").and_then(Value::as_str) {
                    assignment.model = model_over.to_string();
                }
            }

            if cancel_child {
                assignment = orchestrator
                    .assign_turn(
                        &req.prompt,
                        req.stdin_context.as_deref(),
                        has_lsp_diagnostics,
                        repair_attempt,
                        req.reasoning_override,
                        true,
                    )
                    .await;
            } else {
                let acq = child_mgr
                    .acquire_child(ChildAcquireRequest {
                        child_id: "fast_sidecar",
                        role: "fast_worker",
                        model: &assignment.model,
                        slot_id: config.orchestrator.child_slot,
                        lifeline: step_lifeline,
                        config,
                        host: &host,
                        profile,
                        external_provider: Some(Arc::clone(&assignment.provider)),
                    })
                    .await?;
                assignment.provider = acq.provider;
                if acq.newly_spawned {
                    let ev_spawn = AgentEvent::ChildSpawned {
                        session_id: session_id.to_string(),
                        child_id: acq.child_id.clone(),
                        role: acq.role,
                        model: acq.model,
                        managed_pid: acq.managed_pid,
                    };
                    emit(ev_spawn.clone())?;
                    log_events.push(ev_spawn);
                }
                active_child_id = Some((acq.child_id, Instant::now(), step_lifeline));
            }
        }

        if last_role != Some(assignment.role) {
            last_role = Some(assignment.role);
            let ev_del = AgentEvent::Delegated {
                session_id: session_id.to_string(),
                role: assignment.role,
                model: assignment.model.clone(),
                reasoning: assignment.decision.effort,
                reason: assignment.decision.reason.clone(),
            };
            emit(ev_del.clone())?;
            log_events.push(ev_del);
        }

        let chat_req = ChatRequest {
            model: assignment.model.clone(),
            messages: Arc::from(messages.as_slice()),
            num_ctx: budgeter.max_num_ctx(),
            num_thread: assignment.num_thread,
            keep_alive: None,
            id_slot: assignment.id_slot,
            cache_prompt: true,
            reasoning_effort: Some(assignment.decision.effort),
            preserve_thinking: true,
            sampling: config
                .sampling
                .apply(assignment.decision.effort, assignment.decision.sampling),
            tools: prefix.tools_arc(),
            tools_raw_json: prefix.tools_raw_json(),
            tool_choice: None,
            response_format: None,
            grammar: None,
            stop: config.prompt.stop.clone(),
            chat_template_kwargs: config.prompt.chat_template_kwargs.clone(),
        };

        let use_fast_sem = assignment.role == DelegationRole::FastWorker
            && profile.subagent_mode == SubagentSchedulingMode::ReservedCoreConcurrent;
        let _permit = if use_fast_sem {
            fast_semaphore
                .acquire()
                .await
                .map_err(|_| CoreError::Internal("fast semaphore closed".to_string()))?
        } else {
            inference_semaphore
                .acquire()
                .await
                .map_err(|_| CoreError::Internal("inference semaphore closed".to_string()))?
        };

        let rx = assignment.provider.stream_chat(chat_req).await?;
        let collected = collect_stream_events(rx, |delta| match delta {
            CollectedDelta::Reasoning(r) => emit(AgentEvent::ReasoningDelta {
                session_id: session_id.to_string(),
                text: r,
            }),
            CollectedDelta::Token(t) => emit(AgentEvent::TokenDelta {
                session_id: session_id.to_string(),
                text: t,
            }),
        })
        .await?;
        drop(_permit);

        if let Some((cid, started_at, mut final_lifeline)) = active_child_id {
            if let Some(worker) = lua_worker.as_ref()
                && worker.has_hook(HookEvent::OnChildDone)
                && let Ok(Some(decision)) = call_hook_draining(
                    worker,
                    HookEvent::OnChildDone,
                    serde_json::json!({
                        "child_id": cid,
                        "model": assignment.model,
                        "duration_ms": u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                        "lifeline": final_lifeline.to_string(),
                        "output": collected.text,
                    }),
                    sdk_bridge.as_ref(),
                    &mut SdkDrain {
                        rx: &mut sdk_rx,
                        emit: &mut emit,
                        log_events: &mut log_events,
                    },
                )
                .await
                && let Some(action) = decision.get("action").and_then(Value::as_str)
            {
                let ttl = decision.get("ttl_secs").and_then(Value::as_u64);
                final_lifeline = parse_child_lifeline(action, ttl);
            }

            if let Some(outcome) = child_mgr.finish_child(&cid, final_lifeline).await {
                match outcome {
                    ChildFinishOutcome::Waiting { model, lifeline } => {
                        let ev_wait = AgentEvent::ChildWaiting {
                            session_id: session_id.to_string(),
                            child_id: cid,
                            model,
                            lifeline,
                        };
                        emit(ev_wait.clone())?;
                        log_events.push(ev_wait);
                    }
                    ChildFinishOutcome::Released { model, reason } => {
                        let ev_rel = AgentEvent::ChildReleased {
                            session_id: session_id.to_string(),
                            child_id: cid,
                            model,
                            reason,
                        };
                        emit(ev_rel.clone())?;
                        log_events.push(ev_rel);
                    }
                    ChildFinishOutcome::StillInUse => {}
                }
            }
        }

        if let Some(ref st) = collected.stats {
            budgeter.record_backend_usage(st.prompt_tokens, &messages);
            final_stats = Some(st.clone());
        }
        if !collected.reasoning.is_empty() {
            log_events.push(AgentEvent::ReasoningDelta {
                session_id: session_id.to_string(),
                text: collected.reasoning.clone(),
            });
        }
        if !collected.text.is_empty() {
            log_events.push(AgentEvent::TokenDelta {
                session_id: session_id.to_string(),
                text: collected.text.clone(),
            });
        }

        let reasoning_opt = (!collected.reasoning.is_empty()).then_some(collected.reasoning);

        if collected.tool_calls.is_empty() {
            PrefixManager::push_assistant_turn(
                &mut messages,
                collected.text,
                reasoning_opt,
                Vec::new(),
            );
            let _ = strip_reasoning_from_history(&mut messages);
            break;
        }

        PrefixManager::push_assistant_turn(
            &mut messages,
            collected.text,
            reasoning_opt,
            collected.tool_calls.clone(),
        );

        let mut edited_files = Vec::new();
        for tc in &collected.tool_calls {
            let mut active_call = tc.clone();
            let ev_tc = AgentEvent::ToolCallObserved {
                session_id: session_id.to_string(),
                call_id: active_call.id.clone(),
                name: active_call.name.clone(),
                arguments_json: active_call.arguments.clone(),
            };
            emit(ev_tc.clone())?;
            log_events.push(ev_tc);

            let denied_reason = if let Some(worker) = lua_worker.as_ref()
                && worker.has_hook(HookEvent::PreToolCall)
            {
                apply_pre_tool_hook(
                    worker,
                    &mut active_call,
                    sdk_bridge.as_ref(),
                    &mut SdkDrain {
                        rx: &mut sdk_rx,
                        emit: &mut emit,
                        log_events: &mut log_events,
                    },
                )
                .await
            } else {
                None
            };

            let (output_text, truncated, summary) = if let Some(reason) = denied_reason {
                let msg = format!("tool_denied: {reason}");
                (msg.clone(), false, msg)
            } else if lua_tool_names.contains(&active_call.name)
                && let Some(worker) = lua_worker.as_ref()
            {
                let args_val: Value = serde_json::from_str(&active_call.arguments)
                    .unwrap_or_else(|_| Value::Object(Default::default()));
                let tool_fut = worker.call_tool(
                    &active_call.name,
                    args_val,
                    serde_json::json!({ "cwd": req.cwd }),
                    sdk_bridge.as_ref(),
                );
                match drain_sdk_events(tool_fut, &mut sdk_rx, &mut emit, &mut log_events).await {
                    Ok(res) => {
                        let out = res
                            .get("output")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| res.to_string());
                        (out, false, format!("lua tool {} ok", active_call.name))
                    }
                    Err(err) => (
                        format!("tool_error: {err}"),
                        false,
                        format!("lua tool {} failed: {err}", active_call.name),
                    ),
                }
            } else {
                let outcome = {
                    let mut ide_guard = ide.lock().await;
                    executor
                        .execute(&active_call, ide_guard.as_deref_mut())
                        .await
                };
                if let Some((file, hunks, applied)) = outcome.edit_info {
                    if applied {
                        edited_files.push(file.clone());
                    }
                    let ev_edit = AgentEvent::EditProposed {
                        session_id: session_id.to_string(),
                        file: file.clone(),
                        hunks,
                        applied,
                        summary: outcome.summary.clone(),
                    };
                    emit(ev_edit.clone())?;
                    log_events.push(ev_edit);

                    if applied
                        && let Some(worker) = lua_worker.as_ref()
                        && worker.has_hook(HookEvent::PostEdit)
                    {
                        let _ = call_hook_draining(
                            worker,
                            HookEvent::PostEdit,
                            serde_json::json!({ "file": file, "hunks": hunks }),
                            sdk_bridge.as_ref(),
                            &mut SdkDrain {
                                rx: &mut sdk_rx,
                                emit: &mut emit,
                                log_events: &mut log_events,
                            },
                        )
                        .await;
                    }
                }
                (outcome.output, outcome.truncated, outcome.summary)
            };

            let ev_res = AgentEvent::ToolResult {
                session_id: session_id.to_string(),
                call_id: active_call.id.clone(),
                name: active_call.name.clone(),
                truncated,
                summary,
            };
            emit(ev_res.clone())?;
            log_events.push(ev_res);

            let tool_suffix = if !edited_files.is_empty() && config.verify.auto_verify {
                let verify_out = verify_after_edits(
                    VerifyContext {
                        cwd: &req.cwd,
                        config,
                        profile,
                        harness_cpus,
                        nice_level,
                        edited_files: &edited_files,
                        prior_has_lsp_diagnostics: has_lsp_diagnostics,
                        ide: &ide,
                        lua_worker: lua_worker.as_ref(),
                        sdk: sdk_bridge.as_ref(),
                        role: assignment.role,
                    },
                    &mut SdkDrain {
                        rx: &mut sdk_rx,
                        emit: &mut emit,
                        log_events: &mut log_events,
                    },
                )
                .await;
                has_lsp_diagnostics = verify_out.has_lsp_diagnostics;
                if verify_out.escalate_think {
                    force_think = true;
                    repair_attempt += 1;
                }
                verify_out.suffix
            } else {
                None
            };

            PrefixManager::push_tool_result(
                &mut messages,
                active_call.id,
                output_text,
                tool_suffix.as_ref(),
            );
        }
    }

    if let Some(worker) = lua_worker.as_ref()
        && worker.has_hook(HookEvent::OnSessionEnd)
    {
        let _ = call_hook_draining(
            worker,
            HookEvent::OnSessionEnd,
            serde_json::json!({
                "session_id": session_id,
                "steps": steps_taken,
            }),
            sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sdk_rx,
                emit: &mut emit,
                log_events: &mut log_events,
            },
        )
        .await;
    }

    if let Some(ref stats) = final_stats {
        let ev_stats = AgentEvent::InferenceCompleted {
            session_id: session_id.to_string(),
            stats: stats.clone(),
        };
        emit(ev_stats.clone())?;
        log_events.push(ev_stats);
    }

    Ok(AgentRunResult {
        steps: steps_taken,
        final_stats,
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

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;
    use wisp_proto::{
        BackendKind, ConcurrencyGate, ModelClass, ModelProfile, ResidencyPolicy, TokenBudget,
    };

    use super::*;
    use crate::inference::{MockProvider, MockTurn, ToolCall};

    fn sample_profile() -> AdaptiveProfile {
        AdaptiveProfile {
            inference_threads: 5,
            subagent_threads: 2,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
            max_build_jobs: 2,
            max_num_ctx: 8192,
            max_tools_exposed: 4,
            residency_policy: ResidencyPolicy::CoResident,
            concurrency_gate: ConcurrencyGate::ThrottledConcurrent,
            token_budget: TokenBudget {
                system: 500,
                repo_map: 1000,
                target_ast: 2000,
                diagnostics: 800,
                history: 2000,
            },
            selected_fast_model: Some("mock-fast:0.6b".to_string()),
            selected_think_model: Some("mock-think:4b".to_string()),
            notes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn agent_loop_executes_search_replace_tool_and_completes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let target = dir.path().join("lib.rs");
        fs::write(&target, "pub fn val() -> i32 {\n    1\n}\n")?;

        let think_model = ModelProfile {
            name: "mock-think:4b".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: Some("Q4_K_M".to_string()),
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            class: ModelClass::Small,
            supports_tools: true,
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![think_model],
            vec![
                MockTurn {
                    reasoning_chunks: vec!["need to return 2".to_string()],
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "edit_file".to_string(),
                        arguments: r#"{"path":"lib.rs","blocks":[{"search":"    1\n","replace":"    2\n"}]}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["Updated val() to return 2.".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));

        let req = RunRequest {
            prompt: "Debug and fix lib.rs to return 2".to_string(),
            stdin_context: None,
            cwd: dir.path().display().to_string(),
            tier: Some(wisp_proto::ModelTier::Think),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-run-1",
                req: &req,
                config: &WispConfig::default(),
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: provider.clone(),
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: None,
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert_eq!(res.steps, 2);
        assert!(fs::read_to_string(&target)?.contains("    2\n"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::EditProposed { applied: true, .. }))
        );
        assert!(events.iter().any(
            |e| matches!(e, AgentEvent::TokenDelta { text, .. } if text.contains("Updated val()"))
        ));

        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].id_slot, Some(0));
        assert!(reqs[0].preserve_thinking);
        assert_eq!(
            reqs[1].messages[2].reasoning_content.as_deref(),
            Some("need to return 2")
        );
        Ok(())
    }

    #[tokio::test]
    async fn agent_runs_custom_lua_harness_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
        let has_lua = std::env::var_os("PATH")
            .map(|p| {
                std::env::split_paths(&p)
                    .any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
            })
            .unwrap_or(false);
        if !has_lua {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let target = dir.path().join("app.rs");
        fs::write(&target, "let v = 1;\n")?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.register_harness("lua_editor", {
  description = "Custom Lua harness editing via Rust SEARCH/REPLACE tool",
  run = function(ctx)
    local inf = wisp.infer({
      role = "think",
      id_slot = 0,
      reasoning_effort = "off",
      messages = { { role = "user", content = ctx.prompt } },
    })
    local tool_res = wisp.tool("edit_file", {
      path = "app.rs",
      blocks = { { search = "let v = 1;", replace = "let v = 99;" } }
    })
    return { text = inf.text .. " | " .. tool_res.summary }
  end
})
"#,
        )?;

        let cfg = WispConfig {
            lua_init_path: Some(init_lua),
            ..Default::default()
        };
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, &[], true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let _ = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;

        let provider = Arc::new(MockProvider::sample(vec!["lua-ok".to_string()]));
        let req = RunRequest {
            prompt: "bump v".to_string(),
            cwd: dir.path().display().to_string(),
            harness: Some("lua_editor".to_string()),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-lua-1",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: provider,
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: Some(worker),
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(fs::read_to_string(&target)?.contains("let v = 99;"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::EditProposed { applied: true, .. }))
        );
        Ok(())
    }

    #[tokio::test]
    async fn lua_on_child_done_and_child_sdk_control_lifelines()
    -> Result<(), Box<dyn std::error::Error>> {
        let has_lua = std::env::var_os("PATH")
            .map(|p| {
                std::env::split_paths(&p)
                    .any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
            })
            .unwrap_or(false);
        if !has_lua {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.setup({
  orchestrator = {
    mode = "orchestrator",
    child_lifeline = "wait_for_user",
  },
})

wisp.on("on_child_done", function(ev)
  if ev.child_id == "fast_sidecar" then
    return { action = "free" }
  end
end)
"#,
        )?;

        let mut cfg = WispConfig {
            lua_init_path: Some(init_lua),
            ..Default::default()
        };
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, &[], true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(&mut cfg, &state);
        assert_eq!(cfg.orchestrator.mode, OrchestrationMode::Orchestrator);
        assert_eq!(
            cfg.orchestrator.child_lifeline,
            ChildLifelinePolicy::WaitForUser
        );

        let think = Arc::new(MockProvider::sample(vec!["think".to_string()]));
        let fast = Arc::new(MockProvider::sample(vec!["commit: add tests".to_string()]));
        let child_mgr = Arc::new(ChildLifecycleManager::new());

        let req = RunRequest {
            prompt: "Write a commit message".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-child-1",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: think,
                fast_provider: Some(fast),
                think_model: "mock-think:4b".to_string(),
                fast_model: Some("mock-fast:0.6b".to_string()),
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: Some(worker),
                child_manager: Some(Arc::clone(&child_mgr)),
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::ChildReleased {
                child_id,
                reason,
                ..
            } if child_id == "fast_sidecar" && reason == "free_immediately"
        )));
        assert!(child_mgr.list_children().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn agent_respects_explicit_max_steps_and_bounds_verify_output()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let target = dir.path().join("lib.rs");
        fs::write(&target, "pub fn x() -> i32 { 1 }\n")?;

        let mut cfg = WispConfig {
            max_steps_default: 16,
            ..Default::default()
        };
        cfg.verify.auto_verify = true;
        cfg.verify.command = Some(
            "awk 'BEGIN { for (i = 1; i <= 500; i++) printf \"verify_err_%d_abcdefghijklmnopqrstuvwxyz0123456789\\n\", i; exit 1 }'".to_string(),
        );

        let think_model = ModelProfile {
            name: "mock-think:4b".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: Some("Q4_K_M".to_string()),
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            class: ModelClass::Small,
            supports_tools: true,
        };
        let edit_turn = MockTurn {
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "edit_file".to_string(),
                arguments: r#"{"path":"lib.rs","blocks":[{"search":"{ 1 }","replace":"{ 2 }"}]}"#
                    .to_string(),
            }],
            ..MockTurn::default()
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![think_model],
            vec![edit_turn.clone(), edit_turn.clone(), edit_turn],
        ));

        let req = RunRequest {
            prompt: "update lib.rs".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };

        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-steps-bound",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: provider.clone(),
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: None,
                child_manager: None,
            },
            |_| Ok(()),
        )
        .await?;

        assert_eq!(res.steps, 2);
        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 2);
        let tool_msg = reqs[1]
            .messages
            .iter()
            .find(|m| m.role == "tool")
            .ok_or("missing tool message with verify suffix")?;
        assert!(tool_msg.content.contains("omitted") || tool_msg.content.contains("truncated"));
        assert!(tool_msg.content.len() <= crate::context::budget::DEFAULT_MAX_TOOL_BYTES + 1024);
        Ok(())
    }
}
