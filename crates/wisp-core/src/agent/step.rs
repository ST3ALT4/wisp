//! Per-step memory mitigation, turn routing, child worker acquisition, and streamed inference.

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tokio::sync::Semaphore;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, DelegationRole, HostCapabilities, RunRequest,
    SubagentSchedulingMode,
};

use super::setup::PreparedSession;
use super::verify::{RouteHookInput, SdkDrain, apply_lua_route_hook, call_hook_draining};
use crate::child_manager::{ChildAcquireRequest, ChildFinishOutcome, ChildLifecycleManager};
use crate::config::WispConfig;
use crate::config::parsers::parse_child_lifeline;
use crate::error::CoreError;
use crate::inference::{
    ChatRequest, CollectedDelta, CollectedTurn, InferenceProvider, collect_stream_events,
};
use crate::orchestrator::WorkerAssignment;
use crate::sysprobe::probe_memory_snapshot;

pub(super) async fn mitigate_memory_and_compact<F>(
    session_id: &str,
    config: &WispConfig,
    profile: &AdaptiveProfile,
    think_provider: &Arc<dyn InferenceProvider>,
    child_mgr: &ChildLifecycleManager,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let mem = probe_memory_snapshot();
    let active_floor = config.effective_min_avail_ram_mib(mem.total_mib);
    let under_ram_pressure = mem.available_mib > 0 && mem.available_mib < active_floor;
    let under_swap_pressure = config.resources.max_swap_used_mib > 0
        && mem.swap_used_mib > config.resources.max_swap_used_mib;

    if under_ram_pressure || under_swap_pressure {
        let mut action = if under_swap_pressure {
            format!(
                "swap_pressure({}MiB)->emergency_compaction",
                mem.swap_used_mib
            )
        } else {
            "emergency_compaction".to_string()
        };
        sess.budgeter
            .clamp_max_ctx((profile.max_num_ctx / 2).max(2048));
        if let Some((before, after, dropped, delegated_to_fast)) = sess
            .orchestrator
            .compact_if_needed(&sess.budgeter, &mut sess.messages, 2, true)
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
            sess.log_events.push(ev_comp);
        }
        for (cid, cmodel, reason) in child_mgr.reap_idle_and_pressure(true).await {
            let ev_rel = AgentEvent::ChildReleased {
                session_id: session_id.to_string(),
                child_id: cid,
                model: cmodel,
                reason,
            };
            emit(ev_rel.clone())?;
            sess.log_events.push(ev_rel);
        }
        if under_ram_pressure && mem.available_mib < active_floor.saturating_sub(512).max(1024) {
            let _ = think_provider.erase_slot(config.models.primary_slot).await;
            action.push_str("+erase_slot");
        }
        let ev_mem = AgentEvent::MemoryPressure {
            session_id: Some(session_id.to_string()),
            available_ram_mib: mem.available_mib,
            threshold_mib: active_floor,
            action_taken: action,
        };
        emit(ev_mem.clone())?;
        sess.log_events.push(ev_mem);
    }

    if let Some((before, after, dropped, delegated_to_fast)) = sess
        .orchestrator
        .compact_if_needed(&sess.budgeter, &mut sess.messages, 4, false)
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
        sess.log_events.push(ev_comp);
    }
    Ok(())
}

pub(super) struct TurnExecutionInput<'a> {
    pub(super) session_id: &'a str,
    pub(super) step: u32,
    pub(super) repair_attempt: u32,
    pub(super) req: &'a RunRequest,
    pub(super) config: &'a WispConfig,
    pub(super) host: &'a HostCapabilities,
    pub(super) profile: &'a AdaptiveProfile,
    pub(super) lua_worker: Option<&'a Arc<LuaWorker>>,
    pub(super) child_mgr: &'a ChildLifecycleManager,
    pub(super) inference_semaphore: &'a Arc<Semaphore>,
    pub(super) fast_semaphore: &'a Arc<Semaphore>,
    pub(super) last_role: &'a mut Option<DelegationRole>,
}

pub(super) async fn execute_routed_turn<F>(
    input: TurnExecutionInput<'_>,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(DelegationRole, CollectedTurn), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let mut assignment = sess
        .orchestrator
        .assign_turn(
            &input.req.prompt,
            input.req.stdin_context.as_deref(),
            sess.has_lsp_diagnostics,
            input.repair_attempt,
            input.req.reasoning_override,
            sess.force_think,
        )
        .await;

    let mut step_lifeline = sess.default_child_lifeline;
    if let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnRoute)
        && let Some(life_override) = apply_lua_route_hook(
            worker,
            &sess.orchestrator,
            &mut assignment,
            RouteHookInput {
                prompt: &input.req.prompt,
                step: input.step,
                has_lsp_diagnostics: sess.has_lsp_diagnostics,
                language_id: sess.initial_language_id.as_deref(),
            },
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await
    {
        step_lifeline = life_override;
    }

    let active_child_id =
        maybe_acquire_fast_child(&input, &mut assignment, &mut step_lifeline, sess, emit).await?;

    if *input.last_role != Some(assignment.role) {
        *input.last_role = Some(assignment.role);
        let ev_del = AgentEvent::Delegated {
            session_id: input.session_id.to_string(),
            role: assignment.role,
            model: assignment.model.clone(),
            reasoning: assignment.decision.effort,
            reason: assignment.decision.reason.clone(),
        };
        emit(ev_del.clone())?;
        sess.log_events.push(ev_del);
    }

    let chat_req = ChatRequest {
        model: assignment.model.clone(),
        messages: Arc::from(sess.messages.as_slice()),
        num_ctx: sess.budgeter.max_num_ctx(),
        num_thread: assignment.num_thread,
        keep_alive: None,
        id_slot: assignment.id_slot,
        cache_prompt: true,
        reasoning_effort: Some(assignment.decision.effort),
        preserve_thinking: true,
        sampling: input
            .config
            .sampling
            .apply(assignment.decision.effort, assignment.decision.sampling),
        tools: sess.prefix.tools_arc(),
        tools_raw_json: sess.prefix.tools_raw_json(),
        tool_choice: None,
        response_format: None,
        grammar: None,
        stop: input.config.prompt.stop.clone(),
        chat_template_kwargs: input.config.prompt.chat_template_kwargs.clone(),
    };

    let use_fast_sem = assignment.role == DelegationRole::FastWorker
        && input.profile.subagent_mode == SubagentSchedulingMode::ReservedCoreConcurrent;
    let _permit = if use_fast_sem {
        input
            .fast_semaphore
            .acquire()
            .await
            .map_err(|_| CoreError::Internal("fast semaphore closed".to_string()))?
    } else {
        input
            .inference_semaphore
            .acquire()
            .await
            .map_err(|_| CoreError::Internal("inference semaphore closed".to_string()))?
    };

    let rx = assignment.provider.stream_chat(chat_req).await?;
    let sid = input.session_id;
    let collected = collect_stream_events(rx, |delta| match delta {
        CollectedDelta::Reasoning(r) => emit(AgentEvent::ReasoningDelta {
            session_id: sid.to_string(),
            text: r,
        }),
        CollectedDelta::Token(t) => emit(AgentEvent::TokenDelta {
            session_id: sid.to_string(),
            text: t,
        }),
    })
    .await?;
    drop(_permit);

    if let Some((cid, started_at, final_lifeline)) = active_child_id {
        finish_child_after_turn(
            input.session_id,
            cid,
            started_at,
            final_lifeline,
            &assignment.model,
            &collected.text,
            input.lua_worker,
            input.child_mgr,
            sess,
            emit,
        )
        .await?;
    }

    Ok((assignment.role, collected))
}

async fn maybe_acquire_fast_child<F>(
    input: &TurnExecutionInput<'_>,
    assignment: &mut WorkerAssignment,
    step_lifeline: &mut ChildLifelinePolicy,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<Option<(String, Instant, ChildLifelinePolicy)>, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    if assignment.role != DelegationRole::FastWorker {
        return Ok(None);
    }

    let mut cancel_child = false;
    if let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnChildStart)
        && let Ok(Some(patch)) = call_hook_draining(
            worker,
            HookEvent::OnChildStart,
            serde_json::json!({
                "child_id": "fast_sidecar",
                "role": "fast_worker",
                "model": assignment.model,
                "prompt": input.req.prompt,
                "lifeline": step_lifeline.to_string(),
                "step": input.step,
            }),
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await
    {
        if patch.get("cancel").and_then(Value::as_bool) == Some(true) {
            cancel_child = true;
        }
        if let Some(raw_life) = patch.get("lifeline").and_then(Value::as_str) {
            let ttl = patch.get("idle_ttl_secs").and_then(Value::as_u64);
            *step_lifeline = parse_child_lifeline(raw_life, ttl);
        }
        if let Some(model_over) = patch.get("model").and_then(Value::as_str) {
            assignment.model = model_over.to_string();
        }
    }

    if cancel_child {
        *assignment = sess
            .orchestrator
            .assign_turn(
                &input.req.prompt,
                input.req.stdin_context.as_deref(),
                sess.has_lsp_diagnostics,
                input.repair_attempt,
                input.req.reasoning_override,
                true,
            )
            .await;
        return Ok(None);
    }

    let acq = input
        .child_mgr
        .acquire_child(ChildAcquireRequest {
            child_id: "fast_sidecar",
            role: "fast_worker",
            model: &assignment.model,
            slot_id: input.config.orchestrator.child_slot,
            lifeline: *step_lifeline,
            config: input.config,
            host: input.host,
            profile: input.profile,
            external_provider: Some(Arc::clone(&assignment.provider)),
        })
        .await?;
    assignment.provider = acq.provider;
    if acq.newly_spawned {
        let ev_spawn = AgentEvent::ChildSpawned {
            session_id: input.session_id.to_string(),
            child_id: acq.child_id.clone(),
            role: acq.role,
            model: acq.model,
            managed_pid: acq.managed_pid,
        };
        emit(ev_spawn.clone())?;
        sess.log_events.push(ev_spawn);
    }
    Ok(Some((acq.child_id, Instant::now(), *step_lifeline)))
}

#[allow(clippy::too_many_arguments)]
async fn finish_child_after_turn<F>(
    session_id: &str,
    cid: String,
    started_at: Instant,
    mut final_lifeline: ChildLifelinePolicy,
    model: &str,
    output_text: &str,
    lua_worker: Option<&Arc<LuaWorker>>,
    child_mgr: &ChildLifecycleManager,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    if let Some(worker) = lua_worker
        && worker.has_hook(HookEvent::OnChildDone)
        && let Ok(Some(decision)) = call_hook_draining(
            worker,
            HookEvent::OnChildDone,
            serde_json::json!({
                "child_id": cid,
                "model": model,
                "duration_ms": u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                "lifeline": final_lifeline.to_string(),
                "output": output_text,
            }),
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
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
                sess.log_events.push(ev_wait);
            }
            ChildFinishOutcome::Released { model, reason } => {
                let ev_rel = AgentEvent::ChildReleased {
                    session_id: session_id.to_string(),
                    child_id: cid,
                    model,
                    reason,
                };
                emit(ev_rel.clone())?;
                sess.log_events.push(ev_rel);
            }
            ChildFinishOutcome::StillInUse => {}
        }
    }
    Ok(())
}
