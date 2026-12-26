//! Per-step memory mitigation, compaction, role routing, on-demand role servers, and streamed inference.

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AdaptiveProfile, AgentEvent, ChildLifelinePolicy, RunRequest};

use super::setup::PreparedSession;
use super::verify::{RouteHookInput, SdkDrain, apply_lua_route_hook, call_hook_draining};
use crate::child_manager::{ChildAcquireRequest, ChildFinishOutcome, ChildLifecycleManager};
use crate::config::WispConfig;
use crate::config::parsers::{after_from_lua, after_words};
use crate::context::budget::{apply_compaction, split_for_compaction, work_digest};
use crate::error::CoreError;
use crate::inference::llamacpp::take_start_notices;
use crate::inference::{ChatMessage, ChatRequest, CollectedTurn, collect_stream_events};
use crate::pressure::PressurePlan;
use crate::routing::{MAIN_ROLE, TurnAssignment};
use crate::sysprobe::{PressureLevel, classify_pressure, probe_memory_psi, probe_memory_snapshot};

pub(super) async fn mitigate_memory_and_compact<F>(
    session_id: &str,
    config: &WispConfig,
    profile: &AdaptiveProfile,
    lua_worker: Option<&Arc<LuaWorker>>,
    child_mgr: &ChildLifecycleManager,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let mem = probe_memory_snapshot();
    let policy = crate::sysprobe::PressurePolicy::from_config(config, mem.total_mib);
    let psi = probe_memory_psi();
    let level = classify_pressure(&mem, psi, &policy);

    // Occupied swap alone is not pressure; act once per episode, not on every step.
    if let Some(level) = sess.mem_latch.admit(level) {
        // A model on another machine uses none of this one's memory: giving up its context or
        // cache frees nothing here, whatever a hook answers.
        let spare_remote_main = |plan: PressurePlan| {
            if config.backend.is_remote() {
                PressurePlan {
                    unload_idle: plan.unload_idle,
                    ..PressurePlan::default()
                }
            } else {
                plan
            }
        };
        let mut plan = spare_remote_main(PressurePlan::for_level(level, profile.max_num_ctx));
        if let Some(worker) = lua_worker
            && worker.has_hook(HookEvent::OnMemoryPressure)
        {
            let payload = plan.payload(
                level,
                &mem,
                policy.floor_mib,
                Some((session_id, profile.max_num_ctx)),
            );
            let mut drain = SdkDrain {
                session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            };
            if let Ok(Some(answer)) = call_hook_draining(
                worker,
                HookEvent::OnMemoryPressure,
                payload,
                sess.sdk_bridge.as_ref(),
                &mut drain,
            )
            .await
                && let Err(e) = plan.apply(&answer)
            {
                drain.notice(format!("on_memory_pressure: {e}; ignored"));
            }
            plan = spare_remote_main(plan);
        }
        let mut actions: Vec<String> = Vec::new();
        if let Some(cap) = plan.max_ctx {
            sess.budgeter.clamp_max_ctx(cap);
            actions.push(format!("clamp_ctx({cap})"));
        }
        if plan.compact {
            compact_history(session_id, lua_worker, sess, 2, true, false, emit).await?;
            actions.push("compact".to_string());
        }
        let mut reaped = 0usize;
        for (cid, cmodel, reason) in child_mgr.reap_idle_and_pressure(plan.unload_idle).await {
            reaped += 1;
            let ev_rel = AgentEvent::ChildReleased {
                session_id: session_id.to_string(),
                child_id: cid,
                model: cmodel,
                reason,
            };
            emit(ev_rel.clone())?;
            sess.log_events.push(ev_rel);
        }
        if reaped > 0 {
            actions.push(format!("reap({reaped})"));
        }
        if plan.erase_slot {
            let main = sess.roles.main();
            match main.provider.erase_slot(main.id_slot).await {
                Ok(()) => actions.push("erase_slot".to_string()),
                // llama-server refuses slot actions without `--slot-save-path`.
                Err(err) => {
                    tracing::warn!(error = %err, "memory pressure: could not erase main's slot")
                }
            }
        }
        if !actions.is_empty() {
            let trigger = match (level, psi) {
                (PressureLevel::Stall, Some(p)) => format!("mem_stall(psi={p:.1}%)"),
                (PressureLevel::Stall, None) => {
                    format!("swap({}MiB)+low_headroom", mem.swap_used_mib)
                }
                (PressureLevel::Low, _) => "ram_low".to_string(),
                _ => "ram_critical".to_string(),
            };
            let ev_mem = AgentEvent::MemoryPressure {
                session_id: Some(session_id.to_string()),
                available_ram_mib: mem.available_mib,
                threshold_mib: policy.floor_mib,
                action_taken: format!("{trigger}->{}", actions.join("+")),
            };
            emit(ev_mem.clone())?;
            sess.log_events.push(ev_mem);
        }
    }

    let keep_recent = sess.compaction_keep_recent;
    compact_history(session_id, lua_worker, sess, keep_recent, false, true, emit).await?;
    // Last line of defence: one oversized prompt or tool result must not exceed the window.
    let shrunk = sess.budgeter.fit_to_window(&mut sess.messages);
    if shrunk > 0 {
        tracing::info!(
            shrunk,
            "shrunk oversized messages to fit the context window"
        );
    }
    Ok(())
}

/// Fold older turns into one summary message when the budget says so (or `force`).
///
/// The summary is a structured deterministic digest. With `agent.compaction.summarizer` set
/// (and `allow_llm`), that role's model adds a few lines of notes on top; the recorded facts
/// stay deterministic. A Lua `on_compact` hook returning `{ summary = "..." }` overrides both.
pub(super) async fn compact_history<F>(
    session_id: &str,
    lua_worker: Option<&Arc<LuaWorker>>,
    sess: &mut PreparedSession,
    mut keep_recent: usize,
    force: bool,
    allow_llm: bool,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    if !force && !sess.budgeter.should_compact(&sess.messages) {
        return Ok(());
    }
    let before = sess.budgeter.estimate_tokens(&sess.messages);
    let Some((_, mut middle, _)) = split_for_compaction(&sess.messages, keep_recent) else {
        return Ok(());
    };
    let mut digest = work_digest(middle);
    let mut digest_text = digest.render();
    let mut recent_agent_text = recent_assistant_text(middle);
    let payload = serde_json::json!({
        "messages": middle
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect::<Vec<_>>(),
        "digest": digest_text,
        "before_tokens": before,
        "forced": force,
    });

    let mut lua_summary = None;
    if let Some(worker) = lua_worker
        && worker.has_hook(HookEvent::OnCompact)
        && let Ok(Some(patch)) = call_hook_draining(
            worker,
            HookEvent::OnCompact,
            payload,
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await
    {
        // A forced compaction must free room, so Lua can neither skip it nor keep more.
        if !force && patch.get("skip").and_then(Value::as_bool) == Some(true) {
            return Ok(());
        }
        if let Some(n) = patch.get("keep_recent").and_then(Value::as_u64) {
            let n = usize::try_from(n).unwrap_or(usize::MAX).max(1);
            keep_recent = if force { n.min(keep_recent) } else { n };
            let Some((_, fewer, _)) = split_for_compaction(&sess.messages, keep_recent) else {
                return Ok(());
            };
            middle = fewer;
            digest = work_digest(middle);
            digest_text = digest.render();
            recent_agent_text = recent_assistant_text(middle);
        }
        lua_summary = patch
            .get("summary")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(ToString::to_string);
    }

    let mut summary = digest_text.clone();
    let mut source = "digest".to_string();
    if let Some(text) = lua_summary {
        summary = text;
        source = "lua".to_string();
    } else if allow_llm
        && !sess.compaction_summarizer_on_main
        && let Some(role) = sess.compaction_summarizer.as_deref()
        && sess.roles.get(role).is_some_and(|r| r.on_main_server)
    {
        // A different prompt on main's single slot would evict main's KV cache, and the
        // next step would re-read the whole conversation: keep the digest instead.
        if !sess.summarizer_skip_noticed {
            sess.summarizer_skip_noticed = true;
            let ev = AgentEvent::Notice {
                session_id: session_id.to_string(),
                text: format!(
                    "agent.compaction.summarizer: role `{role}` runs on main's server, where it would evict \
                     main's KV cache; kept the deterministic digest. Point the role at a model on \
                     its own server to get notes, or set `summarizer_on_main = true`"
                ),
            };
            emit(ev.clone())?;
            sess.log_events.push(ev);
        }
    } else if allow_llm && let Some(role) = sess.compaction_summarizer.clone() {
        let messages = summarizer_messages(
            sess.compaction_system_prompt.as_deref(),
            &digest_text,
            &recent_agent_text,
        );
        match run_summarizer(sess, &role, messages, emit).await? {
            Ok(notes) => {
                digest.set_notes(&notes);
                summary = digest.render();
                source = format!("llm:{role}");
            }
            Err(why) => {
                let ev = AgentEvent::Notice {
                    session_id: session_id.to_string(),
                    text: format!(
                        "compaction notes from role `{role}` failed ({why}); kept the deterministic digest"
                    ),
                };
                emit(ev.clone())?;
                sess.log_events.push(ev);
            }
        }
    }

    let dropped = apply_compaction(&mut sess.messages, &summary, keep_recent);
    if dropped == 0 {
        return Ok(());
    }
    // The full diagnostics may be gone from history, so the next failure must repeat them.
    sess.last_diagnostics = None;
    sess.compacted = true;
    sess.run_start = index_after_compaction(sess.run_start, dropped);
    if let Some(assistant) = sess.assistant.as_mut() {
        assistant.transcript_compacted(dropped);
    }
    let ev = AgentEvent::ContextCompacted {
        session_id: session_id.to_string(),
        before_tokens: before,
        after_tokens: sess.budgeter.estimate_tokens(&sess.messages),
        dropped_turns: dropped,
        lua_summary: source == "lua",
        summarizer: Some(source),
    };
    emit(ev.clone())?;
    sess.log_events.push(ev);
    Ok(())
}

/// Where the message at `index` is once the `dropped` messages after the system prompt became one
/// summary (at 1): on the summary when it was among them.
pub(super) fn index_after_compaction(index: usize, dropped: usize) -> usize {
    if index > dropped {
        index - dropped + 1
    } else {
        index.min(1)
    }
}

/// Most recent assistant prose sent to the compaction summarizer.
const SUMMARIZER_AGENT_MESSAGES: usize = 8;
const SUMMARIZER_MESSAGE_CHARS: usize = 600;
const SUMMARIZER_TOTAL_CHARS: usize = 4000;
/// Output cap for the summarizer: a handful of bullets.
const SUMMARIZER_MAX_TOKENS: u64 = 300;

const SUMMARIZER_SYSTEM: &str = "You keep the working notes of a coding agent. Its older messages are being removed to free context. \
The recorded facts below (files, commands, problems) are kept automatically. \
Write at most 6 short bullet points covering only what the facts do not: decisions made and why, the current plan, and what is left to do. \
Earlier notes appear under \"Notes:\"; carry forward what still matters. \
Do not repeat file lists or commands. Do not guess: leave out anything unclear. Output only the bullets.";

/// The agent's latest prose in `middle`, oldest first, bounded for a small summarizer prompt.
fn recent_assistant_text(middle: &[crate::inference::ChatMessage]) -> String {
    let mut picked: Vec<String> = Vec::new();
    let mut total = 0usize;
    for m in middle.iter().rev().filter(|m| m.role == "assistant") {
        let text = m.content.trim();
        if text.is_empty() {
            continue;
        }
        let cut: String = text.chars().take(SUMMARIZER_MESSAGE_CHARS).collect();
        total += cut.len();
        if total > SUMMARIZER_TOTAL_CHARS || picked.len() >= SUMMARIZER_AGENT_MESSAGES {
            break;
        }
        picked.push(cut);
    }
    picked.reverse();
    picked
        .iter()
        .map(|t| format!("- {t}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Chat messages for the summarizer: the digest plus recent agent prose, never the raw
/// transcript, so the prompt stays around 1-2k tokens even on a full context.
fn summarizer_messages(system: Option<&str>, digest: &str, recent_agent_text: &str) -> Value {
    let recent = if recent_agent_text.is_empty() {
        "(none)"
    } else {
        recent_agent_text
    };
    serde_json::json!([
        { "role": "system", "content": system.unwrap_or(SUMMARIZER_SYSTEM) },
        {
            "role": "user",
            "content": format!(
                "Recorded facts:\n{digest}\n\nRecent agent messages (oldest first):\n{recent}"
            ),
        },
    ])
}

/// Ask `role` for compaction notes through the Host SDK `infer` path (so on-demand role
/// servers, leases and gates work as for `wisp.infer`), bounded by the session timeout.
///
/// The outer error is a failed `emit` (client gone); the inner one is why no notes came back.
async fn run_summarizer<F>(
    sess: &mut PreparedSession,
    role: &str,
    messages: Value,
    emit: &mut F,
) -> Result<Result<String, String>, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    use wisp_lua::runtime::HostSdkHandler;
    let params = serde_json::json!({
        "role": role,
        "messages": messages,
        "reasoning_effort": "off",
        "sampling": { "max_tokens": SUMMARIZER_MAX_TOKENS, "temperature": 0.2 },
    });
    let limit = sess.compaction_timeout;
    let bridge = Arc::clone(&sess.sdk_bridge);
    let fut = tokio::time::timeout(limit, bridge.handle_sdk_call("infer", params));
    tokio::pin!(fut);
    // The notes are not the agent's reply: keep other events, drop streamed text.
    let mut forward = |ev: AgentEvent, log: &mut Vec<AgentEvent>| -> Result<(), CoreError> {
        if matches!(
            ev,
            AgentEvent::TokenDelta { .. } | AgentEvent::ReasoningDelta { .. }
        ) {
            return Ok(());
        }
        emit(ev.clone())?;
        log.push(ev);
        Ok(())
    };
    let res = loop {
        tokio::select! {
            biased;
            Some(ev) = sess.sdk_rx.recv() => forward(ev, &mut sess.log_events)?,
            res = &mut fut => break res,
        }
    };
    while let Ok(ev) = sess.sdk_rx.try_recv() {
        forward(ev, &mut sess.log_events)?;
    }
    Ok(match res {
        Err(_) => Err(format!("no answer within {}s", limit.as_secs())),
        Ok(Err(e)) => Err(e.to_string()),
        Ok(Ok(v)) => match v.get("text").and_then(Value::as_str).map(str::trim) {
            Some(text) if !text.is_empty() => Ok(text.to_string()),
            _ => Err("empty answer".to_string()),
        },
    })
}

pub(super) struct TurnExecutionInput<'a> {
    pub(super) session_id: &'a str,
    pub(super) step: u32,
    pub(super) repair_attempt: u32,
    pub(super) req: &'a RunRequest,
    pub(super) config: &'a WispConfig,
    pub(super) lua_worker: Option<&'a Arc<LuaWorker>>,
    pub(super) child_mgr: &'a ChildLifecycleManager,
    pub(super) last_role: &'a mut Option<String>,
}

/// An on-demand role server leased for one turn.
struct ChildLease {
    child_id: String,
    started_at: Instant,
    lifeline: ChildLifelinePolicy,
    keep_on_error: bool,
}

/// Run one turn on `main`, or on whichever role Lua's `on_route` picks.
pub(super) async fn execute_routed_turn<F>(
    input: TurnExecutionInput<'_>,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(String, CollectedTurn), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let roles = Arc::clone(&sess.roles);
    let mut assignment = roles.assign(roles.main(), None, input.repair_attempt);
    let mut lifeline = None;
    if let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnRoute)
    {
        lifeline = apply_lua_route_hook(
            worker,
            &roles,
            &mut assignment,
            RouteHookInput {
                prompt: &input.req.prompt,
                step: input.step,
                repair_attempt: input.repair_attempt,
                has_lsp_diagnostics: sess.has_lsp_diagnostics,
                language_id: sess.initial_language_id.as_deref(),
            },
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                session_id: input.session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await;
    }

    let lease = maybe_acquire_role_server(&input, &mut assignment, lifeline, sess, emit).await?;

    if input.last_role.as_deref() != Some(assignment.role.as_str()) {
        *input.last_role = Some(assignment.role.clone());
        let ev_del = AgentEvent::Delegated {
            session_id: input.session_id.to_string(),
            role: assignment.role.clone(),
            model: assignment.model.clone(),
            reasoning: assignment.effort,
            reason: assignment.reason.clone(),
        };
        emit(ev_del.clone())?;
        sess.log_events.push(ev_del);
    }

    // A role's own rules are added for this turn only, so other roles never see them. After the
    // system prompt they make the server read the history again; at the end it stays cached.
    let mut added_to: Option<(usize, usize)> = None;
    if let Some(role) = roles.get(&assignment.role)
        && let Some(rules) = role.system_prompt.as_deref()
    {
        let at = if role.system_prompt_at_end {
            sess.messages.len().checked_sub(1)
        } else {
            (sess.messages.first().is_some_and(|m| m.role == "system")).then_some(0)
        };
        if let Some((at, message)) = at.and_then(|at| Some((at, sess.messages.get_mut(at)?))) {
            added_to = Some((at, message.content.len()));
            message.content.push_str("\n\n");
            message.content.push_str(rules.trim());
        }
    }

    // Lend the history to the request instead of copying it every step; it comes back below.
    let num_ctx = sess.sdk_bridge.context_for(
        &assignment.role,
        &assignment.model,
        sess.budgeter.max_num_ctx(),
        sess.budgeter.estimate_tokens(&sess.messages),
    );
    let history = Arc::new(std::mem::take(&mut sess.messages));
    let chat_req = ChatRequest {
        model: assignment.model.clone(),
        messages: Arc::clone(&history),
        num_ctx,
        num_thread: assignment.num_thread,
        keep_alive: None,
        id_slot: assignment.id_slot,
        cache_prompt: true,
        reasoning_effort: Some(assignment.effort),
        preserve_thinking: assignment.keep_thinking,
        sampling: assignment.sampling,
        tools: sess.prefix.tools_arc(),
        tools_raw_json: sess.prefix.tools_raw_json(),
        tool_choice: None,
        response_format: None,
        grammar: None,
        stop: input.config.prompt.stop.clone(),
        chat_template_kwargs: input.config.prompt.chat_template_kwargs.clone(),
    };

    let permit = match assignment.gate.as_ref() {
        Some(gate) => Some(gate.acquire().await),
        None => None,
    };
    let sid = input.session_id;
    let streamed = match assignment.provider.stream_chat(chat_req).await {
        Ok(rx) => {
            let stop_repeats = input.config.agent.stop_repeats;
            collect_stream_events(rx, stop_repeats, |delta| emit(delta.into_event(sid))).await
        }
        Err(e) => Err(e.into()),
    };
    drop(permit);
    sess.messages = without_role_rules(reclaim_history(history), added_to);
    let collected = match streamed {
        Ok(c) => c,
        Err(e) => {
            // Still hand the leased role server back so its lifeline applies; a failed
            // stream must not leave it running forever.
            if let Some(lease) = lease {
                let _ = finish_role_server(&input, lease, &assignment.model, "", true, sess, emit)
                    .await;
            }
            return Err(e);
        }
    };

    if collected.stuck {
        let ev = AgentEvent::Notice {
            session_id: sid.to_string(),
            text: crate::inference::REPEAT_NOTICE.to_string(),
        };
        emit(ev.clone())?;
        sess.log_events.push(ev);
    }
    if let Some(lease) = lease {
        finish_role_server(
            &input,
            lease,
            &assignment.model,
            &collected.text,
            false,
            sess,
            emit,
        )
        .await?;
    }
    Ok((assignment.role, collected))
}

/// Drop the role rules added to a message for one turn.
fn without_role_rules(
    mut messages: Vec<ChatMessage>,
    added_to: Option<(usize, usize)>,
) -> Vec<ChatMessage> {
    if let Some((at, len)) = added_to
        && let Some(message) = messages.get_mut(at)
    {
        message.content.truncate(len);
    }
    messages
}

/// Take the history back from a finished request; copies only if a provider task still holds it.
pub(super) fn reclaim_history(history: Arc<Vec<ChatMessage>>) -> Vec<ChatMessage> {
    Arc::try_unwrap(history).unwrap_or_else(|shared| (*shared).clone())
}

/// Start (or reuse) the routed role's own server when wisp manages it on demand.
///
/// `on_child_start` may patch `model` and `after`, or return `{ cancel = true }` to run the turn
/// on `main` instead.
async fn maybe_acquire_role_server<F>(
    input: &TurnExecutionInput<'_>,
    assignment: &mut TurnAssignment,
    route_lifeline: Option<ChildLifelinePolicy>,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<Option<ChildLease>, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let roles = Arc::clone(&sess.roles);
    let Some(role) = roles.get(&assignment.role) else {
        return Ok(None);
    };
    let Some(backend) = role.on_demand.as_ref() else {
        return Ok(None);
    };
    let child_id = format!("role:{}", role.name);
    let mut lifeline = route_lifeline.unwrap_or(role.lifeline);

    let (after, keep_warm_secs) = after_words(lifeline);
    if let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnChildStart)
        && let Ok(Some(patch)) = call_hook_draining(
            worker,
            HookEvent::OnChildStart,
            serde_json::json!({
                "child_id": child_id,
                "role": role.name,
                "model": assignment.model,
                "prompt": input.req.prompt,
                "after": after,
                "keep_warm_secs": keep_warm_secs,
                "step": input.step,
            }),
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                session_id: input.session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await
    {
        if patch.get("cancel").and_then(Value::as_bool) == Some(true) {
            *assignment = roles.assign(roles.main(), None, input.repair_attempt);
            assignment.reason = format!("on_child_start cancelled role {}", role.name);
            return Ok(None);
        }
        lifeline = patched_after("on_child_start", &patch, lifeline, input, sess, emit);
        if let Some(model) = patch.get("model").and_then(Value::as_str) {
            assignment.model = model.to_string();
        }
    }

    let acq = input
        .child_mgr
        .acquire_child(ChildAcquireRequest {
            owner: input.session_id,
            child_id: &child_id,
            role: &role.name,
            model: &assignment.model,
            slot_id: role.id_slot,
            lifeline,
            config: input.config,
            backend: Some(backend),
            provider: Arc::clone(&assignment.provider),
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
    let mut drain = SdkDrain {
        session_id: input.session_id,
        rx: &mut sess.sdk_rx,
        emit,
        log_events: &mut sess.log_events,
    };
    for text in take_start_notices() {
        drain.notice(text);
    }
    Ok(Some(ChildLease {
        child_id: acq.child_id,
        started_at: Instant::now(),
        lifeline,
        keep_on_error: role.keep_on_error,
    }))
}

/// The `after` a hook returned, or `current` when it returned none or an invalid one.
fn patched_after<F>(
    hook: &str,
    patch: &Value,
    current: ChildLifelinePolicy,
    input: &TurnExecutionInput<'_>,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> ChildLifelinePolicy
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    match after_from_lua(patch) {
        Ok(policy) => policy.unwrap_or(current),
        Err(e) => {
            SdkDrain {
                session_id: input.session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            }
            .notice(format!("{hook}: {e}; ignored"));
            current
        }
    }
}

/// Apply the lifeline (possibly changed by `on_child_done`) once the turn finished.
async fn finish_role_server<F>(
    input: &TurnExecutionInput<'_>,
    lease: ChildLease,
    model: &str,
    output_text: &str,
    failed: bool,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let ChildLease {
        child_id,
        started_at,
        mut lifeline,
        keep_on_error,
    } = lease;
    let (after, keep_warm_secs) = after_words(lifeline);
    if let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnChildDone)
        && let Ok(Some(decision)) = call_hook_draining(
            worker,
            HookEvent::OnChildDone,
            serde_json::json!({
                "child_id": child_id,
                "model": model,
                "duration_ms": u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                "after": after,
                "keep_warm_secs": keep_warm_secs,
                "output": output_text,
            }),
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                session_id: input.session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await
    {
        lifeline = patched_after("on_child_done", &decision, lifeline, input, sess, emit);
    }

    let ev = match input
        .child_mgr
        .finish_child_as(
            Some(input.session_id),
            &child_id,
            lifeline,
            failed && !keep_on_error,
        )
        .await
    {
        Some(ChildFinishOutcome::Waiting { model, lifeline }) => AgentEvent::ChildWaiting {
            session_id: input.session_id.to_string(),
            child_id,
            model,
            lifeline,
        },
        Some(ChildFinishOutcome::Released { model, reason }) => AgentEvent::ChildReleased {
            session_id: input.session_id.to_string(),
            child_id,
            model,
            reason,
        },
        Some(ChildFinishOutcome::StillInUse) | None => return Ok(()),
    };
    emit(ev.clone())?;
    sess.log_events.push(ev);
    Ok(())
}

/// Whether `role` is the main role.
pub(super) fn is_main(role: &str) -> bool {
    role == MAIN_ROLE
}

/// Default wrapper for tool results fed back to a model in text mode.
pub(super) const DEFAULT_TEXT_RESULT_TEMPLATE: &str =
    "<tool_response name=\"{name}\">\n{output}\n</tool_response>";

/// Run the Lua `on_response` hook on a finished model turn.
///
/// The hook sees `{ text, tool_calls, role, step, native_tool_calls }` and may return
/// `{ text = "...", tool_calls = { { name, arguments, id? }, ... }, text_mode?, result_template? }`.
/// Returns the result template when the turn is in *text mode*: the hook supplied tool calls
/// the model wrote as plain text (no native calls), so history must stay plain text too.
pub(super) async fn apply_response_hook<F>(
    session_id: &str,
    lua_worker: Option<&Arc<LuaWorker>>,
    role: &str,
    step: u32,
    collected: &mut CollectedTurn,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Option<String>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let worker = lua_worker.filter(|w| w.has_hook(HookEvent::OnResponse))?;
    let native = !collected.tool_calls.is_empty();
    let payload = serde_json::json!({
        "text": collected.text,
        "role": role,
        "step": step,
        "native_tool_calls": native,
        "tool_calls": collected
            .tool_calls
            .iter()
            .map(|tc| serde_json::json!({
                "id": tc.id,
                "name": tc.name,
                "arguments": serde_json::from_str::<Value>(&tc.arguments)
                    .unwrap_or_else(|_| Value::String(tc.arguments.clone())),
            }))
            .collect::<Vec<_>>(),
    });
    let patch = call_hook_draining(
        worker,
        HookEvent::OnResponse,
        payload,
        sess.sdk_bridge.as_ref(),
        &mut SdkDrain {
            session_id,
            rx: &mut sess.sdk_rx,
            emit,
            log_events: &mut sess.log_events,
        },
    )
    .await
    .ok()
    .flatten()?;

    if let Some(text) = patch.get("text").and_then(Value::as_str) {
        collected.text = text.to_string();
    }
    let replaced = parse_hook_tool_calls(patch.get("tool_calls"), step);
    let supplied = replaced.is_some();
    if let Some(calls) = replaced {
        collected.tool_calls = calls;
    }
    let text_mode = patch
        .get("text_mode")
        .and_then(Value::as_bool)
        .unwrap_or(supplied && !native);
    (text_mode && !collected.tool_calls.is_empty()).then(|| {
        patch
            .get("result_template")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_TEXT_RESULT_TEMPLATE)
            .to_string()
    })
}

/// Parse `tool_calls` returned by `on_response` (`None` = not returned, keep the model's).
/// An empty Lua table arrives as `{}` and means "no tool calls".
fn parse_hook_tool_calls(
    val: Option<&Value>,
    step: u32,
) -> Option<Vec<crate::inference::ToolCall>> {
    let val = val?;
    if val.as_object().is_some_and(serde_json::Map::is_empty) {
        return Some(Vec::new());
    }
    let calls = val
        .as_array()?
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let name = c.get("name").and_then(Value::as_str)?.to_string();
            let arguments = match c.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(v) if !v.is_null() => {
                    // An empty Lua table encodes as `{}` or `[]`; both mean "no arguments".
                    if v.as_array().is_some_and(Vec::is_empty) {
                        "{}".to_string()
                    } else {
                        v.to_string()
                    }
                }
                _ => "{}".to_string(),
            };
            let id = c
                .get("id")
                .and_then(Value::as_str)
                .map_or_else(|| format!("text_{step}_{i}"), str::to_string);
            Some(crate::inference::ToolCall {
                id,
                name,
                arguments,
            })
        })
        .collect();
    Some(calls)
}

/// Fill a text-mode result template (`{name}`, `{output}`).
pub(super) fn render_text_result(template: &str, name: &str, output: &str) -> String {
    template.replace("{name}", name).replace("{output}", output)
}
