//! Daemon RPC dispatch and streaming `ask` / `run` session handlers.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use futures_util::StreamExt;
use tokio::net::UnixStream;
use tokio_util::codec::{Framed, LinesCodec};
use uuid::Uuid;
use wisp_proto::{
    AgentEvent, AskRequest, MAX_RPC_LINE_BYTES, ModelProfile, PROTOCOL_VERSION, RpcMethod,
    RpcPayload, RpcRequest, RpcResponse, RunRequest, SessionSummary, WarmRequest,
};

use super::approval::{PendingApprovals, RpcApprover};
use super::ipc::{send_error, send_event, send_frame};
use crate::tools::approval::SharedApprover;

/// Capacity of the per-request event channel between a running session and its socket.
///
/// [`stream_rpc_events`] drains this channel before polling the session again, so the queue
/// only has to absorb what one poll of the session emits. That burst is bounded by the
/// provider's 64-item stream channel, but a single SSE chunk can expand into several deltas,
/// so 64 slots could overflow (aborting `run`, or dropping tokens in `ask`). 1024 keeps it
/// bounded with ample headroom.
const RPC_EVENT_CAPACITY: usize = 1024;
use super::runtime::{DaemonRuntime, RoleSwitch};
use crate::agent::{AgentLoopContext, build_system_prompt, run_agent_loop};
use crate::config::WispConfig;
use crate::context::instructions::instructions_event;
use crate::error::CoreError;
use crate::gates::probe_model_devices;
use crate::inference::llamacpp::take_start_notices;
use crate::inference::sampling::sampling_for_effort;
use crate::inference::{ChatMessage, ChatRequest, InferenceProvider, collect_stream_events};
use crate::lua_bridge::PrefixTarget;
use crate::routing::{MAIN_ROLE, default_effort};
use crate::store::{ChatTurn, unix_epoch_secs};
use crate::sysprobe::{
    assumed_context_notice, compute_adaptive_profile, probe_host_for_config, resolve_harness_cpus,
};

pub(super) async fn handle_connection(
    stream: UnixStream,
    rt: Arc<DaemonRuntime>,
) -> Result<(), CoreError> {
    let mut framed = Framed::new(stream, LinesCodec::new_with_max_length(MAX_RPC_LINE_BYTES));

    while let Some(line_res) = framed.next().await {
        let line = match line_res {
            Ok(l) => l,
            Err(err) => {
                let err_frame = RpcResponse::Error {
                    id: String::new(),
                    code: "framing_error".to_string(),
                    message: err.to_string(),
                };
                let _ = send_frame(&mut framed, &err_frame).await;
                break;
            }
        };

        if line.trim().is_empty() {
            continue;
        }

        let req: RpcRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(err) => {
                let err_frame = RpcResponse::Error {
                    id: String::new(),
                    code: "invalid_request".to_string(),
                    message: err.to_string(),
                };
                send_frame(&mut framed, &err_frame).await?;
                continue;
            }
        };

        if req.version != PROTOCOL_VERSION {
            let err_frame = RpcResponse::Error {
                id: req.id,
                code: "version_mismatch".to_string(),
                message: format!(
                    "expected protocol version {PROTOCOL_VERSION}, got {}",
                    req.version
                ),
            };
            send_frame(&mut framed, &err_frame).await?;
            continue;
        }

        let req_id = req.id.clone();
        match req.call {
            RpcMethod::Ping => {
                let status = rt.build_status().await;
                send_result(&mut framed, req_id, RpcPayload::Pong(Box::new(status))).await?;
            }
            RpcMethod::Doctor => {
                let report = rt.build_doctor_report().await;
                send_result(&mut framed, req_id, RpcPayload::Doctor(Box::new(report))).await?;
            }
            RpcMethod::ListSessions { query, limit } => {
                match rt.store.list_sessions(query.as_deref(), limit) {
                    Ok(sessions) => {
                        send_result(&mut framed, req_id, RpcPayload::Sessions(sessions)).await?;
                    }
                    Err(err) => send_error(&mut framed, &req_id, &CoreError::from(err)).await?,
                }
            }
            RpcMethod::Ask(ask_req) => {
                if let Err(err) = handle_ask(&rt, &req_id, ask_req, &mut framed).await {
                    let err = explain_missing_model(&rt, err).await;
                    send_error(&mut framed, &req_id, &err).await?;
                }
            }
            RpcMethod::Run(run_req) => {
                if let Err(err) = handle_run(&rt, &req_id, run_req, &mut framed).await {
                    let err = explain_missing_model(&rt, err).await;
                    send_error(&mut framed, &req_id, &err).await?;
                }
            }
            RpcMethod::ReloadLua => match rt.reload_lua().await {
                Ok((hooks, tools, harnesses)) => {
                    send_result(
                        &mut framed,
                        req_id,
                        RpcPayload::Reloaded {
                            hooks,
                            tools,
                            harnesses,
                        },
                    )
                    .await?;
                }
                Err(err) => send_error(&mut framed, &req_id, &err).await?,
            },
            RpcMethod::ListChildren => {
                let list = rt.child_manager.list_children().await;
                send_result(&mut framed, req_id, RpcPayload::Children(list)).await?;
            }
            RpcMethod::ReleaseChild { child_id } => {
                let released = rt
                    .child_manager
                    .release_child(child_id.as_deref(), "user_released")
                    .await;
                let remaining = rt.child_manager.list_children().await;
                if let Some(id) = child_id.filter(|_| released.is_empty()) {
                    let why = if remaining.iter().any(|c| c.child_id == id) {
                        "is busy with a run"
                    } else {
                        "is not loaded (`wisp status` lists child models)"
                    };
                    let err = CoreError::Config(format!("`{id}` {why}"));
                    send_error(&mut framed, &req_id, &err).await?;
                    continue;
                }
                send_result(&mut framed, req_id, RpcPayload::Children(remaining)).await?;
            }
            RpcMethod::Shutdown => {
                send_result(&mut framed, req_id, RpcPayload::ShuttingDown).await?;
                rt.shutdown_signal.notify_one();
                break;
            }
            // Replies are consumed by the running session's stream loop; one arriving here
            // has nothing waiting for it.
            RpcMethod::ApprovalReply { .. } => {
                let err = CoreError::Config("no run is waiting for this approval".to_string());
                send_error(&mut framed, &req_id, &err).await?;
            }
            RpcMethod::Warm(warm_req) => {
                if warm_req.start {
                    let decided = super::warm::spawn_warm(&rt, warm_req);
                    // Report the state after the warm-up claimed the slot (`warming`); a
                    // model server still starting must not hold up the reply for long.
                    let _ = tokio::time::timeout(WARM_REPLY_WAIT, decided).await;
                }
                let status = rt.warm.status();
                send_result(&mut framed, req_id, RpcPayload::KvPrefix(status)).await?;
            }
        }
    }

    Ok(())
}

/// Longest a `Warm` reply waits for its warm-up to start, so it can report `warming`.
const WARM_REPLY_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// A request that failed to reach a backend while no model is configured gets a setup hint
/// instead of a bare transport error.
async fn explain_missing_model(rt: &DaemonRuntime, err: CoreError) -> CoreError {
    if !matches!(err, CoreError::Http(_) | CoreError::Inference(_)) {
        return err;
    }
    match rt.config.read().await.missing_model_message() {
        Some(msg) => CoreError::Config(msg),
        None => err,
    }
}

async fn send_result(
    framed: &mut Framed<UnixStream, LinesCodec>,
    id: String,
    payload: RpcPayload,
) -> Result<(), CoreError> {
    send_frame(framed, &RpcResponse::Result { id, payload }).await
}

/// System prompt of `wisp ask`, which has no tools.
const ASK_SYSTEM_PROMPT: &str =
    "You are wisp, a concise, accurate coding assistant. Answer directly without fluff.";

async fn handle_ask(
    rt: &Arc<DaemonRuntime>,
    req_id: &str,
    mut ask: AskRequest,
    framed: &mut Framed<UnixStream, LinesCodec>,
) -> Result<(), CoreError> {
    rt.reload_if_config_changed().await?;
    let mut cfg = rt.config.read().await.clone();
    let lua_worker = rt
        .resolve_lua_worker_for_cwd(Path::new(&ask.cwd), &mut cfg)
        .await?;
    // Settle roles before taking the inference permit: a swap waits for running sessions,
    // and those may be waiting for this permit.
    let roles = setup_roles(rt, &mut cfg, &BTreeMap::new(), &mut ask.model_override).await?;
    let _infer_permit = rt.gates.for_main(&cfg).acquire().await;
    // An ask sends its own prompt on main's slot, replacing the session prefix there.
    rt.warm.lost("replaced by an ask");

    let host = probe_host_for_config(&cfg);
    let models = roles.models.clone();
    if models.is_empty() && ask.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }

    let profile = compute_adaptive_profile(&host, &models, &cfg, ask.model_override.as_deref());
    let model = ask
        .model_override
        .clone()
        .or_else(|| profile.selected_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

    let primary_provider = Arc::clone(&roles.main_provider);
    {
        let mut active = rt.active_model.lock().await;
        if let Some(prev) = active.as_deref()
            && prev != model
        {
            let _ = primary_provider.unload_model(prev).await;
        }
        *active = Some(model.clone());
    }

    let session_id = Uuid::new_v4().to_string();
    let full_prompt = compose_prompt(&ask);
    let summary = SessionSummary {
        id: session_id.clone(),
        cwd: ask.cwd.clone(),
        role: MAIN_ROLE.to_string(),
        model: model.clone(),
        title: derive_title(&ask.prompt),
        created_at: unix_epoch_secs(),
    };
    let mut log_events =
        begin_rpc_session(rt, framed, req_id, &summary, &full_prompt, &profile).await?;
    emit_switches(
        framed,
        req_id,
        &session_id,
        &roles.switches,
        &mut log_events,
    )
    .await?;

    let effort = default_effort(None, cfg.roles.main_reasoning_effort, 0);

    let built = build_system_prompt(
        &cfg,
        ASK_SYSTEM_PROMPT,
        PrefixTarget {
            kind: "ask",
            cwd: &ask.cwd,
            model: &model,
            ctx: profile.max_num_ctx,
            read_only: false,
        },
        Vec::new(),
        Some(&lua_worker),
    )
    .await;
    if let Some(text) = built.hook_error {
        let ev = AgentEvent::Notice {
            session_id: session_id.clone(),
            text,
        };
        send_event(framed, req_id, &ev).await?;
        log_events.push(ev);
    }
    let instructions = built.instructions;
    if !instructions.sources.is_empty() {
        let ev = instructions_event(&session_id, &instructions);
        send_event(framed, req_id, &ev).await?;
        log_events.push(ev);
    }
    let formatted_user = cfg.prompt.format_user_prompt(&full_prompt);
    let chat_req = ChatRequest {
        model,
        messages: Arc::new(vec![
            ChatMessage::system(built.system),
            ChatMessage::user(formatted_user),
        ]),
        num_ctx: profile.max_num_ctx,
        num_thread: Some(profile.inference_threads),
        keep_alive: None,
        id_slot: Some(cfg.models.primary_slot),
        cache_prompt: true,
        reasoning_effort: Some(effort),
        preserve_thinking: false,
        sampling: sampling_for_effort(effort, cfg.roles.main_max_tokens, &cfg.sampling),
        tools: Arc::new(Vec::new()),
        tools_raw_json: None,
        tool_choice: None,
        response_format: None,
        grammar: None,
        stop: cfg.prompt.stop.clone(),
        chat_template_kwargs: cfg.prompt.chat_template_kwargs.clone(),
    };

    let rx = primary_provider.stream_chat(chat_req).await?;
    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel::<AgentEvent>(RPC_EVENT_CAPACITY);
    let sid = session_id.clone();
    let collect_fut = collect_stream_events(rx, cfg.agent.stop_repeats, move |delta| {
        let _ = ev_tx.try_send(delta.into_event(&sid));
        Ok(())
    });

    let collected = stream_rpc_events(
        collect_fut,
        ev_rx,
        framed,
        req_id,
        &mut Forwarded::default(),
        None,
    )
    .await?;

    if !collected.text.is_empty() {
        log_events.push(AgentEvent::TokenDelta {
            session_id: session_id.clone(),
            text: collected.text,
        });
    }
    let stopped = match (collected.stuck, collected.cut_off) {
        (true, _) => Some(crate::inference::REPEAT_NOTICE),
        (_, true) => Some(crate::agent::CUT_OFF_NOTICE),
        _ => None,
    };
    if let Some(text) = stopped {
        let ev = AgentEvent::Notice {
            session_id: session_id.clone(),
            text: text.to_string(),
        };
        send_event(framed, req_id, &ev).await?;
        log_events.push(ev);
    }
    if let Some(ref stats) = collected.stats {
        let ev_stats = AgentEvent::InferenceCompleted {
            session_id: session_id.clone(),
            stats: stats.clone(),
        };
        send_event(framed, req_id, &ev_stats).await?;
        log_events.push(ev_stats);
    }

    finish_rpc_session(
        rt,
        framed,
        req_id,
        &session_id,
        log_events,
        !collected.stuck && !collected.cut_off,
        RpcPayload::AskDone {
            session_id: session_id.clone(),
            stats: collected.stats,
        },
    )
    .await
}

async fn handle_run(
    rt: &Arc<DaemonRuntime>,
    req_id: &str,
    mut run_req: RunRequest,
    framed: &mut Framed<UnixStream, LinesCodec>,
) -> Result<(), CoreError> {
    rt.reload_if_config_changed().await?;
    let mut cfg = rt.config.read().await.clone();
    let host = probe_host_for_config(&cfg);
    let harness_cpus = resolve_harness_cpus(&host, &cfg);
    let lua_worker = rt
        .resolve_lua_worker_for_cwd(Path::new(&run_req.cwd), &mut cfg)
        .await?;
    let role_overrides = std::mem::take(&mut run_req.roles);
    let roles = setup_roles(rt, &mut cfg, &role_overrides, &mut run_req.model_override).await?;
    if let Some(works_as) = run_req.assistant_works_as {
        let assistant = cfg.assistant.as_mut().ok_or_else(|| {
            CoreError::Config(
                "--assistant: no assistant; set roles.assistant in init.lua or pick one with --role assistant=<model>"
                    .to_string(),
            )
        })?;
        assistant.works_as = works_as;
        // A worker is called when main delegates; only a thinker is called when main is stuck.
        assistant.on_ask = true;
        assistant.on_stuck &= works_as == wisp_proto::WorksAs::Thinker;
    }
    let models = roles.models.clone();
    if models.is_empty() && run_req.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }

    let profile = compute_adaptive_profile(&host, &models, &cfg, run_req.model_override.as_deref());
    let main_model = run_req
        .model_override
        .clone()
        .or_else(|| profile.selected_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

    let prior_chat = match run_req.continue_session.as_deref() {
        Some(id) if !id.trim().is_empty() => rt.store.load_chat(id.trim())?,
        _ => Vec::new(),
    };
    let prior_chat_copy = prior_chat.clone();

    let session_id = Uuid::new_v4().to_string();
    let summary = SessionSummary {
        id: session_id.clone(),
        cwd: run_req.cwd.clone(),
        role: MAIN_ROLE.to_string(),
        model: main_model.clone(),
        title: derive_title(&run_req.prompt),
        created_at: unix_epoch_secs(),
    };
    let mut log_events =
        begin_rpc_session(rt, framed, req_id, &summary, &run_req.prompt, &profile).await?;
    emit_switches(
        framed,
        req_id,
        &session_id,
        &roles.switches,
        &mut log_events,
    )
    .await?;
    let assumed = assumed_context_notice(&models, &cfg, &summary.model);
    for text in take_start_notices().into_iter().chain(assumed) {
        let ev = AgentEvent::Notice {
            session_id: session_id.clone(),
            text,
        };
        send_event(framed, req_id, &ev).await?;
        log_events.push(ev);
    }
    // The run queues behind a warm-up on main's gate and then reuses what it prefilled.
    if let Some(eta) = rt.warm.warming_eta() {
        let text = match eta {
            Some(secs) if secs > 0 => format!("finishing warm-up… ~{secs} s"),
            _ => "finishing warm-up…".to_string(),
        };
        let ev = AgentEvent::Notice {
            session_id: session_id.clone(),
            text,
        };
        send_event(framed, req_id, &ev).await?;
        log_events.push(ev);
    }
    rt.warm.set_target(WarmRequest {
        cwd: run_req.cwd.clone(),
        read_only: run_req.read_only,
        roles: role_overrides.clone(),
        start: true,
    });

    let (tx, rx) = tokio::sync::mpsc::channel::<AgentEvent>(RPC_EVENT_CAPACITY);
    let primary_provider = Arc::clone(&roles.main_provider);
    // Also with auto-approve: edits inside `.git` are asked about anyway.
    let interactive = run_req.interactive_approval;
    let approvals = PendingApprovals::default();
    let approver = interactive.then(|| {
        SharedApprover(Arc::new(RpcApprover::new(
            session_id.clone(),
            tx.clone(),
            approvals.clone(),
        )))
    });
    let assistant_provider = match cfg.assistant.as_ref() {
        Some(a) if cfg.role_keys.main.as_deref() == Some(a.model_key.as_str()) => {
            Some(Arc::clone(&primary_provider))
        }
        Some(a) => Some(crate::build_provider_for_backend(&a.backend)?),
        None => None,
    };

    let run_future = run_agent_loop(
        AgentLoopContext {
            session_id: &session_id,
            req: &run_req,
            config: &cfg,
            profile: &profile,
            harness_cpus: &harness_cpus,
            main_provider: primary_provider,
            main_model,
            assistant_provider,
            gates: rt.gates.clone(),
            lua_worker: Some(lua_worker),
            child_manager: Some(Arc::clone(&rt.child_manager)),
            prior_chat,
            approver,
            edit_journal: Some(rt.store.edit_journal(&session_id)),
        },
        move |ev| {
            tx.try_send(ev)
                .map_err(|e| CoreError::Internal(format!("event stream buffer full: {e}")))
        },
    );

    let mut seen = Forwarded::default();
    let run_res = match stream_rpc_events(
        run_future,
        rx,
        framed,
        req_id,
        &mut seen,
        interactive.then_some(&approvals),
    )
    .await
    {
        Ok(res) => res,
        Err(e) => {
            // Client went away (Ctrl-C) or the run failed: keep what happened so far.
            end_run_leases(rt, &session_id, true).await;
            persist_interrupted_run(
                rt,
                &session_id,
                log_events,
                seen,
                prior_chat_copy,
                &run_req.prompt,
                &e,
            );
            return Err(e);
        }
    };
    end_run_leases(rt, &session_id, false).await;
    log_events.extend(run_res.log_events);
    if let Some(key) = run_res.main_prefix {
        let stats = run_res.final_stats.as_ref();
        let cached = stats.map_or(0, |s| {
            s.total_prompt_tokens().saturating_add(s.decode_tokens)
        });
        let prefill = stats.map(|s| (s.prompt_tokens, s.prefill_tok_per_sec()));
        rt.warm.turn_done(key, cached, prefill);
    }
    // Every run saves its chat, so any session can be continued with `--continue <id>`.
    if let Err(e) = rt.store.save_chat(&session_id, &run_res.chat) {
        tracing::warn!(error = %e, session = %session_id, "could not save chat");
    }

    finish_rpc_session(
        rt,
        framed,
        req_id,
        &session_id,
        log_events,
        run_res.complete,
        RpcPayload::RunDone {
            session_id: session_id.clone(),
            steps: run_res.steps,
            complete: run_res.complete,
            stats: run_res.final_stats,
        },
    )
    .await
}

async fn begin_rpc_session(
    rt: &DaemonRuntime,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    summary: &SessionSummary,
    stored_prompt: &str,
    profile: &wisp_proto::AdaptiveProfile,
) -> Result<Vec<AgentEvent>, CoreError> {
    rt.store.create_session(summary, stored_prompt)?;

    let ev_started = AgentEvent::SessionStarted {
        session_id: summary.id.clone(),
        role: summary.role.clone(),
        model: summary.model.clone(),
        cwd: summary.cwd.clone(),
    };
    let ev_profile = AgentEvent::ProfileComputed {
        session_id: summary.id.clone(),
        profile: profile.clone(),
    };
    send_event(framed, req_id, &ev_started).await?;
    send_event(framed, req_id, &ev_profile).await?;
    Ok(vec![ev_started, ev_profile])
}

/// What [`stream_rpc_events`] forwarded so far, kept so an interrupted run can still be saved.
#[derive(Default)]
struct Forwarded {
    /// Every forwarded event except per-token deltas.
    events: Vec<AgentEvent>,
    /// Answer text streamed since the last tool call (the partial final answer).
    partial_answer: String,
}

impl Forwarded {
    fn record(&mut self, ev: &AgentEvent) {
        match ev {
            AgentEvent::TokenDelta { text, .. } => self.partial_answer.push_str(text),
            AgentEvent::ReasoningDelta { .. } => {}
            other => {
                if matches!(other, AgentEvent::ToolCallObserved { .. }) {
                    self.partial_answer.clear();
                }
                self.events.push(other.clone());
            }
        }
    }
}

async fn stream_rpc_events<Fut, T>(
    fut: Fut,
    mut rx: tokio::sync::mpsc::Receiver<AgentEvent>,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    seen: &mut Forwarded,
    approvals: Option<&PendingApprovals>,
) -> Result<T, CoreError>
where
    Fut: std::future::Future<Output = Result<T, CoreError>>,
{
    tokio::pin!(fut);
    // Once every sender is gone `recv()` is instantly `None`; keep selecting on it and the
    // biased loop would spin forever without polling `fut` again.
    let mut rx_open = true;
    loop {
        tokio::select! {
            biased;
            maybe_ev = rx.recv(), if rx_open => {
                match maybe_ev {
                    Some(ev) => {
                        seen.record(&ev);
                        send_event(framed, req_id, &ev).await?;
                    }
                    None => rx_open = false,
                }
            }
            // The client answers approvals on this connection, and its EOF means the user quit
            // (Ctrl-C): stop the run instead of generating for nobody.
            incoming = framed.next() => {
                let Some(Ok(line)) = incoming else {
                    return Err(CoreError::DaemonUnavailable(
                        "client disconnected during the run".to_string(),
                    ));
                };
                match (serde_json::from_str::<RpcRequest>(&line), approvals) {
                    (
                        Ok(RpcRequest { call: RpcMethod::ApprovalReply { approval_id, decision }, .. }),
                        Some(pending),
                    ) => {
                        pending.resolve(&approval_id, decision);
                    }
                    (Ok(other), _) => {
                        let err = CoreError::Config(
                            "this connection is busy with a run; open another one".to_string(),
                        );
                        send_error(framed, &other.id, &err).await?;
                    }
                    (Err(_), _) => {}
                }
            }
            res = &mut fut => {
                while let Ok(ev) = rx.try_recv() {
                    seen.record(&ev);
                    send_event(framed, req_id, &ev).await?;
                }
                return res;
            }
        }
    }
}

/// Save what an interrupted or failed run produced, so it shows up in `wisp sessions` with
/// its events and can be resumed with `--continue <id>`.
fn persist_interrupted_run(
    rt: &DaemonRuntime,
    session_id: &str,
    mut log_events: Vec<AgentEvent>,
    seen: Forwarded,
    mut chat: Vec<ChatTurn>,
    prompt: &str,
    err: &CoreError,
) {
    log_events.extend(seen.events);
    log_events.push(AgentEvent::Notice {
        session_id: session_id.to_string(),
        text: format!("run interrupted: {err}"),
    });
    if let Err(e) = rt.store.append_events(session_id, &log_events) {
        tracing::warn!(error = %e, session = %session_id, "could not save interrupted events");
    }
    chat.push(ChatTurn {
        role: "user".to_string(),
        content: prompt.to_string(),
        ..ChatTurn::default()
    });
    let partial = seen.partial_answer.trim();
    if !partial.is_empty() {
        chat.push(ChatTurn {
            role: "assistant".to_string(),
            content: format!("{partial}\n[interrupted]"),
            ..ChatTurn::default()
        });
    }
    if let Err(e) = rt.store.save_chat(session_id, &chat) {
        tracing::warn!(error = %e, session = %session_id, "could not save interrupted chat");
    }
}

/// Free any child server this run still holds a lease on: a run that failed or was interrupted
/// mid-turn never reached its normal release, and a leased child is exempt from reaping.
async fn end_run_leases(rt: &DaemonRuntime, session_id: &str, failed: bool) {
    for (child, model, reason) in rt.child_manager.end_session(session_id, failed).await {
        tracing::info!(%child, %model, %reason, "released child server at end of run");
    }
}

async fn finish_rpc_session(
    rt: &DaemonRuntime,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    session_id: &str,
    mut log_events: Vec<AgentEvent>,
    complete: bool,
    payload: RpcPayload,
) -> Result<(), CoreError> {
    let ev_done = AgentEvent::SessionFinished {
        session_id: session_id.to_string(),
        complete,
    };
    send_event(framed, req_id, &ev_done).await?;
    log_events.push(ev_done);
    rt.store.append_events(session_id, &log_events)?;

    send_frame(
        framed,
        &RpcResponse::Result {
            id: req_id.to_string(),
            payload,
        },
    )
    .await
}

fn compose_prompt(ask: &AskRequest) -> String {
    match ask.stdin_context.as_deref() {
        Some(ctx) if !ctx.trim().is_empty() => {
            format!("{}\n\n```text\n{}\n```", ask.prompt.trim(), ctx.trim_end())
        }
        _ => ask.prompt.trim().to_string(),
    }
}

fn derive_title(prompt: &str) -> String {
    let first_line = prompt.lines().next().unwrap_or("Untitled session").trim();
    let mut out = String::new();
    for ch in first_line.chars().take(72) {
        out.push(ch);
    }
    if out.is_empty() {
        "Untitled session".to_string()
    } else {
        out
    }
}

/// What a run needs after its roles are settled.
pub(super) struct RoleSetup<'a> {
    /// Held for the whole run, so no other client swaps a server out from under it.
    _swap: tokio::sync::RwLockReadGuard<'a, ()>,
    /// Roles whose model was swapped for this run.
    pub(super) switches: Vec<RoleSwitch>,
    /// Provider for `main` (the daemon's own, or one for the switched-in model).
    pub(super) main_provider: Arc<dyn InferenceProvider>,
    /// Models `main`'s server reports.
    pub(super) models: Vec<ModelProfile>,
}

/// Refuse a `--model` name that main's server does not serve: some servers would answer with
/// whatever model they have loaded. Names in the config and servers without a list are trusted.
async fn check_served_model(
    cfg: &WispConfig,
    provider: &dyn InferenceProvider,
    name: &str,
) -> Result<(), CoreError> {
    let configured = std::iter::once(&cfg.backend)
        .chain(cfg.model_endpoints.values())
        .filter(|ep| ep.same_server(&cfg.backend))
        .any(|ep| ep.model.as_deref() == Some(name));
    if configured {
        return Ok(());
    }
    let Some(served) = provider.served_models().await? else {
        return Ok(());
    };
    // Ollama lists `name:latest` for a model pulled as `name`.
    if served
        .iter()
        .any(|s| s == name || s.strip_suffix(":latest") == Some(name))
    {
        return Ok(());
    }
    const SHOWN: usize = 20;
    let mut list = served
        .iter()
        .take(SHOWN)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    if served.len() > SHOWN {
        list.push_str(&format!(", and {} more", served.len() - SHOWN));
    }
    let keys: Vec<&str> = cfg.model_endpoints.keys().map(String::as_str).collect();
    let keys = if keys.is_empty() {
        "none".to_string()
    } else {
        keys.join(", ")
    };
    Err(CoreError::Config(format!(
        "--model {name}: no such model (in init.lua: {keys}; on main's server: {list})"
    )))
}

/// Settle which model fills `main` and `assistant` for this run and bind `cfg` to them.
///
/// `roles` (and a `--model` that names a `models` key) pick the models; a role not named runs
/// on the config's choice. When that differs from what is loaded, the daemon swaps servers.
pub(super) async fn setup_roles<'a>(
    rt: &'a DaemonRuntime,
    cfg: &mut WispConfig,
    roles: &BTreeMap<String, String>,
    model_override: &mut Option<String>,
) -> Result<RoleSetup<'a>, CoreError> {
    let want = wanted_role_models(cfg, roles, model_override)?;
    let (swap, switches) = rt.ensure_role_models(cfg, &want).await?;
    let config_main = cfg.role_keys.main.clone();
    for (role, key) in &want {
        if cfg.role_model_key(role) != Some(key.as_str()) {
            cfg.bind_role_model(role, key)?;
        }
    }
    if let Some(raw) = model_override.take() {
        *model_override = cfg.resolve_model_arg(&raw)?;
    }
    probe_model_devices(cfg).await?;
    let (main_provider, models) = if cfg.role_keys.main == config_main {
        (
            rt.primary_provider().await,
            rt.discover_models_cached(false).await?,
        )
    } else {
        let provider = crate::build_provider_for_backend(&cfg.backend)?;
        let models = provider.discover_models().await?;
        (provider, models)
    };
    if let Some(name) = model_override.as_deref() {
        check_served_model(cfg, main_provider.as_ref(), name).await?;
    }
    Ok(RoleSetup {
        _swap: swap,
        switches,
        main_provider,
        models,
    })
}

/// Whether running with these `roles` overrides would swap a model server first.
pub(super) async fn role_switch_pending(
    rt: &DaemonRuntime,
    cfg: &WispConfig,
    roles: &BTreeMap<String, String>,
) -> Result<bool, CoreError> {
    let want = wanted_role_models(cfg, roles, &mut None)?;
    Ok(!rt.pending_switches(cfg, &want).await.is_empty())
}

/// The `models` key each switchable role (`main`, `assistant`) should run on for this request.
fn wanted_role_models(
    cfg: &WispConfig,
    roles: &BTreeMap<String, String>,
    model_override: &mut Option<String>,
) -> Result<Vec<(&'static str, String)>, CoreError> {
    let mut want: Vec<(&'static str, String)> = Vec::new();
    if cfg.model_endpoints.is_empty() {
        if !roles.is_empty() {
            return Err(CoreError::Config(
                "switching models needs `models` (or `dirs`) in init.lua".to_string(),
            ));
        }
    } else {
        if let Some(other) = roles
            .keys()
            .find(|r| !matches!(r.as_str(), "main" | "assistant"))
        {
            return Err(CoreError::Config(format!(
                "role `{other}` cannot be switched per run (use main or assistant; other roles switch from on_route)"
            )));
        }
        let main = match roles.get("main") {
            Some(r) => Some(cfg.find_model_key(r)?),
            // `--model <key>` is `--role main=<key>`; anything else is a served model name.
            None => match model_override.as_deref().map(|raw| cfg.find_model_key(raw)) {
                Some(Ok(key)) => {
                    *model_override = None;
                    Some(key)
                }
                _ => cfg.role_keys.main.clone(),
            },
        };
        if let Some(key) = main {
            want.push(("main", key));
        }
        let assistant = match roles.get("assistant") {
            Some(r) => Some(cfg.find_model_key(r)?),
            None => cfg.role_model_key("assistant").map(str::to_string),
        };
        if let Some(key) = assistant {
            want.push(("assistant", key));
        }
    }
    Ok(want)
}

/// Tell the client (and the session log) which roles changed model.
async fn emit_switches(
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    session_id: &str,
    switches: &[RoleSwitch],
    log_events: &mut Vec<AgentEvent>,
) -> Result<(), CoreError> {
    for s in switches {
        let ev = AgentEvent::ModelSwitched {
            session_id: session_id.to_string(),
            role: s.role.clone(),
            from: s.from.clone(),
            to: s.to.clone(),
        };
        send_event(framed, req_id, &ev).await?;
        log_events.push(ev);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test(flavor = "current_thread")]
    async fn stream_completes_after_event_senders_drop_early()
    -> Result<(), Box<dyn std::error::Error>> {
        let (a, _b) = UnixStream::pair()?;
        let mut framed = Framed::new(a, LinesCodec::new());
        let (tx, rx) = tokio::sync::mpsc::channel::<AgentEvent>(4);
        let fut = async move {
            drop(tx);
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok::<u32, CoreError>(7)
        };
        let out = tokio::time::timeout(
            Duration::from_secs(2),
            stream_rpc_events(fut, rx, &mut framed, "r", &mut Forwarded::default(), None),
        )
        .await??;
        assert_eq!(out, 7);
        Ok(())
    }
}
