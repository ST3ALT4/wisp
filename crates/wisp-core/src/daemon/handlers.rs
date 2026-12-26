//! Daemon RPC dispatch and streaming `ask` / `run` session handlers.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use futures_util::StreamExt;
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio_util::codec::{Framed, LinesCodec};
use uuid::Uuid;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AdaptiveProfile, AgentEvent, AskRequest, MAX_RPC_LINE_BYTES, ModelProfile, PROTOCOL_VERSION,
    RpcMethod, RpcPayload, RpcRequest, RpcResponse, RunRequest, SessionSummary, WarmRequest,
};

use super::approval::{PendingApprovals, RpcApprover};
use super::client::{Attending, Client, Happened};
use super::ipc::{RESTART_ADVICE, VERSION_MISMATCH, send_error, send_frame};
use super::life::Counted;
use super::outbox::{is_client_gone, stopped_during_session, stopping};
use super::runs::Notes;
use super::runtime::{DaemonRuntime, Models, RoleSwitch, Snapshot};
use super::server::SHUTDOWN_WAIT;
use super::transcript::Transcript;
use crate::tools::approval::SharedApprover;

/// Capacity of the per-request event channel between a running session and its socket.
///
/// [`Client::attend`] drains this channel before polling the session again, so the queue
/// only has to absorb what one poll of the session emits. That burst is bounded by the
/// provider's 64-item stream channel, but a single SSE chunk can expand into several deltas,
/// so 64 slots could overflow (aborting `run`, or dropping tokens in `ask`). 1024 keeps it
/// bounded with ample headroom.
const RPC_EVENT_CAPACITY: usize = 1024;
use crate::agent::{AgentLoopContext, build_system_prompt, run_agent_loop};
use crate::config::WispConfig;
use crate::context::instructions::instructions_event;
use crate::error::CoreError;
use crate::gates::probe_model_devices;
use crate::ide_adapters::UserWait;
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

        let req = match parse_request(&line) {
            Ok(req) => req,
            Err(refusal) => {
                send_frame(&mut framed, &refusal).await?;
                continue;
            }
        };

        let req_id = req.id.clone();
        match req.call {
            RpcMethod::Ping => {
                let status = rt.build_status().await;
                send_result(&mut framed, req_id, RpcPayload::Pong(Box::new(status))).await?;
            }
            RpcMethod::Build => {
                let build = rt.build.clone();
                let active_runs = rt.life.active();
                let payload = RpcPayload::Build { build, active_runs };
                send_result(&mut framed, req_id, payload).await?;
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
                let mut client = Client::new(&mut framed, &req_id);
                match rt.life.admit() {
                    Ok(admitted) => {
                        let done = handle_ask(&rt, ask_req, &mut client).await;
                        conclude(&rt, &req_id, client, done, Some(admitted)).await?;
                    }
                    Err(e) => conclude(&rt, &req_id, client, Err(e), None).await?,
                }
            }
            RpcMethod::Run(run_req) => {
                let mut client = Client::new(&mut framed, &req_id);
                match rt.life.admit() {
                    Ok(admitted) => {
                        let done = handle_run(&rt, run_req, &mut client).await;
                        conclude(&rt, &req_id, client, done, Some(admitted)).await?;
                    }
                    Err(e) => conclude(&rt, &req_id, client, Err(e), None).await?,
                }
            }
            RpcMethod::ReloadLua => match rt.reload_lua().await {
                Ok((hooks, tools, harnesses)) => {
                    if let Some(text) = rt.postponed_note().await {
                        let event = AgentEvent::Notice {
                            session_id: String::new(),
                            text,
                        };
                        let id = req_id.clone();
                        send_frame(&mut framed, &RpcResponse::Event { id, event }).await?;
                    }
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
            call @ (RpcMethod::Shutdown | RpcMethod::ShutdownIfIdle) => {
                let reply = rt.life.reply_pending();
                if call == RpcMethod::Shutdown {
                    rt.life.stop();
                } else if let Err(active_runs) = rt.life.stop_if_idle() {
                    drop(reply);
                    let payload = RpcPayload::NotIdle { active_runs };
                    send_result(&mut framed, req_id, payload).await?;
                    continue;
                }
                // Answered once the servers are gone, so the next daemon finds the memory and
                // the ports free. The limit only matters if this daemon hangs.
                let _ = tokio::time::timeout(SHUTDOWN_WAIT, rt.life.stopped()).await;
                send_result(&mut framed, req_id, RpcPayload::ShuttingDown).await?;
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

/// Read a request, or say why it is refused. The version comes first: another one may have
/// other parameters.
fn parse_request(line: &str) -> Result<RpcRequest, Box<RpcResponse>> {
    #[derive(serde::Deserialize)]
    struct Envelope {
        #[serde(default)]
        id: String,
        version: u32,
        #[serde(default)]
        method: String,
    }
    let refusal = |id: String, code: &str, message: String| {
        let code = code.to_string();
        Box::new(RpcResponse::Error { id, code, message })
    };
    let invalid = |id, e: serde_json::Error| refusal(id, "invalid_request", e.to_string());
    let envelope: Envelope = serde_json::from_str(line).map_err(|e| invalid(String::new(), e))?;
    // Whoever has the wrong version must still be able to stop this daemon.
    let stops = matches!(envelope.method.as_str(), "shutdown" | "shutdown_if_idle");
    if envelope.version != PROTOCOL_VERSION && !stops {
        let message = format!(
            "expected protocol version {PROTOCOL_VERSION}, got {}: the running daemon is of \
             another wisp version; {RESTART_ADVICE}",
            envelope.version
        );
        return Err(refusal(envelope.id, VERSION_MISMATCH, message));
    }
    serde_json::from_str(line).map_err(|e| invalid(envelope.id, e))
}

/// Send what is left of a session: its result, or why it failed.
async fn conclude(
    rt: &DaemonRuntime,
    req_id: &str,
    mut client: Client<'_>,
    done: Result<(), CoreError>,
    admitted: Option<Counted>,
) -> Result<(), CoreError> {
    /// A client that takes longer to read does not count as active any more.
    const READ_TIME: std::time::Duration = std::time::Duration::from_secs(10);
    if let Err(err) = done {
        if is_client_gone(&err) {
            return Err(err);
        }
        let err = explain_missing_model(rt, err).await;
        client.out.push_frame(&RpcResponse::Error {
            id: req_id.to_string(),
            code: err.code().to_string(),
            message: err.to_string(),
        })?;
    }
    if let Ok(sent) = tokio::time::timeout(READ_TIME, client.finish()).await {
        return sent;
    }
    drop(admitted);
    client.finish().await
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

/// Settle the models for a session while its client can leave and learns what it waits for.
async fn settle_for(
    rt: &Arc<DaemonRuntime>,
    client: &mut Client<'_>,
    session_id: &str,
    cwd: &str,
    roles: &BTreeMap<String, String>,
    model_override: &mut Option<String>,
) -> Result<Settled, CoreError> {
    let (events, happened) = mpsc::channel(RPC_EVENT_CAPACITY);
    let notes = Notes {
        session_id: session_id.to_string(),
        events,
    };
    let waiting = Attending {
        until_stop: Some((&rt.life, stopping)),
        ..Attending::default()
    };
    let work = settle(rt, cwd, roles, model_override, true, Some(&notes));
    client
        .attend(happened, waiting, work)
        .await?
        .ok_or_else(|| CoreError::Internal("a session may switch models".to_string()))
}

async fn handle_ask(
    rt: &Arc<DaemonRuntime>,
    mut ask: AskRequest,
    client: &mut Client<'_>,
) -> Result<(), CoreError> {
    let session_id = Uuid::new_v4().to_string();
    let (default_roles, overrides) = (BTreeMap::new(), &mut ask.model_override);
    let settled = settle_for(rt, client, &session_id, &ask.cwd, &default_roles, overrides).await?;
    let title = derive_title(&ask.prompt);
    let _running = rt.runs.start(&session_id, &title);

    let host = probe_host_for_config(&settled.cfg);
    let models = &settled.roles.models;
    if models.is_empty() && ask.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }
    let model_override = ask.model_override.as_deref();
    let profile = compute_adaptive_profile(&host, models, &settled.cfg, model_override);
    let model = ask
        .model_override
        .clone()
        .or_else(|| profile.selected_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

    let full_prompt = compose_prompt(&ask);
    let summary = SessionSummary {
        id: session_id,
        cwd: ask.cwd,
        role: MAIN_ROLE.to_string(),
        model,
        title,
        created_at: unix_epoch_secs(),
    };
    let mut transcript = Transcript::start(rt.store.clone(), summary.clone(), &full_prompt, None);
    let done = answer(
        rt,
        client,
        &mut transcript,
        settled,
        &summary,
        &full_prompt,
        profile,
    );
    let done = done.await;
    if let Err(e) = &done {
        transcript.interrupted(&e.to_string());
        transcript.finish().await;
    }
    done
}

/// The part of [`handle_ask`] that has a transcript.
async fn answer(
    rt: &DaemonRuntime,
    client: &mut Client<'_>,
    transcript: &mut Transcript,
    settled: Settled,
    summary: &SessionSummary,
    full_prompt: &str,
    profile: AdaptiveProfile,
) -> Result<(), CoreError> {
    let Settled {
        cfg,
        lua_worker,
        roles,
    } = settled;
    let session_id = &summary.id;
    begin_session(client, transcript, summary, &profile, &roles.switches)?;

    let (events, happened) = mpsc::channel(RPC_EVENT_CAPACITY);
    let work = async {
        let events = events;
        // Before the permit: a hook that asks a model itself needs one too.
        let built = build_system_prompt(
            &cfg,
            ASK_SYSTEM_PROMPT,
            PrefixTarget {
                kind: "ask",
                cwd: &summary.cwd,
                model: &summary.model,
                ctx: profile.max_num_ctx,
                read_only: false,
            },
            Vec::new(),
            Some(&lua_worker),
        )
        .await;
        let instructions = built.instructions;
        let problem = built.hook_error.map(|text| notice(session_id, text));
        let loaded = (!instructions.sources.is_empty())
            .then(|| instructions_event(session_id, &instructions));
        for event in problem.into_iter().chain(loaded) {
            // Fails only when the client is gone, which ends this too.
            let _ = events.send(Happened::Event(event)).await;
        }

        let _infer_permit = rt.gates.for_main(&cfg).acquire().await;
        // An ask sends its own prompt on main's slot, replacing the session prefix there.
        rt.warm.lost("replaced by an ask");
        let primary_provider = &roles.main_provider;
        {
            let mut active = rt.active_model.lock().await;
            if let Some(prev) = active.as_deref()
                && prev != summary.model
            {
                // Only frees memory early.
                let _ = primary_provider.unload_model(prev).await;
            }
            *active = Some(summary.model.clone());
        }
        let effort = default_effort(None, cfg.roles.main_reasoning_effort, 0);
        let chat_req = ChatRequest {
            model: summary.model.clone(),
            messages: Arc::new(vec![
                ChatMessage::system(built.system),
                ChatMessage::user(cfg.prompt.format_user_prompt(full_prompt)),
            ]),
            num_ctx: profile.max_num_ctx,
            num_thread: crate::routing::main_threads(&cfg, &profile),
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
        let stream = primary_provider.stream_chat(chat_req).await?;
        collect_stream_events(stream, cfg.agent.stop_repeats, |delta| {
            events
                .try_send(Happened::Event(delta.into_event(session_id)))
                .map_err(|e| CoreError::Internal(format!("event stream buffer full: {e}")))
        })
        .await
    };
    let attending = Attending {
        transcript: Some(&mut *transcript),
        approvals: None,
        until_stop: Some((&rt.life, stopped_during_session)),
    };
    let collected = client.attend(happened, attending, work).await?;
    // Others may switch models from here on.
    drop(roles);

    let stopped = match (collected.stuck, collected.cut_off) {
        (true, _) => Some(crate::inference::REPEAT_NOTICE),
        (_, true) => Some(crate::agent::CUT_OFF_NOTICE),
        _ => None,
    };
    if let Some(text) = stopped {
        client.tell(transcript, notice(session_id, text.to_string()))?;
    }
    if let Some(stats) = collected.stats.clone() {
        let session_id = session_id.clone();
        let event = AgentEvent::InferenceCompleted { session_id, stats };
        client.tell(transcript, event)?;
    }
    let payload = RpcPayload::AskDone {
        session_id: session_id.clone(),
        stats: collected.stats,
    };
    let complete = stopped.is_none();
    finish_session(client, transcript, complete, payload).await
}

async fn handle_run(
    rt: &Arc<DaemonRuntime>,
    mut run_req: RunRequest,
    client: &mut Client<'_>,
) -> Result<(), CoreError> {
    let session_id = Uuid::new_v4().to_string();
    let role_overrides = std::mem::take(&mut run_req.roles);
    let overrides = &mut run_req.model_override;
    let cwd = &run_req.cwd;
    let settled = settle_for(rt, client, &session_id, cwd, &role_overrides, overrides);
    let mut settled = settled.await?;
    let title = derive_title(&run_req.prompt);
    let _running = rt.runs.start(&session_id, &title);

    let cfg = &mut settled.cfg;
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
    let models = &settled.roles.models;
    if models.is_empty() && run_req.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }
    let host = probe_host_for_config(cfg);
    let profile = compute_adaptive_profile(&host, models, cfg, run_req.model_override.as_deref());
    let main_model = run_req
        .model_override
        .clone()
        .or_else(|| profile.selected_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

    let prior_chat = match run_req.continue_session.as_deref() {
        Some(id) if !id.trim().is_empty() => rt.store.load_chat(id.trim())?,
        _ => Vec::new(),
    };
    let summary = SessionSummary {
        id: session_id,
        cwd: run_req.cwd.clone(),
        role: MAIN_ROLE.to_string(),
        model: main_model,
        title,
        created_at: unix_epoch_secs(),
    };
    // Every run saves its chat, so any session can be continued with `--continue <id>`.
    let mut chat = prior_chat.clone();
    chat.push(ChatTurn {
        role: "user".to_string(),
        content: run_req.prompt.clone(),
        ..ChatTurn::default()
    });
    let (store, prompt) = (rt.store.clone(), &run_req.prompt);
    let mut transcript = Transcript::start(store, summary.clone(), prompt, Some(chat));
    let start = RunStart {
        harness_cpus: resolve_harness_cpus(&host, &settled.cfg),
        settled,
        summary: &summary,
        profile,
        prior_chat,
        role_overrides,
    };
    let done = work_on(rt, client, &mut transcript, &run_req, start).await;
    if let Err(e) = &done {
        // The client went away (Ctrl-C), the daemon stops, or the run failed.
        transcript.interrupted(&e.to_string());
        transcript.finish().await;
    }
    done
}

/// What [`handle_run`] found out before it had a transcript.
struct RunStart<'a> {
    settled: Settled,
    summary: &'a SessionSummary,
    harness_cpus: Vec<usize>,
    profile: AdaptiveProfile,
    prior_chat: Vec<ChatTurn>,
    role_overrides: BTreeMap<String, String>,
}

/// The part of [`handle_run`] that has a transcript.
async fn work_on(
    rt: &DaemonRuntime,
    client: &mut Client<'_>,
    transcript: &mut Transcript,
    run_req: &RunRequest,
    start: RunStart<'_>,
) -> Result<(), CoreError> {
    let RunStart {
        settled: Settled {
            cfg,
            lua_worker,
            roles,
        },
        summary,
        harness_cpus,
        profile,
        prior_chat,
        role_overrides,
    } = start;
    let session_id = &summary.id;
    begin_session(client, transcript, summary, &profile, &roles.switches)?;
    let assumed = assumed_context_notice(&roles.models, &cfg, &summary.model);
    // The run queues behind a warm-up on main's gate and then reuses what it prefilled.
    let warming = rt.warm.warming_eta().map(|eta| match eta {
        Some(secs) if secs > 0 => format!("finishing warm-up… ~{secs} s"),
        _ => "finishing warm-up…".to_string(),
    });
    for text in take_start_notices()
        .into_iter()
        .chain(assumed)
        .chain(warming)
    {
        client.tell(transcript, notice(session_id, text))?;
    }
    rt.warm.set_target(WarmRequest {
        cwd: run_req.cwd.clone(),
        read_only: run_req.read_only,
        roles: role_overrides,
        start: true,
    });

    let (tx, happened) = mpsc::channel(RPC_EVENT_CAPACITY);
    let primary_provider = Arc::clone(&roles.main_provider);
    // Also with auto-approve: edits inside `.git` are asked about anyway.
    let interactive = run_req.interactive_approval;
    let approvals = PendingApprovals::default();
    let approver = interactive.then(|| {
        SharedApprover(Arc::new(RpcApprover::new(
            session_id.clone(),
            tx.clone(),
            approvals.clone(),
            rt.runs.clone(),
        )))
    });
    let assistant_provider = match cfg.assistant.as_ref() {
        Some(a) if cfg.role_keys.main.as_deref() == Some(a.model_key.as_str()) => {
            Some(Arc::clone(&primary_provider))
        }
        Some(a) => Some(crate::build_provider_for_backend(&a.backend)?),
        None => None,
    };

    let steps = tx.clone();
    let on_step = move |chat: Vec<ChatTurn>| {
        if steps.try_send(Happened::Step(chat)).is_err() {
            tracing::warn!("a step was not saved: too many events at once");
        }
    };
    // A model switch must not wait for a review in the editor either.
    let (runs, waiting) = (rt.runs.clone(), session_id.to_string());
    let on_user_wait: UserWait = Arc::new(move || Box::new(runs.wait_for_approval(&waiting)));
    let work = run_agent_loop(
        AgentLoopContext {
            session_id,
            req: run_req,
            config: &cfg,
            profile: &profile,
            harness_cpus: &harness_cpus,
            main_provider: primary_provider,
            main_model: summary.model.clone(),
            assistant_provider,
            gates: rt.gates.clone(),
            lua_worker: Some(lua_worker),
            child_manager: Some(Arc::clone(&rt.child_manager)),
            prior_chat,
            approver,
            edit_journal: Some(rt.store.edit_journal(session_id)),
            on_step: Some(&on_step),
            on_user_wait: Some(on_user_wait),
        },
        move |ev| {
            tx.try_send(Happened::Event(ev))
                .map_err(|e| CoreError::Internal(format!("event stream buffer full: {e}")))
        },
    );
    let attending = Attending {
        transcript: Some(&mut *transcript),
        approvals: interactive.then_some(&approvals),
        until_stop: Some((&rt.life, stopped_during_session)),
    };
    let ended = client.attend(happened, attending, work).await;
    end_run_leases(rt, session_id, ended.is_err()).await;
    let run_res = ended?;
    if let Some(key) = run_res.main_prefix {
        let stats = run_res.final_stats.as_ref();
        let cached = stats.map_or(0, |s| {
            s.total_prompt_tokens().saturating_add(s.decode_tokens)
        });
        let prefill = stats.map(|s| (s.prompt_tokens, s.prefill_tok_per_sec()));
        rt.warm.turn_done(key, cached, prefill);
    }
    // Others may switch models from here on.
    drop(roles);
    transcript.save_chat(run_res.chat);

    let payload = RpcPayload::RunDone {
        session_id: session_id.clone(),
        steps: run_res.steps,
        complete: run_res.complete,
        stats: run_res.final_stats,
    };
    finish_session(client, transcript, run_res.complete, payload).await
}

fn notice(session_id: &str, text: String) -> AgentEvent {
    AgentEvent::Notice {
        session_id: session_id.to_string(),
        text,
    }
}

/// Announce a session and the models that were switched for it.
fn begin_session(
    client: &mut Client<'_>,
    transcript: &mut Transcript,
    summary: &SessionSummary,
    profile: &AdaptiveProfile,
    switches: &[RoleSwitch],
) -> Result<(), CoreError> {
    let started = AgentEvent::SessionStarted {
        session_id: summary.id.clone(),
        role: summary.role.clone(),
        model: summary.model.clone(),
        cwd: summary.cwd.clone(),
    };
    let computed = AgentEvent::ProfileComputed {
        session_id: summary.id.clone(),
        profile: profile.clone(),
    };
    let switched = switches.iter().map(|s| AgentEvent::ModelSwitched {
        session_id: summary.id.clone(),
        role: s.role.clone(),
        from: s.from.clone(),
        to: s.to.clone(),
    });
    for event in [started, computed].into_iter().chain(switched) {
        client.tell(transcript, event)?;
    }
    Ok(())
}

/// Free any child server this run still holds a lease on: a run that failed or was interrupted
/// mid-turn never reached its normal release, and a leased child is exempt from reaping.
async fn end_run_leases(rt: &DaemonRuntime, session_id: &str, failed: bool) {
    for (child, model, reason) in rt.child_manager.end_session(session_id, failed).await {
        tracing::info!(%child, %model, %reason, "released child server at end of run");
    }
}

/// Finish the transcript, then queue the end of the session for the client.
async fn finish_session(
    client: &mut Client<'_>,
    transcript: &mut Transcript,
    complete: bool,
    payload: RpcPayload,
) -> Result<(), CoreError> {
    let session_id = transcript.session_id().to_string();
    let finished = AgentEvent::SessionFinished {
        session_id: session_id.clone(),
        complete,
    };
    transcript.record(&finished);
    transcript.finish().await;
    if let Some(text) = transcript.try_problem() {
        client.out.push_event(notice(&session_id, text))?;
    }
    client.out.push_event(finished)?;
    client.out.push_result(payload)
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
pub(super) struct RoleSetup {
    /// Held for the whole run, so no other client swaps a server out from under it.
    _swap: tokio::sync::OwnedRwLockReadGuard<()>,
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
async fn setup_roles(
    rt: &DaemonRuntime,
    cfg: &mut WispConfig,
    epoch: u64,
    roles: &BTreeMap<String, String>,
    model_override: &mut Option<String>,
    may_switch: bool,
    notes: Option<&Notes>,
) -> Result<Roles, CoreError> {
    let want = wanted_role_models(cfg, roles, model_override)?;
    let models = rt.ensure_role_models(cfg, epoch, &want, may_switch, notes);
    let (swap, switches) = match models.await? {
        Models::Ready(swap, switches) => (swap, switches),
        Models::Outdated => return Ok(Roles::Outdated),
        Models::NeedsSwitch => return Ok(Roles::NeedsSwitch),
    };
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
    Ok(Roles::Ready(RoleSetup {
        _swap: swap,
        switches,
        main_provider,
        models,
    }))
}

/// Outcome of [`setup_roles`], as in [`Models`].
enum Roles {
    Ready(RoleSetup),
    Outdated,
    NeedsSwitch,
}

/// The settings and models of a request.
pub(super) struct Settled {
    pub(super) cfg: WispConfig,
    pub(super) lua_worker: Arc<LuaWorker>,
    pub(super) roles: RoleSetup,
}

/// Get the settings for a request in `cwd` and load the models it needs, starting over when the
/// settings change while it waits for them. `None` when it needs a switch it must not make.
pub(super) async fn settle(
    rt: &Arc<DaemonRuntime>,
    cwd: &str,
    roles: &BTreeMap<String, String>,
    model_override: &mut Option<String>,
    may_switch: bool,
    notes: Option<&Notes>,
) -> Result<Option<Settled>, CoreError> {
    let asked = model_override.clone();
    loop {
        let Snapshot {
            mut cfg,
            epoch,
            lua_worker,
        } = rt.config_for(Path::new(cwd), notes).await?;
        model_override.clone_from(&asked);
        let setup = setup_roles(
            rt,
            &mut cfg,
            epoch,
            roles,
            model_override,
            may_switch,
            notes,
        );
        match setup.await? {
            Roles::Ready(roles) => {
                return Ok(Some(Settled {
                    cfg,
                    lua_worker,
                    roles,
                }));
            }
            Roles::Outdated => {}
            Roles::NeedsSwitch => return Ok(None),
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_version_is_told_first_and_may_still_stop_the_daemon() -> Result<(), String> {
        let refusal = |line: &str| match parse_request(line) {
            Err(refused) => match *refused {
                RpcResponse::Error { id, code, message } => Ok((id, code, message)),
                other => Err(format!("{line}: {other:?}")),
            },
            Ok(req) => Err(format!("{line}: {req:?}")),
        };
        // Its parameters mean nothing to this daemon.
        let (id, code, message) =
            refusal(r#"{"id":"a","version":99,"method":"run","params":{"new":1}}"#)?;
        assert_eq!((id.as_str(), code.as_str()), ("a", VERSION_MISMATCH));
        assert!(message.contains("wisp daemon stop"), "{message}");
        for version in [1, PROTOCOL_VERSION, 99] {
            let stop = format!(r#"{{"id":"b","version":{version},"method":"shutdown"}}"#);
            let req = parse_request(&stop).map_err(|e| format!("{version}: {e:?}"))?;
            assert_eq!(req.call, RpcMethod::Shutdown);
        }
        let (id, code, _) = refusal(&format!(
            r#"{{"id":"c","version":{PROTOCOL_VERSION},"method":"run","params":{{"new":1}}}}"#
        ))?;
        assert_eq!((id.as_str(), code.as_str()), ("c", "invalid_request"));
        Ok(())
    }
}
