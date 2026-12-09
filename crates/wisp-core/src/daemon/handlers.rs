//! Daemon RPC dispatch and streaming `ask` / `run` session handlers.

use std::path::Path;
use std::sync::Arc;

use futures_util::StreamExt;
use tokio::net::UnixStream;
use tokio_util::codec::{Framed, LinesCodec};
use uuid::Uuid;
use wisp_proto::{
    AgentEvent, AskRequest, MAX_RPC_LINE_BYTES, PROTOCOL_VERSION, RpcMethod, RpcPayload,
    RpcRequest, RpcResponse, RunRequest, SessionSummary,
};

use super::ipc::{send_error, send_event, send_frame};
use super::runtime::DaemonRuntime;
use crate::agent::{AgentLoopContext, run_agent_loop};
use crate::context::prefix::DEFAULT_AGENT_SYSTEM_PROMPT;
use crate::error::CoreError;
use crate::inference::sampling::sampling_for_effort;
use crate::inference::{ChatMessage, ChatRequest, CollectedDelta, collect_stream_events};
use crate::routing::{MAIN_ROLE, default_effort};
use crate::store::unix_epoch_secs;
use crate::sysprobe::{compute_adaptive_profile, probe_host_for_config, resolve_harness_cpus};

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
                    Err(err) => send_error(&mut framed, &req_id, &err).await?,
                }
            }
            RpcMethod::Ask(ask_req) => {
                if let Err(err) = handle_ask(&rt, &req_id, ask_req, &mut framed).await {
                    send_error(&mut framed, &req_id, &err).await?;
                }
            }
            RpcMethod::Run(run_req) => {
                if let Err(err) = handle_run(&rt, &req_id, run_req, &mut framed).await {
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
                let _ = rt
                    .child_manager
                    .release_child(child_id.as_deref(), "user_released")
                    .await;
                let remaining = rt.child_manager.list_children().await;
                send_result(&mut framed, req_id, RpcPayload::Children(remaining)).await?;
            }
            RpcMethod::Shutdown => {
                send_result(&mut framed, req_id, RpcPayload::ShuttingDown).await?;
                rt.shutdown_signal.notify_one();
                break;
            }
        }
    }

    Ok(())
}

async fn send_result(
    framed: &mut Framed<UnixStream, LinesCodec>,
    id: String,
    payload: RpcPayload,
) -> Result<(), CoreError> {
    send_frame(framed, &RpcResponse::Result { id, payload }).await
}

async fn handle_ask(
    rt: &Arc<DaemonRuntime>,
    req_id: &str,
    mut ask: AskRequest,
    framed: &mut Framed<UnixStream, LinesCodec>,
) -> Result<(), CoreError> {
    let _infer_permit = rt
        .gates
        .main
        .acquire()
        .await
        .map_err(|_| CoreError::Internal("inference semaphore closed".to_string()))?;

    let cfg = rt.config.read().await.clone();
    if let Some(raw) = ask.model_override.take() {
        ask.model_override = cfg.resolve_model_arg(&raw)?;
    }
    let host = probe_host_for_config(&cfg);
    let models = rt.discover_models_cached(false).await?;
    if models.is_empty() && ask.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }

    let profile = compute_adaptive_profile(&host, &models, &cfg, ask.model_override.as_deref());
    let model = ask
        .model_override
        .clone()
        .or_else(|| profile.selected_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

    let primary_provider = rt.primary_provider().await;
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

    let effort = default_effort(None, None, 0);

    let sys_prompt = cfg.prompt.system.clone().unwrap_or_else(|| {
        "You are wisp, a concise, accurate coding assistant. Answer directly without fluff."
            .to_string()
    });
    let formatted_user = cfg.prompt.format_user_prompt(&full_prompt);
    let chat_req = ChatRequest {
        model,
        messages: Arc::from([
            ChatMessage::system(sys_prompt),
            ChatMessage::user(formatted_user),
        ]),
        num_ctx: profile.max_num_ctx,
        num_thread: profile.inference_threads,
        keep_alive: None,
        id_slot: Some(cfg.models.primary_slot),
        cache_prompt: true,
        reasoning_effort: Some(effort),
        preserve_thinking: false,
        sampling: sampling_for_effort(effort, None, &cfg.sampling),
        tools: Arc::new(Vec::new()),
        tools_raw_json: None,
        tool_choice: None,
        response_format: None,
        grammar: None,
        stop: cfg.prompt.stop.clone(),
        chat_template_kwargs: cfg.prompt.chat_template_kwargs.clone(),
    };

    let rx = primary_provider.stream_chat(chat_req).await?;
    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel::<AgentEvent>(64);
    let sid = session_id.clone();
    let collect_fut = collect_stream_events(rx, move |delta| {
        let ev = match delta {
            CollectedDelta::Reasoning(r) => AgentEvent::ReasoningDelta {
                session_id: sid.clone(),
                text: r,
            },
            CollectedDelta::Token(t) => AgentEvent::TokenDelta {
                session_id: sid.clone(),
                text: t,
            },
        };
        let _ = ev_tx.try_send(ev);
        Ok(())
    });

    let collected = stream_rpc_events(collect_fut, ev_rx, framed, req_id).await?;

    if !collected.text.is_empty() {
        log_events.push(AgentEvent::TokenDelta {
            session_id: session_id.clone(),
            text: collected.text,
        });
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
    let mut cfg = rt.config.read().await.clone();
    let host = probe_host_for_config(&cfg);
    let harness_cpus = resolve_harness_cpus(&host, &cfg);
    let lua_worker = rt
        .resolve_lua_worker_for_cwd(Path::new(&run_req.cwd), &mut cfg, &harness_cpus)
        .await?;
    if let Some(raw) = run_req.model_override.take() {
        run_req.model_override = cfg.resolve_model_arg(&raw)?;
    }

    let models = rt.discover_models_cached(false).await?;
    if models.is_empty() && run_req.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }

    let profile = compute_adaptive_profile(&host, &models, &cfg, run_req.model_override.as_deref());
    let main_model = run_req
        .model_override
        .clone()
        .or_else(|| profile.selected_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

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

    let (tx, rx) = tokio::sync::mpsc::channel::<AgentEvent>(64);
    let primary_provider = rt.primary_provider().await;
    let advisor_provider = match cfg.advisor.as_ref() {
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
            advisor_provider,
            gates: rt.gates.clone(),
            lua_worker: Some(lua_worker),
            child_manager: Some(Arc::clone(&rt.child_manager)),
        },
        move |ev| {
            tx.try_send(ev)
                .map_err(|e| CoreError::Internal(format!("event stream buffer full: {e}")))
        },
    );

    let run_res = stream_rpc_events(run_future, rx, framed, req_id).await?;
    log_events.extend(run_res.log_events);

    finish_rpc_session(
        rt,
        framed,
        req_id,
        &session_id,
        log_events,
        RpcPayload::RunDone {
            session_id: session_id.clone(),
            steps: run_res.steps,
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
    let _ = DEFAULT_AGENT_SYSTEM_PROMPT;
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

async fn stream_rpc_events<Fut, T>(
    fut: Fut,
    mut rx: tokio::sync::mpsc::Receiver<AgentEvent>,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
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
                    Some(ev) => send_event(framed, req_id, &ev).await?,
                    None => rx_open = false,
                }
            }
            res = &mut fut => {
                while let Ok(ev) = rx.try_recv() {
                    send_event(framed, req_id, &ev).await?;
                }
                return res;
            }
        }
    }
}

async fn finish_rpc_session(
    rt: &DaemonRuntime,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    session_id: &str,
    mut log_events: Vec<AgentEvent>,
    payload: RpcPayload,
) -> Result<(), CoreError> {
    let ev_done = AgentEvent::SessionFinished {
        session_id: session_id.to_string(),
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
            stream_rpc_events(fut, rx, &mut framed, "r"),
        )
        .await??;
        assert_eq!(out, 7);
        Ok(())
    }
}
