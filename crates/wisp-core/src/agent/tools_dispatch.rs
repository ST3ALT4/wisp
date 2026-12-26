//! Tool call execution loop, `OnToolCall` / `OnEdit` Lua hooks, and post-edit verification.

use std::sync::Arc;

use serde_json::Value;
use tokio::sync::Mutex;
use wisp_ide::DynIdeBridge;
use wisp_lua::runtime::LuaWorker;
use wisp_lua::{HookEvent, LuaRuntimeError};
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, InferenceStats, MessageOrigin, WorksAs,
};

use super::assistant::{
    ASK_ASSISTANT_TOOL, AdviceTrigger, Assistant, AssistantOutcome, AssistantTask, DELEGATE_TOOL,
};
use super::repeat_calls::RepeatedCalls;
use super::setup::PreparedSession;
use super::step::{is_main, reclaim_history, render_text_result};
use super::verify::{
    SdkDrain, VerifyContext, apply_tool_call_hook, call_hook_draining, verify_after_edits,
};
use crate::child_manager::{
    ASSISTANT_CHILD_ID, ChildAcquireRequest, ChildFinishOutcome, ChildLifecycleManager,
};
use crate::config::WispConfig;
use crate::context::budget::{DEFAULT_HEAD_LINES, DEFAULT_TAIL_LINES, truncate_tool_output};
use crate::context::digest::UNCHANGED_DIAGNOSTICS;
use crate::context::prefix::PrefixManager;
use crate::error::CoreError;
use crate::inference::llamacpp::take_start_notices;
use crate::inference::{ChatMessage, ToolCall, collect_stream_events};
use crate::lua_bridge::drain_sdk_events;
use crate::routing::REPAIRS_BEFORE_ESCALATION;

pub(super) struct ToolDispatchInput<'a> {
    pub(super) session_id: &'a str,
    pub(super) cwd: &'a str,
    pub(super) config: &'a WispConfig,
    pub(super) profile: &'a AdaptiveProfile,
    pub(super) harness_cpus: &'a [usize],
    pub(super) ide: &'a Arc<Mutex<Option<DynIdeBridge>>>,
    pub(super) lua_worker: Option<&'a Arc<LuaWorker>>,
    pub(super) role: &'a str,
    pub(super) tool_calls: &'a [ToolCall],
    pub(super) child_mgr: &'a ChildLifecycleManager,
    /// Text mode: wrap all results in this template and send them as one user message.
    pub(super) text_results: Option<&'a str>,
}

pub(super) async fn dispatch_tool_calls<F>(
    input: ToolDispatchInput<'_>,
    sess: &mut PreparedSession,
    repair_attempt: &mut u32,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let mut edited_files = Vec::new();
    let mut last_failure: Option<String> = None;
    let (mut consult_override, mut consult_question) = (None, None);
    let mut text_batch: Vec<String> = Vec::new();
    for tc in input.tool_calls {
        let mut active_call = tc.clone();
        let ev_tc = AgentEvent::ToolCallObserved {
            session_id: input.session_id.to_string(),
            call_id: active_call.id.clone(),
            name: active_call.name.clone(),
            arguments_json: active_call.arguments.clone(),
        };
        emit(ev_tc.clone())?;
        sess.log_events.push(ev_tc);

        let denied_reason = if let Some(worker) = input.lua_worker
            && worker.has_hook(HookEvent::OnToolCall)
        {
            apply_tool_call_hook(
                worker,
                &mut active_call,
                sess.sdk_bridge.as_ref(),
                &mut SdkDrain {
                    session_id: input.session_id,
                    rx: &mut sess.sdk_rx,
                    emit,
                    log_events: &mut sess.log_events,
                },
            )
            .await
        } else {
            None
        };

        let edits_before = edited_files.len();
        let (mut output_text, truncated, summary) = if let Some(reason) = denied_reason {
            let msg = format!("tool_denied: {reason}");
            (msg.clone(), false, msg)
        } else if matches!(
            active_call.name.as_str(),
            ASK_ASSISTANT_TOOL | DELEGATE_TOOL
        ) && sess.assistant.is_some()
        {
            let args: Value = serde_json::from_str(&active_call.arguments).unwrap_or_default();
            let text_arg = |key: &str| {
                args.get(key)
                    .and_then(Value::as_str)
                    .map_or_else(|| active_call.arguments.clone(), str::to_string)
            };
            let files: Vec<String> = args
                .get("files")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let (text, delegate) = if active_call.name == DELEGATE_TOOL {
                (text_arg("task"), true)
            } else {
                (text_arg("question"), false)
            };
            let task = if delegate {
                AssistantTask::Delegate {
                    task: &text,
                    files: &files,
                }
            } else {
                AssistantTask::Advise {
                    question: &text,
                    trigger: AdviceTrigger::Ask,
                }
            };
            let out = run_assistant(&input, task, sess, emit).await?;
            for f in out.edited_files {
                if !edited_files.contains(&f) {
                    edited_files.push(f);
                }
            }
            let summary = match (out.ran, task.works_as()) {
                (false, _) => "assistant skipped",
                (true, WorksAs::Thinker) => "assistant answered",
                (true, WorksAs::Worker) => "worker finished",
            };
            (out.text, false, summary.to_string())
        } else if sess.lua_tool_names.contains(&active_call.name)
            && let Some(worker) = input.lua_worker
        {
            let events_before = sess.log_events.len();
            let result = match lua_tool_arguments(&active_call.arguments) {
                Ok(args) => {
                    let tool_fut = worker.call_tool(
                        &active_call.name,
                        args,
                        serde_json::json!({ "cwd": input.cwd }),
                        sess.sdk_bridge.as_ref(),
                    );
                    drain_sdk_events(tool_fut, &mut sess.sdk_rx, emit, &mut sess.log_events).await
                }
                Err(e) => Err(e),
            };
            // Edits the tool made through `wisp.tool` count like the model's own, also when the
            // tool failed afterwards.
            let edits = applied_edits(sess.log_events.get(events_before..).unwrap_or_default());
            for (file, hunks) in edits {
                edited_files.push(file.clone());
                run_edit_hook(&input, &file, hunks, sess, emit).await;
            }
            match result {
                Ok(res) => {
                    let out = res
                        .get("output")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                        .unwrap_or_else(|| res.to_string());
                    // Same head+tail bound as built-in tools, so a chatty Lua tool can't
                    // flood the context window.
                    let (out, truncated) = truncate_tool_output(
                        &out,
                        DEFAULT_HEAD_LINES,
                        DEFAULT_TAIL_LINES,
                        sess.budgeter.tool_output_cap(),
                    );
                    (out, truncated, format!("lua tool {} ok", active_call.name))
                }
                Err(err) => (
                    format!("tool_error: {err}"),
                    false,
                    format!("lua tool {} failed: {err}", active_call.name),
                ),
            }
        } else {
            let outcome = {
                let mut ide_guard = input.ide.lock().await;
                sess.executor
                    .execute(&active_call, ide_guard.as_deref_mut())
                    .await
            };
            if let Some((file, hunks, applied)) = outcome.edit_info {
                if applied {
                    edited_files.push(file.clone());
                }
                let ev_edit = AgentEvent::EditProposed {
                    session_id: input.session_id.to_string(),
                    file: file.clone(),
                    hunks,
                    applied,
                    summary: outcome.summary.clone(),
                };
                emit(ev_edit.clone())?;
                sess.log_events.push(ev_edit);

                if applied {
                    run_edit_hook(&input, &file, hunks, sess, emit).await;
                }
            }
            (outcome.output, outcome.truncated, outcome.summary)
        };

        let ev_res = AgentEvent::ToolResult {
            session_id: input.session_id.to_string(),
            call_id: active_call.id.clone(),
            name: active_call.name.clone(),
            truncated,
            summary,
        };
        emit(ev_res.clone())?;
        sess.log_events.push(ev_res);

        if edited_files.len() > edits_before {
            sess.repeated.edited();
        } else {
            let (name, args) = (&active_call.name, &active_call.arguments);
            sess.repeated.note(name, args, &mut output_text);
        }

        match input.text_results {
            Some(template) => text_batch.push(render_text_result(
                template,
                &active_call.name,
                &output_text,
            )),
            None => {
                PrefixManager::push_tool_result(
                    &mut sess.messages,
                    active_call.id,
                    output_text,
                    None,
                );
            }
        }
    }
    if !text_batch.is_empty() {
        // One user message for the whole turn keeps strict user/assistant alternation.
        sess.messages
            .push(ChatMessage::user(text_batch.join("\n")).with_origin(MessageOrigin::ToolResults));
    }

    // Verify once per turn, after every call has run, and report on the newest tool result.
    if !edited_files.is_empty() && input.config.verify.auto_verify {
        let verify_out = verify_after_edits(
            VerifyContext {
                cwd: input.cwd,
                config: input.config,
                profile: input.profile,
                harness_cpus: input.harness_cpus,
                nice_level: sess.nice_level,
                edited_files: &edited_files,
                prior_fail_streak: sess.verify_fail_streak,
                ide: input.ide,
                lua_worker: input.lua_worker,
                sdk: sess.sdk_bridge.as_ref(),
                max_output_bytes: sess.budgeter.tool_output_cap(),
            },
            &mut SdkDrain {
                session_id: input.session_id,
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await;
        sess.has_lsp_diagnostics = verify_out.has_lsp_diagnostics;
        consult_override = verify_out.consult;
        consult_question = verify_out.consult_question;
        if verify_out.failed {
            *repair_attempt += 1;
            if is_main(input.role) {
                sess.verify_fail_streak += 1;
            }
            last_failure = verify_out
                .suffix
                .as_ref()
                .and_then(|sfx| sfx.diagnostics.clone());
        } else {
            // A clean verify ends the repair cycle, so effort escalation stops too.
            *repair_attempt = 0;
            sess.verify_fail_streak = 0;
        }
        match verify_out.suffix {
            Some(mut sfx) => {
                // History is append-only (KV cache), so earlier blocks stay; don't add a
                // second copy of the same diagnostics, just say nothing changed.
                if sfx.diagnostics.is_some() && sfx.diagnostics == sess.last_diagnostics {
                    sfx.diagnostics = Some(UNCHANGED_DIAGNOSTICS.to_string());
                } else {
                    sess.last_diagnostics.clone_from(&sfx.diagnostics);
                }
                PrefixManager::append_suffix_to_last(&mut sess.messages, &sfx);
            }
            None => sess.last_diagnostics = None,
        }
    }

    // Built-in rule: consult after repeated failures. Lua `on_verify_fail` may force or skip it.
    let wants_consult = consult_override.unwrap_or_else(|| {
        sess.verify_fail_streak >= REPAIRS_BEFORE_ESCALATION
            && sess
                .assistant
                .as_ref()
                .is_some_and(Assistant::consults_on_stuck)
    });
    if wants_consult && sess.assistant.as_ref().is_some_and(Assistant::can_advise) {
        sess.verify_fail_streak = 0;
        let question = consult_question.unwrap_or_else(|| match last_failure {
            Some(diag) => format!("My edits keep failing verification. Latest failure:\n{diag}"),
            None => "My edits keep failing verification. What am I missing?".to_string(),
        });
        let task = AssistantTask::Advise {
            question: &question,
            trigger: AdviceTrigger::Stuck,
        };
        let out = run_assistant(&input, task, sess, emit).await?;
        if out.ran {
            sess.messages.push(
                ChatMessage::user(format!("[assistant] {}", out.text))
                    .with_origin(MessageOrigin::Note),
            );
        }
    }
    Ok(())
}

/// Arguments for a Lua tool. A model may leave them out, but text that is not JSON must not turn
/// into a call without arguments.
fn lua_tool_arguments(raw: &str) -> Result<Value, CoreError> {
    if raw.trim().is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    serde_json::from_str(raw).map_err(|e| {
        LuaRuntimeError::Runtime(format!("the arguments are not valid JSON: {e}")).into()
    })
}

/// Files and hunk counts of the applied edits among `events`.
fn applied_edits(events: &[AgentEvent]) -> Vec<(String, usize)> {
    events
        .iter()
        .filter_map(|ev| match ev {
            AgentEvent::EditProposed {
                file,
                hunks,
                applied: true,
                ..
            } => Some((file.clone(), *hunks)),
            _ => None,
        })
        .collect()
}

/// Tell Lua's `on_edit` about an applied edit. A failing hook does not stop the run; the user is
/// told about it.
async fn run_edit_hook<F>(
    input: &ToolDispatchInput<'_>,
    file: &str,
    hunks: usize,
    sess: &mut PreparedSession,
    emit: &mut F,
) where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    if let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnEdit)
        && let Err(e) = call_hook_draining(
            worker,
            HookEvent::OnEdit,
            serde_json::json!({ "file": file, "hunks": hunks }),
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
        tracing::warn!("on_edit hook failed: {e}");
    }
}

/// Start the assistant's own server for this call when `after` asks for on-demand loading.
/// Returns the lifeline to apply afterwards (`None` = it stays loaded as usual).
async fn lease_assistant_server<F>(
    input: &ToolDispatchInput<'_>,
    assistant: &mut Assistant,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<Option<ChildLifelinePolicy>, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let Some((policy, backend)) = assistant.on_demand() else {
        return Ok(None);
    };
    let model = assistant.model().to_string();
    let acq = input
        .child_mgr
        .acquire_child(ChildAcquireRequest {
            owner: input.session_id,
            child_id: ASSISTANT_CHILD_ID,
            role: "assistant",
            model: &model,
            slot_id: 0,
            lifeline: policy,
            config: input.config,
            backend: Some(backend),
            provider: assistant.provider(),
        })
        .await?;
    assistant.set_provider(acq.provider);
    if acq.newly_spawned {
        let ev = AgentEvent::ChildSpawned {
            session_id: input.session_id.to_string(),
            child_id: acq.child_id,
            role: acq.role,
            model: acq.model,
            managed_pid: acq.managed_pid,
        };
        emit(ev.clone())?;
        sess.log_events.push(ev);
    }
    for text in take_start_notices() {
        let ev = AgentEvent::Notice {
            session_id: input.session_id.to_string(),
            text,
        };
        emit(ev.clone())?;
        sess.log_events.push(ev);
    }
    Ok(Some(policy))
}

/// Apply `after` once the call is done (unload, keep warm, or keep).
async fn release_assistant_server<F>(
    input: &ToolDispatchInput<'_>,
    policy: ChildLifelinePolicy,
    failed: bool,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let ev = match input
        .child_mgr
        .finish_child_as(Some(input.session_id), ASSISTANT_CHILD_ID, policy, failed)
        .await
    {
        Some(ChildFinishOutcome::Waiting { model, lifeline }) => AgentEvent::ChildWaiting {
            session_id: input.session_id.to_string(),
            child_id: ASSISTANT_CHILD_ID.to_string(),
            model,
            lifeline,
        },
        Some(ChildFinishOutcome::Released { model, reason }) => AgentEvent::ChildReleased {
            session_id: input.session_id.to_string(),
            child_id: ASSISTANT_CHILD_ID.to_string(),
            model,
            reason,
        },
        Some(ChildFinishOutcome::StillInUse) | None => return Ok(()),
    };
    emit(ev.clone())?;
    sess.log_events.push(ev);
    Ok(())
}

/// An assistant that cannot start or answer must not end main's run: tell the user, and tell
/// main to carry on without it.
fn assistant_failed<F>(
    input: &ToolDispatchInput<'_>,
    err: &CoreError,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<String, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let ev = AgentEvent::Notice {
        session_id: input.session_id.to_string(),
        text: format!("assistant failed: {err}"),
    };
    emit(ev.clone())?;
    sess.log_events.push(ev);
    Ok(format!(
        "the assistant is unavailable ({err}); continue on your own."
    ))
}

/// Run one assistant task (advice from a thinker, or a delegated task for a worker): check the
/// task fits `works_as` and the call budget, lease the assistant's server, run the task, apply
/// `after`, let `on_assistant` rewrite advice, and emit `AssistantStarted` / `AssistantDone`.
async fn run_assistant<F>(
    input: &ToolDispatchInput<'_>,
    task: AssistantTask<'_>,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<AssistantOutcome, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let Some(mut assistant) = sess.assistant.take() else {
        return Ok(AssistantOutcome::skipped(
            "no assistant configured".to_string(),
        ));
    };
    let works_as = task.works_as();
    let skip = if assistant.works_as() == works_as {
        assistant.take_call().err()
    } else {
        let tool = match assistant.works_as() {
            WorksAs::Thinker => ASK_ASSISTANT_TOOL,
            WorksAs::Worker => DELEGATE_TOOL,
        };
        Some(format!(
            "the assistant works as a {}; use `{tool}` instead.",
            assistant.works_as()
        ))
    };
    if let Some(msg) = skip {
        sess.assistant = Some(assistant);
        return Ok(AssistantOutcome::skipped(msg));
    }

    let model = assistant.model().to_string();
    let trigger = task.trigger();
    emit(AgentEvent::AssistantStarted {
        session_id: input.session_id.to_string(),
        works_as,
        trigger: trigger.to_string(),
        model: model.clone(),
    })?;

    let lease = match lease_assistant_server(input, &mut assistant, sess, emit).await {
        Ok(lease) => lease,
        Err(e) => {
            sess.assistant = Some(assistant);
            let text = assistant_failed(input, &e, sess, emit)?;
            return Ok(AssistantOutcome::skipped(text));
        }
    };
    let mut edited_files = Vec::new();
    let result = match task {
        AssistantTask::Advise { question, .. } => assistant.advise(question, &sess.messages).await,
        AssistantTask::Delegate { task, files } => {
            run_worker_turns(
                input,
                &assistant,
                task,
                files,
                &mut edited_files,
                sess,
                emit,
            )
            .await
        }
    };
    let failed = result.is_err() && !assistant.keep_on_error();
    sess.assistant = Some(assistant);
    if let Some(policy) = lease {
        release_assistant_server(input, policy, failed, sess, emit).await?;
    }
    // What a worker edited before it failed still counts: main has to verify it.
    let (text, stats, ran) = match result {
        Ok((text, stats)) => (text, stats, true),
        Err(e) => (assistant_failed(input, &e, sess, emit)?, None, false),
    };
    let mut outcome = AssistantOutcome {
        text,
        edited_files,
        stats,
        ran,
    };

    if outcome.ran
        && let AssistantTask::Advise { question, .. } = task
        && let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnAssistant)
        && let Ok(Some(patch)) = call_hook_draining(
            worker,
            HookEvent::OnAssistant,
            serde_json::json!({
                "works_as": works_as.as_str(),
                "trigger": trigger,
                "model": model,
                "question": question,
                "advice": outcome.text,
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
        && let Some(replaced) = patch.get("advice").and_then(Value::as_str)
    {
        outcome.text = replaced.to_string();
    }

    let ev = AgentEvent::AssistantDone {
        session_id: input.session_id.to_string(),
        works_as,
        trigger: trigger.to_string(),
        model,
        question: task.text().to_string(),
        answer: outcome.text.clone(),
        stats: outcome.stats.clone(),
    };
    emit(ev.clone())?;
    sess.log_events.push(ev);
    Ok(outcome)
}

/// The worker's own tool loop. Its tool calls and edits show up as normal events (and go
/// through the same approvals); its text is not streamed as main's answer.
async fn run_worker_turns<F>(
    input: &ToolDispatchInput<'_>,
    worker: &Assistant,
    task: &str,
    files: &[String],
    edited_files: &mut Vec<String>,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<(String, Option<InferenceStats>), CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let tools: Arc<Vec<Value>> = Arc::new(
        sess.prefix
            .tools()
            .iter()
            .filter(|t| {
                !matches!(
                    t["function"]["name"].as_str(),
                    Some(ASK_ASSISTANT_TOOL | DELEGATE_TOOL)
                )
            })
            // Lua tools run in main's hook context; the worker sticks to the built-in ones.
            .filter(|t| {
                t["function"]["name"]
                    .as_str()
                    .is_none_or(|n| !sess.lua_tool_names.contains(n))
            })
            .cloned()
            .collect(),
    );
    let mut brief = task.trim().to_string();
    if !files.is_empty() {
        brief.push_str("\n\nFiles: ");
        brief.push_str(&files.join(", "));
    }
    let mut messages = vec![
        ChatMessage::system(worker.worker_system_prompt(sess.prefix.system_prompt())),
        ChatMessage::user(brief),
    ];
    let mut stats = None;
    let mut final_text = None;
    let gate = worker.gate();
    let mut repeated = RepeatedCalls::new(input.config.agent.stop_repeats);

    let max_steps = worker.max_steps().or(sess.max_steps).unwrap_or(u32::MAX);
    for _ in 0..max_steps {
        // Lend the history to the request instead of copying it every step.
        let history = Arc::new(std::mem::take(&mut messages));
        let req = worker.worker_request(
            Arc::clone(&history),
            Arc::clone(&tools),
            sess.budgeter.max_num_ctx(),
        );
        let permit = Assistant::acquire(gate.as_ref()).await;
        let streamed = match worker.provider().stream_chat(req).await {
            Ok(rx) => {
                let stop_repeats = input.config.agent.stop_repeats;
                collect_stream_events(rx, stop_repeats, |_| Ok::<(), CoreError>(())).await
            }
            Err(e) => Err(e.into()),
        };
        drop(permit);
        messages = reclaim_history(history);
        let collected = streamed?;
        stats = collected.stats.clone().or(stats);

        if collected.tool_calls.is_empty() {
            final_text = Some(collected.answer());
            break;
        }
        PrefixManager::push_assistant_turn(
            &mut messages,
            collected.text,
            None,
            collected.tool_calls.clone(),
        );
        for call in &collected.tool_calls {
            let ev = AgentEvent::ToolCallObserved {
                session_id: input.session_id.to_string(),
                call_id: call.id.clone(),
                name: call.name.clone(),
                arguments_json: call.arguments.clone(),
            };
            emit(ev.clone())?;
            sess.log_events.push(ev);

            // The worker is held to the same Lua policy as main: `on_tool_call` may deny or
            // rewrite the call, and `on_edit` sees every applied edit.
            let mut call = call.clone();
            let denied = if let Some(worker) = input.lua_worker
                && worker.has_hook(HookEvent::OnToolCall)
            {
                apply_tool_call_hook(
                    worker,
                    &mut call,
                    sess.sdk_bridge.as_ref(),
                    &mut SdkDrain {
                        session_id: input.session_id,
                        rx: &mut sess.sdk_rx,
                        emit,
                        log_events: &mut sess.log_events,
                    },
                )
                .await
            } else {
                None
            };
            let mut outcome = if let Some(reason) = denied {
                let msg = format!("tool_denied: {reason}");
                crate::tools::ToolExecutionOutcome {
                    output: msg.clone(),
                    truncated: false,
                    summary: msg,
                    edit_info: None,
                }
            } else {
                let mut ide_guard = input.ide.lock().await;
                sess.executor.execute(&call, ide_guard.as_deref_mut()).await
            };
            if outcome.edit_info.as_ref().is_some_and(|(.., done)| *done) {
                repeated.edited();
            } else {
                repeated.note(&call.name, &call.arguments, &mut outcome.output);
            }
            if let Some((file, hunks, applied)) = outcome.edit_info {
                if applied && !edited_files.contains(&file) {
                    edited_files.push(file.clone());
                }
                if applied {
                    run_edit_hook(input, &file, hunks, sess, emit).await;
                }
                let ev = AgentEvent::EditProposed {
                    session_id: input.session_id.to_string(),
                    file,
                    hunks,
                    applied,
                    summary: outcome.summary.clone(),
                };
                emit(ev.clone())?;
                sess.log_events.push(ev);
            }
            let ev = AgentEvent::ToolResult {
                session_id: input.session_id.to_string(),
                call_id: call.id.clone(),
                name: call.name.clone(),
                truncated: outcome.truncated,
                summary: outcome.summary,
            };
            emit(ev.clone())?;
            sess.log_events.push(ev);
            PrefixManager::push_tool_result(&mut messages, call.id.clone(), outcome.output, None);
        }
        if let Some(why) = repeated.stop_reason() {
            final_text = Some(format!("(the worker was {why})"));
            break;
        }
    }

    let mut text = match final_text {
        Some(t) if !t.is_empty() => t,
        Some(_) => "(the worker finished without a report)".to_string(),
        None => format!("(the worker stopped after {max_steps} steps without finishing)"),
    };
    if !edited_files.is_empty() {
        text.push_str("\n\nFiles changed: ");
        text.push_str(&edited_files.join(", "));
    }
    Ok((text, stats))
}
