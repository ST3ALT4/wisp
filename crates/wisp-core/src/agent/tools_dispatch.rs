//! Tool call execution loop, `PreToolCall` / `PostEdit` Lua hooks, and post-edit verification.

use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{Mutex, Semaphore};
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AdaptiveProfile, AgentEvent};

use super::advisor::{ASK_ADVISOR_TOOL, AdviceTrigger, STUCK_AFTER_FAILURES};
use super::setup::PreparedSession;
use super::step::is_main;
use super::verify::{
    SdkDrain, VerifyContext, apply_pre_tool_hook, call_hook_draining, verify_after_edits,
};
use crate::config::WispConfig;
use crate::context::prefix::PrefixManager;
use crate::error::CoreError;
use crate::inference::{ChatMessage, ToolCall};
use crate::lua_bridge::drain_sdk_events;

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
    pub(super) inference_semaphore: &'a Semaphore,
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
            && worker.has_hook(HookEvent::PreToolCall)
        {
            apply_pre_tool_hook(
                worker,
                &mut active_call,
                sess.sdk_bridge.as_ref(),
                &mut SdkDrain {
                    rx: &mut sess.sdk_rx,
                    emit,
                    log_events: &mut sess.log_events,
                },
            )
            .await
        } else {
            None
        };

        let (output_text, truncated, summary) = if let Some(reason) = denied_reason {
            let msg = format!("tool_denied: {reason}");
            (msg.clone(), false, msg)
        } else if active_call.name == ASK_ADVISOR_TOOL && sess.advisor.is_some() {
            let question = serde_json::from_str::<Value>(&active_call.arguments)
                .ok()
                .and_then(|v| {
                    v.get("question")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_else(|| active_call.arguments.clone());
            let advice = consult_advisor(&input, AdviceTrigger::Ask, &question, sess, emit).await?;
            (advice, false, "advisor answered".to_string())
        } else if sess.lua_tool_names.contains(&active_call.name)
            && let Some(worker) = input.lua_worker
        {
            let args_val: Value = serde_json::from_str(&active_call.arguments)
                .unwrap_or_else(|_| Value::Object(Default::default()));
            let tool_fut = worker.call_tool(
                &active_call.name,
                args_val,
                serde_json::json!({ "cwd": input.cwd }),
                sess.sdk_bridge.as_ref(),
            );
            match drain_sdk_events(tool_fut, &mut sess.sdk_rx, emit, &mut sess.log_events).await {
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

                if applied
                    && let Some(worker) = input.lua_worker
                    && worker.has_hook(HookEvent::PostEdit)
                {
                    let _ = call_hook_draining(
                        worker,
                        HookEvent::PostEdit,
                        serde_json::json!({ "file": file, "hunks": hunks }),
                        sess.sdk_bridge.as_ref(),
                        &mut SdkDrain {
                            rx: &mut sess.sdk_rx,
                            emit,
                            log_events: &mut sess.log_events,
                        },
                    )
                    .await;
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

        let tool_suffix = if !edited_files.is_empty() && input.config.verify.auto_verify {
            let verify_out = verify_after_edits(
                VerifyContext {
                    cwd: input.cwd,
                    config: input.config,
                    profile: input.profile,
                    harness_cpus: input.harness_cpus,
                    nice_level: sess.nice_level,
                    edited_files: &edited_files,
                    prior_has_lsp_diagnostics: sess.has_lsp_diagnostics,
                    ide: input.ide,
                    lua_worker: input.lua_worker,
                    sdk: sess.sdk_bridge.as_ref(),
                },
                &mut SdkDrain {
                    rx: &mut sess.sdk_rx,
                    emit,
                    log_events: &mut sess.log_events,
                },
            )
            .await;
            sess.has_lsp_diagnostics = verify_out.has_lsp_diagnostics;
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
                sess.verify_fail_streak = 0;
            }
            verify_out.suffix
        } else {
            None
        };

        PrefixManager::push_tool_result(
            &mut sess.messages,
            active_call.id,
            output_text,
            tool_suffix.as_ref(),
        );
    }

    if sess.verify_fail_streak >= STUCK_AFTER_FAILURES
        && sess
            .advisor
            .as_ref()
            .is_some_and(super::advisor::Advisor::wants_stuck_consult)
    {
        sess.verify_fail_streak = 0;
        let question = match last_failure {
            Some(diag) => format!("My edits keep failing verification. Latest failure:\n{diag}"),
            None => "My edits keep failing verification. What am I missing?".to_string(),
        };
        let advice = consult_advisor(&input, AdviceTrigger::Stuck, &question, sess, emit).await?;
        sess.messages
            .push(ChatMessage::user(format!("[advisor] {advice}")));
    }
    Ok(())
}

/// Consult the advisor, emit start/finish events, and let `on_advice` replace the advice.
async fn consult_advisor<F>(
    input: &ToolDispatchInput<'_>,
    trigger: AdviceTrigger,
    question: &str,
    sess: &mut PreparedSession,
    emit: &mut F,
) -> Result<String, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let Some(mut advisor) = sess.advisor.take() else {
        return Ok("no advisor configured".to_string());
    };
    let model = advisor.model().to_string();
    emit(AgentEvent::AdvisorStarted {
        session_id: input.session_id.to_string(),
        trigger: trigger.as_str().to_string(),
        model: model.clone(),
    })?;
    let result = advisor
        .consult(question, &sess.messages, input.inference_semaphore)
        .await;
    sess.advisor = Some(advisor);
    let outcome = result?;
    let mut advice = outcome.text;

    if outcome.consulted
        && let Some(worker) = input.lua_worker
        && worker.has_hook(HookEvent::OnAdvice)
        && let Ok(Some(patch)) = call_hook_draining(
            worker,
            HookEvent::OnAdvice,
            serde_json::json!({
                "trigger": trigger.as_str(),
                "model": model,
                "question": question,
                "advice": advice,
            }),
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sess.sdk_rx,
                emit,
                log_events: &mut sess.log_events,
            },
        )
        .await
        && let Some(replaced) = patch.get("advice").and_then(Value::as_str)
    {
        advice = replaced.to_string();
    }

    let ev = AgentEvent::AdvisorConsulted {
        session_id: input.session_id.to_string(),
        trigger: trigger.as_str().to_string(),
        model,
        question: question.to_string(),
        advice: advice.clone(),
        stats: outcome.stats,
    };
    emit(ev.clone())?;
    sess.log_events.push(ev);
    Ok(advice)
}
