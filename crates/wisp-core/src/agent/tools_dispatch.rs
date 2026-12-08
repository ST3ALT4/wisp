//! Tool call execution loop, `PreToolCall` / `PostEdit` Lua hooks, and post-edit verification.

use std::sync::Arc;

use serde_json::Value;
use tokio::sync::Mutex;
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AdaptiveProfile, AgentEvent, DelegationRole};

use super::setup::PreparedSession;
use super::verify::{
    SdkDrain, VerifyContext, apply_pre_tool_hook, call_hook_draining, verify_after_edits,
};
use crate::config::WispConfig;
use crate::context::prefix::PrefixManager;
use crate::error::CoreError;
use crate::inference::ToolCall;
use crate::lua_bridge::drain_sdk_events;

pub(super) struct ToolDispatchInput<'a> {
    pub(super) session_id: &'a str,
    pub(super) cwd: &'a str,
    pub(super) config: &'a WispConfig,
    pub(super) profile: &'a AdaptiveProfile,
    pub(super) harness_cpus: &'a [usize],
    pub(super) ide: &'a Arc<Mutex<Option<DynIdeBridge>>>,
    pub(super) lua_worker: Option<&'a Arc<LuaWorker>>,
    pub(super) role: DelegationRole,
    pub(super) tool_calls: &'a [ToolCall],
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
                    role: input.role,
                },
                &mut SdkDrain {
                    rx: &mut sess.sdk_rx,
                    emit,
                    log_events: &mut sess.log_events,
                },
            )
            .await;
            sess.has_lsp_diagnostics = verify_out.has_lsp_diagnostics;
            if verify_out.escalate_think {
                sess.force_think = true;
                *repair_attempt += 1;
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
    Ok(())
}
