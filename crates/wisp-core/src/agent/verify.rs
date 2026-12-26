//! Post-edit verification and Lua hook dispatch helpers for the built-in agent loop.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{Mutex, mpsc};
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::{HostSdkHandler, LuaWorker};
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, EditorDiagnosticSeverity, EditorSnapshot,
};

use crate::config::WispConfig;
use crate::config::parsers::{after_from_lua, parse_reasoning_effort};
use crate::context::budget::{DEFAULT_HEAD_LINES, DEFAULT_TAIL_LINES, truncate_tool_output};
use crate::context::prefix::DynamicSuffixContext;
use crate::error::CoreError;
use crate::inference::ToolCall;
use crate::lua_bridge::drain_sdk_events;
use crate::routing::{RoleRegistry, TurnAssignment};
use crate::tools::approval::{HookDecision, parse_hook_decision};
use crate::tools::run_bounded_shell;

/// Shared SDK event sink threaded through Lua hook and verification calls.
pub(super) struct SdkDrain<'a, F> {
    pub rx: &'a mut mpsc::Receiver<AgentEvent>,
    pub emit: &'a mut F,
    pub log_events: &'a mut Vec<AgentEvent>,
    pub session_id: &'a str,
}

impl<F> SdkDrain<'_, F>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    /// Tell the user something went wrong in their Lua without ending the run.
    pub fn notice(&mut self, text: String) {
        let ev = AgentEvent::Notice {
            session_id: self.session_id.to_string(),
            text,
        };
        // A client that went away is noticed at the next event that matters.
        if (self.emit)(ev.clone()).is_ok() {
            self.log_events.push(ev);
        }
    }
}

/// Turn metadata passed to the Lua `on_route` hook.
pub(super) struct RouteHookInput<'a> {
    pub prompt: &'a str,
    pub step: u32,
    pub repair_attempt: u32,
    pub has_lsp_diagnostics: bool,
    pub language_id: Option<&'a str>,
}

/// Context required for post-edit IDE reload, shell verification, and Lua `on_verify` hooks.
pub(super) struct VerifyContext<'a> {
    pub cwd: &'a str,
    pub config: &'a WispConfig,
    pub profile: &'a AdaptiveProfile,
    pub harness_cpus: &'a [usize],
    pub nice_level: Option<i8>,
    pub edited_files: &'a [String],
    /// Consecutive failed verifications on main before this one (`fail_streak` for Lua).
    pub prior_fail_streak: u32,
    pub ide: &'a Arc<Mutex<Option<DynIdeBridge>>>,
    pub lua_worker: Option<&'a Arc<LuaWorker>>,
    pub sdk: &'a dyn HostSdkHandler,
    /// Byte cap for verify output and diagnostics (scaled to the context window).
    pub max_output_bytes: usize,
}

/// Outcome of post-edit verification attached to the next tool turn.
pub(super) struct VerifyOutcome {
    pub has_lsp_diagnostics: bool,
    /// Verification found diagnostics or failures (input to the assistant "stuck" trigger).
    pub failed: bool,
    pub suffix: Option<DynamicSuffixContext>,
    /// `on_verify_fail` override of the "stuck" consult: `Some(true)` forces one, `Some(false)`
    /// suppresses it, `None` keeps the built-in streak rule.
    pub consult: Option<bool>,
    /// Question for that consult chosen by `on_verify_fail`.
    pub consult_question: Option<String>,
}

/// Run a hook while forwarding the events it emits. A hook that fails is reported to the user
/// here, so callers can carry on as if it had no answer.
pub(super) async fn call_hook_draining<F>(
    worker: &LuaWorker,
    event: HookEvent,
    payload: Value,
    sdk: &dyn HostSdkHandler,
    drain: &mut SdkDrain<'_, F>,
) -> Result<Option<Value>, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let res = drain_sdk_events(
        worker.call_hook(event, payload, sdk),
        drain.rx,
        drain.emit,
        drain.log_events,
    )
    .await;
    if let Err(ref e) = res {
        drain.notice(format!("Lua hook {} failed: {e}", event.as_str()));
    }
    res
}

/// Let Lua's `on_route` pick the turn's role, model, effort, sampling, and `after` policy.
///
/// Returns the `after` policy the hook asked for, if any.
pub(super) async fn apply_lua_route_hook<F>(
    worker: &LuaWorker,
    roles: &RoleRegistry,
    assignment: &mut TurnAssignment,
    input: RouteHookInput<'_>,
    sdk: &dyn HostSdkHandler,
    drain: &mut SdkDrain<'_, F>,
) -> Option<ChildLifelinePolicy>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let Ok(Some(patch)) = call_hook_draining(
        worker,
        HookEvent::OnRoute,
        serde_json::json!({
            "prompt": input.prompt,
            "step": input.step,
            "repair_attempt": input.repair_attempt,
            "has_lsp_diagnostics": input.has_lsp_diagnostics,
            "language_id": input.language_id,
            "role": assignment.role,
            "roles": roles.names(),
            "model": assignment.model,
            "reasoning_effort": assignment.effort.to_string(),
        }),
        sdk,
        drain,
    )
    .await
    else {
        return None;
    };

    let effort = patch
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(|raw| {
            parse_reasoning_effort(raw)
                .map_err(|e| drain.notice(format!("on_route: {e}; ignored")))
                .ok()
        });
    if let Some(name) = patch.get("role").and_then(Value::as_str) {
        match roles.get(name) {
            Some(role) => *assignment = roles.assign(role, effort, input.repair_attempt),
            None => drain.notice(format!(
                "on_route: no role `{name}` (have: {}); staying on {}",
                roles.names().join(", "),
                assignment.role
            )),
        }
    }
    if let Some(model) = patch.get("model").and_then(Value::as_str) {
        assignment.model = model.to_string();
    }
    if let Some(eff) = effort {
        assignment.effort = eff;
        assignment.sampling = roles.sampling_for(eff, assignment.sampling.max_tokens);
    }
    assignment.reason = "chosen by Lua on_route".to_string();
    if let Some(samp) = patch.get("sampling") {
        match serde_json::from_value::<wisp_lua::LuaSamplingOverrides>(samp.clone()) {
            Ok(ov) => ov.apply_to(&mut assignment.sampling),
            Err(e) => drain.notice(format!("on_route: invalid sampling, ignored: {e}")),
        }
    }

    after_from_lua(&patch).unwrap_or_else(|e| {
        drain.notice(format!("on_route: {e}; ignored"));
        None
    })
}

pub(super) async fn apply_tool_call_hook<F>(
    worker: &LuaWorker,
    call: &mut ToolCall,
    sdk: &dyn HostSdkHandler,
    drain: &mut SdkDrain<'_, F>,
) -> Option<String>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let parsed_args: Value = serde_json::from_str(&call.arguments)
        .unwrap_or_else(|_| Value::String(call.arguments.clone()));
    let answer = call_hook_draining(
        worker,
        HookEvent::OnToolCall,
        serde_json::json!({
            "id": call.id,
            "name": call.name,
            "arguments": parsed_args,
        }),
        sdk,
        drain,
    )
    .await;
    let decision = match answer {
        Ok(Some(decision)) => decision,
        Ok(None) => return None,
        // The hook may be there to block this very call, so a broken one must not let it through.
        Err(e) => return Some(format!("the on_tool_call hook failed: {e}")),
    };

    if decision.get("action").and_then(Value::as_str) == Some("modify") {
        return match decision.get("arguments") {
            Some(args) => {
                call.arguments = args.to_string();
                None
            }
            None => Some("the on_tool_call hook gave no `arguments` to use".to_string()),
        };
    }
    match parse_hook_decision(&decision) {
        Some(HookDecision::Deny(reason)) => Some(reason),
        // The call still goes through the usual approval.
        Some(HookDecision::Allow) | None => None,
    }
}

pub(super) async fn verify_after_edits<F>(
    ctx: VerifyContext<'_>,
    drain: &mut SdkDrain<'_, F>,
) -> VerifyOutcome
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    // Only what this check finds counts, never what an earlier one left behind.
    let mut has_lsp_diagnostics = false;
    let mut verify_snap: Option<EditorSnapshot> = None;
    let mut verify_failures = Vec::new();
    {
        let mut ide_guard = ctx.ide.lock().await;
        if let Some(bridge) = ide_guard.as_deref_mut() {
            let caps = bridge.capabilities();
            if caps.buffer_reload {
                let _ = bridge.reload_buffers(ctx.edited_files).await;
            }
            if ctx.config.verify.lsp_diagnostics && caps.diagnostics {
                match bridge.fetch_snapshot().await {
                    Ok(snap) => {
                        has_lsp_diagnostics = has_errors(&snap);
                        verify_snap = Some(snap);
                    }
                    Err(e) => drain.notice(format!(
                        "verify: no diagnostics from the editor ({e}); this edit was not checked by LSP"
                    )),
                }
            }
        }
    }

    if let Some(verify_cmd) = ctx.config.verify.command.as_deref() {
        // A verify command that times out or cannot start is a failure, never a silent pass.
        match run_bounded_shell(
            Path::new(ctx.cwd),
            verify_cmd,
            ctx.harness_cpus,
            ctx.nice_level,
            ctx.profile.max_build_jobs,
            ctx.config.verify.timeout_secs,
            &ctx.config.tools.shell,
        )
        .await
        {
            Ok((0, _)) => {}
            Ok((code, out)) => {
                let (bounded_out, _) = truncate_tool_output(
                    &out,
                    DEFAULT_HEAD_LINES,
                    DEFAULT_TAIL_LINES,
                    ctx.max_output_bytes,
                );
                verify_failures.push(format!(
                    "verify `{verify_cmd}` failed (exit {code}):\n{bounded_out}"
                ));
            }
            Err(e) => verify_failures.push(format!("verify `{verify_cmd}` did not complete: {e}")),
        }
    }

    if let Some(worker) = ctx.lua_worker
        && worker.has_hook(HookEvent::OnVerify)
    {
        let answer = call_hook_draining(
            worker,
            HookEvent::OnVerify,
            serde_json::json!({
                "cwd": ctx.cwd,
                "edited_files": ctx.edited_files,
                "diagnostics": verify_snap.as_ref().map(|s| &s.diagnostics),
            }),
            ctx.sdk,
            drain,
        )
        .await;
        match answer {
            Ok(Some(res)) if res.get("ok").and_then(Value::as_bool) == Some(false) => {
                let message = res
                    .get("message")
                    .and_then(Value::as_str)
                    .filter(|m| !m.trim().is_empty())
                    .unwrap_or("the on_verify hook reported a failure without a message");
                verify_failures.push(message.to_string());
            }
            Ok(_) => {}
            // A check that broke did not pass.
            Err(e) => verify_failures.push(format!("the on_verify hook did not complete: {e}")),
        }
    }

    let (mut consult, mut consult_question) = (None, None);
    if (has_lsp_diagnostics || !verify_failures.is_empty())
        && let Some(worker) = ctx.lua_worker
        && worker.has_hook(HookEvent::OnVerifyFail)
        && let Ok(Some(patch)) = call_hook_draining(
            worker,
            HookEvent::OnVerifyFail,
            serde_json::json!({
                "diagnostics": verify_snap.as_ref().map(|s| &s.diagnostics),
                "failures": verify_failures,
                "fail_streak": ctx.prior_fail_streak.saturating_add(1),
            }),
            ctx.sdk,
            drain,
        )
        .await
    {
        consult = patch.get("consult").and_then(Value::as_bool);
        consult_question = patch
            .get("question")
            .and_then(Value::as_str)
            .filter(|q| !q.trim().is_empty())
            .map(ToString::to_string);
    }

    let mut sfx = build_suffix(
        ctx.cwd,
        verify_snap.as_ref(),
        ctx.config.ide.max_diagnostics,
    );
    if !verify_failures.is_empty() {
        let combined_fail = verify_failures.join("\n");
        let combined = match sfx.diagnostics {
            Some(existing) => format!("{existing}\n{combined_fail}"),
            None => combined_fail,
        };
        let (bounded, _) = truncate_tool_output(
            &combined,
            DEFAULT_HEAD_LINES,
            DEFAULT_TAIL_LINES,
            ctx.max_output_bytes,
        );
        sfx.diagnostics = Some(bounded);
    }

    let suffix = if sfx.editor_snapshot.is_some() || sfx.diagnostics.is_some() {
        Some(sfx)
    } else {
        None
    };

    VerifyOutcome {
        has_lsp_diagnostics,
        failed: has_lsp_diagnostics || !verify_failures.is_empty(),
        suffix,
        consult,
        consult_question,
    }
}

/// Whether the editor reports errors. Warnings and hints are advisory: counting them would drive
/// needless repair loops and effort escalation.
pub(super) fn has_errors(snap: &EditorSnapshot) -> bool {
    snap.diagnostics
        .iter()
        .any(|d| d.severity == EditorDiagnosticSeverity::Error)
}

pub(super) fn build_suffix(
    cwd: &str,
    snap: Option<&EditorSnapshot>,
    max_diagnostics: usize,
) -> DynamicSuffixContext {
    let editor_snapshot = snap.map(|s| {
        let file = s.active_file.as_deref().unwrap_or("<unnamed>");
        let ft = s.language_id.as_deref().unwrap_or("-");
        let mut desc = format!(
            "ide={} file={file} lang={ft} cursor_line={}",
            s.ide_name, s.cursor_line
        );
        if let Some(sel) = s.selected_text.as_deref().filter(|t| !t.is_empty()) {
            desc.push_str(&format!("\nselection:\n{sel}"));
        }
        desc
    });

    let diagnostics = snap.and_then(|s| {
        if s.diagnostics.is_empty() {
            return None;
        }
        let lines: Vec<String> = s
            .diagnostics
            .iter()
            .take(max_diagnostics.max(1))
            .map(|d| {
                format!(
                    "{}:{}:{}: {:?}: {}",
                    d.file, d.line, d.col, d.severity, d.message
                )
            })
            .collect();
        Some(lines.join("\n"))
    });

    DynamicSuffixContext {
        cwd: Some(cwd.to_string()),
        editor_snapshot,
        diagnostics,
    }
}
