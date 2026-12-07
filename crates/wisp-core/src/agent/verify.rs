//! Post-edit verification and Lua hook dispatch helpers for the built-in agent loop.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{Mutex, mpsc};
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::{HostSdkHandler, LuaWorker};
use wisp_proto::{
    AdaptiveProfile, AgentEvent, ChildLifelinePolicy, DelegationRole, EditorSnapshot,
    ReasoningEffort,
};

use crate::config::{WispConfig, parse_child_lifeline};
use crate::context::budget::{
    DEFAULT_HEAD_LINES, DEFAULT_MAX_TOOL_BYTES, DEFAULT_TAIL_LINES, truncate_tool_output,
};
use crate::context::prefix::DynamicSuffixContext;
use crate::error::CoreError;
use crate::inference::ToolCall;
use crate::lua_bridge::drain_sdk_events;
use crate::orchestrator::{Orchestrator, WorkerAssignment};
use crate::router::sampling_for_effort;
use crate::tools::run_bounded_shell;

/// Shared SDK event sink threaded through Lua hook and verification calls.
pub(super) struct SdkDrain<'a, F> {
    pub rx: &'a mut mpsc::Receiver<AgentEvent>,
    pub emit: &'a mut F,
    pub log_events: &'a mut Vec<AgentEvent>,
}

/// Turn metadata passed to the Lua `on_route` hook.
pub(super) struct RouteHookInput<'a> {
    pub prompt: &'a str,
    pub step: u32,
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
    pub prior_has_lsp_diagnostics: bool,
    pub ide: &'a Arc<Mutex<Option<DynIdeBridge>>>,
    pub lua_worker: Option<&'a Arc<LuaWorker>>,
    pub sdk: &'a dyn HostSdkHandler,
    pub role: DelegationRole,
}

/// Outcome of post-edit verification attached to the next tool turn.
pub(super) struct VerifyOutcome {
    pub has_lsp_diagnostics: bool,
    pub escalate_think: bool,
    pub suffix: Option<DynamicSuffixContext>,
}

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
    drain_sdk_events(
        worker.call_hook(event, payload, sdk),
        drain.rx,
        drain.emit,
        drain.log_events,
    )
    .await
}

pub(super) async fn apply_lua_route_hook<F>(
    worker: &LuaWorker,
    orchestrator: &Orchestrator,
    assignment: &mut WorkerAssignment,
    input: RouteHookInput<'_>,
    sdk: &dyn HostSdkHandler,
    drain: &mut SdkDrain<'_, F>,
) -> Option<ChildLifelinePolicy>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let Ok(Some(route_patch)) = call_hook_draining(
        worker,
        HookEvent::OnRoute,
        serde_json::json!({
            "prompt": input.prompt,
            "step": input.step,
            "has_lsp_diagnostics": input.has_lsp_diagnostics,
            "filetype": input.language_id,
            "language_id": input.language_id,
            "role": assignment.role.to_string(),
            "model": assignment.model,
            "reasoning_effort": assignment.decision.effort.to_string(),
        }),
        sdk,
        drain,
    )
    .await
    else {
        return None;
    };

    if let Some(role_name) = route_patch.get("role").and_then(Value::as_str) {
        if let Some(custom) = orchestrator.assign_named_role(role_name) {
            *assignment = custom;
        } else if role_name.eq_ignore_ascii_case("fast")
            || role_name.eq_ignore_ascii_case("fast_worker")
        {
            if orchestrator.fast_worker_ready() {
                assignment.role = DelegationRole::FastWorker;
            }
        } else if role_name.eq_ignore_ascii_case("think")
            || role_name.eq_ignore_ascii_case("single")
        {
            assignment.role = DelegationRole::ThinkPrimary;
        }
    }
    if let Some(model_over) = route_patch.get("model").and_then(Value::as_str) {
        assignment.model = model_over.to_string();
    }

    if let Some(eff_str) = route_patch.get("reasoning_effort").and_then(Value::as_str) {
        let eff = match eff_str {
            "off" | "none" => ReasoningEffort::Off,
            "high" => ReasoningEffort::High,
            _ => ReasoningEffort::Low,
        };
        assignment.decision.effort = eff;
        assignment.decision.sampling =
            sampling_for_effort(eff, assignment.decision.sampling.max_tokens);
        assignment.decision.reason = "overridden by Lua on_route hook".to_string();
    }
    if let Some(samp) = route_patch.get("sampling") {
        if let Some(t) = samp.get("temperature").and_then(Value::as_f64) {
            assignment.decision.sampling.temperature = t as f32;
        }
        if let Some(p) = samp.get("top_p").and_then(Value::as_f64) {
            assignment.decision.sampling.top_p = p as f32;
        }
        if let Some(k) = samp.get("top_k").and_then(Value::as_u64)
            && let Ok(k32) = u32::try_from(k)
        {
            assignment.decision.sampling.top_k = k32;
        }
        if let Some(pp) = samp.get("presence_penalty").and_then(Value::as_f64) {
            assignment.decision.sampling.presence_penalty = pp as f32;
        }
        if let Some(mp) = samp.get("min_p").and_then(Value::as_f64) {
            assignment.decision.sampling.min_p = Some(mp as f32);
        }
        if let Some(rp) = samp.get("repeat_penalty").and_then(Value::as_f64) {
            assignment.decision.sampling.repeat_penalty = Some(rp as f32);
        }
        if let Some(mt) = samp.get("max_tokens").and_then(Value::as_u64)
            && let Ok(mt32) = u32::try_from(mt)
        {
            assignment.decision.sampling.max_tokens = Some(mt32);
        }
    }

    route_patch
        .get("child_lifeline")
        .and_then(Value::as_str)
        .map(|raw| {
            let ttl = route_patch.get("idle_ttl_secs").and_then(Value::as_u64);
            parse_child_lifeline(raw, ttl)
        })
}

pub(super) async fn apply_pre_tool_hook<F>(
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
    let Ok(Some(decision)) = call_hook_draining(
        worker,
        HookEvent::PreToolCall,
        serde_json::json!({
            "id": call.id,
            "name": call.name,
            "arguments": parsed_args,
        }),
        sdk,
        drain,
    )
    .await
    else {
        return None;
    };

    match decision.get("action").and_then(Value::as_str) {
        Some("deny") => Some(
            decision
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("denied by Lua pre_tool_call hook")
                .to_string(),
        ),
        Some("modify") => {
            if let Some(new_args) = decision.get("arguments") {
                call.arguments =
                    serde_json::to_string(new_args).unwrap_or_else(|_| call.arguments.clone());
            }
            None
        }
        _ => None,
    }
}

pub(super) async fn verify_after_edits<F>(
    ctx: VerifyContext<'_>,
    drain: &mut SdkDrain<'_, F>,
) -> VerifyOutcome
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let mut has_lsp_diagnostics = ctx.prior_has_lsp_diagnostics;
    let mut verify_snap: Option<EditorSnapshot> = None;
    let mut verify_failures = Vec::new();
    {
        let mut ide_guard = ctx.ide.lock().await;
        if let Some(bridge) = ide_guard.as_deref_mut() {
            let caps = bridge.capabilities();
            if caps.buffer_reload {
                let _ = bridge.reload_buffers(ctx.edited_files).await;
            }
            if ctx.config.verify.lsp_diagnostics
                && caps.diagnostics
                && let Ok(snap) = bridge.fetch_snapshot().await
            {
                has_lsp_diagnostics = !snap.diagnostics.is_empty();
                verify_snap = Some(snap);
            }
        }
    }

    if let Some(verify_cmd) = ctx.config.verify.command.as_deref()
        && let Ok((code, out)) = run_bounded_shell(
            Path::new(ctx.cwd),
            verify_cmd,
            ctx.harness_cpus,
            ctx.nice_level,
            ctx.profile.max_build_jobs,
            ctx.config.verify.timeout_secs,
        )
        .await
        && code != 0
    {
        let (bounded_out, _) = truncate_tool_output(
            &out,
            DEFAULT_HEAD_LINES,
            DEFAULT_TAIL_LINES,
            DEFAULT_MAX_TOOL_BYTES,
        );
        verify_failures.push(format!(
            "verify `{verify_cmd}` failed (exit {code}):\n{bounded_out}"
        ));
    }

    if let Some(worker) = ctx.lua_worker
        && worker.has_hook(HookEvent::OnVerify)
        && let Ok(Some(vres)) = call_hook_draining(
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
        .await
        && vres.get("ok").and_then(Value::as_bool) == Some(false)
        && let Some(msg) = vres.get("message").and_then(Value::as_str)
    {
        verify_failures.push(msg.to_string());
    }

    let mut escalate_think = false;
    if has_lsp_diagnostics || !verify_failures.is_empty() {
        if ctx.role == DelegationRole::FastWorker {
            escalate_think = true;
        }
        if let Some(worker) = ctx.lua_worker
            && worker.has_hook(HookEvent::OnVerifyFail)
        {
            let _ = call_hook_draining(
                worker,
                HookEvent::OnVerifyFail,
                serde_json::json!({
                    "diagnostics": verify_snap.as_ref().map(|s| &s.diagnostics),
                    "failures": verify_failures,
                }),
                ctx.sdk,
                drain,
            )
            .await;
        }
    }

    let mut sfx = build_suffix(
        ctx.cwd,
        None,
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
            DEFAULT_MAX_TOOL_BYTES,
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
        escalate_think,
        suffix,
    }
}

pub(super) fn build_suffix(
    cwd: &str,
    git_status: Option<String>,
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
        git_status,
        editor_snapshot,
        diagnostics,
    }
}
