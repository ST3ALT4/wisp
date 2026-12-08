//! Streaming `wisp ask` and `wisp run` command handlers.

use std::io::{self, Write};

use anstyle::{Effects, Style};
use anyhow::Result;
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_proto::{
    AgentEvent, AskRequest, ModelTier, OrchestrationMode, ReasoningEffort, RpcMethod, RpcPayload,
    RpcRequest, RunRequest,
};

use crate::cli::{CliChildLifeline, CliOrchestrationMode, CliReasoning, PromptExecArgs};
use crate::client::{current_cwd_string, execute_streaming_rpc, resolve_prompt_and_stdin};
use crate::output::CliOutput;

/// Combined options for `wisp run`.
pub(crate) struct RunArgs {
    pub(crate) exec: PromptExecArgs,
    pub(crate) reasoning: Option<CliReasoning>,
    pub(crate) harness: Option<String>,
    pub(crate) ide_socket: Option<String>,
    pub(crate) mode: Option<CliOrchestrationMode>,
    pub(crate) child_lifeline: Option<CliChildLifeline>,
    pub(crate) idle_ttl_secs: u64,
    pub(crate) auto_approve: bool,
    pub(crate) max_steps: Option<u32>,
}

pub(crate) fn cmd_ask(config: &WispConfig, opts: PromptExecArgs, out: &CliOutput) -> Result<()> {
    let (prompt, context) = resolve_prompt_and_stdin(opts.prompt, opts.no_stdin)?;
    let cwd = current_cwd_string();
    let resolved_tier = opts.tier.map_or(config.default_tier, ModelTier::from);
    let ask_req = AskRequest {
        prompt,
        stdin_context: context,
        tier: resolved_tier,
        model_override: opts.model,
        cwd,
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Ask(ask_req));
    execute_and_stream(config, &req, opts.no_daemon, out)
}

pub(crate) fn cmd_run(config: &WispConfig, opts: RunArgs, out: &CliOutput) -> Result<()> {
    let (prompt, context) = resolve_prompt_and_stdin(opts.exec.prompt, opts.exec.no_stdin)?;
    let cwd = current_cwd_string();
    let child_lifeline = opts
        .child_lifeline
        .map(|l| l.into_policy(opts.idle_ttl_secs));
    let run_req = RunRequest {
        prompt,
        stdin_context: context,
        cwd,
        ide_socket: opts.ide_socket.or_else(|| config.ide.socket.clone()),
        tier: opts.exec.tier.map(ModelTier::from),
        model_override: opts.exec.model,
        reasoning_override: opts.reasoning.map(ReasoningEffort::from),
        orchestration_mode: opts.mode.map(OrchestrationMode::from),
        child_lifeline,
        harness: opts.harness,
        auto_approve: opts.auto_approve,
        max_steps: opts.max_steps.map_or(0, |v| v.clamp(1, 24)),
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Run(run_req));
    execute_and_stream(config, &req, opts.exec.no_daemon, out)
}

fn execute_and_stream(
    config: &WispConfig,
    req: &RpcRequest,
    no_daemon: bool,
    out: &CliOutput,
) -> Result<()> {
    let mut active_threads = 0usize;
    let mut active_ctx = 0u32;
    let mut stdout = io::stdout();

    let payload = execute_streaming_rpc(config, req, no_daemon, |ev| {
        render_rpc_event(ev, out, &mut stdout, &mut active_threads, &mut active_ctx)
    })?;

    finish_rpc_output(&payload, out, &mut stdout, active_threads, active_ctx)
}

fn render_rpc_event(
    ev: AgentEvent,
    out: &CliOutput,
    stdout: &mut io::Stdout,
    active_threads: &mut usize,
    active_ctx: &mut u32,
) -> Result<()> {
    if out.as_json {
        let line = serde_json::to_string(&ev)?;
        writeln!(stdout, "{line}")?;
        stdout.flush()?;
        return Ok(());
    }
    match &ev {
        AgentEvent::ProfileComputed { profile, .. } => {
            *active_threads = profile.inference_threads;
            *active_ctx = profile.max_num_ctx;
        }
        AgentEvent::ReasoningDelta { text, .. } => {
            if out.ui.stderr_color() {
                let dim = Style::new().effects(Effects::DIMMED);
                eprint!("{}{text}{}", dim.render(), dim.render_reset());
            } else {
                eprint!("{text}");
            }
            let _ = io::stderr().flush();
        }
        AgentEvent::TokenDelta { text, .. } => {
            write!(stdout, "{text}")?;
            stdout.flush()?;
        }
        _ => {
            if let Some(line) = out.ui.format_stderr_event(&ev) {
                eprintln!("{line}");
            }
        }
    }
    Ok(())
}

fn finish_rpc_output(
    payload: &RpcPayload,
    out: &CliOutput,
    stdout: &mut io::Stdout,
    active_threads: usize,
    active_ctx: u32,
) -> Result<()> {
    if out.as_json {
        return Ok(());
    }

    writeln!(stdout)?;
    stdout.flush()?;

    match payload {
        RpcPayload::AskDone { stats: Some(s), .. } => {
            eprintln!(
                "{}",
                out.ui
                    .format_stats_footer(s, None, active_threads, active_ctx)
            );
        }
        RpcPayload::RunDone {
            steps,
            stats: Some(s),
            ..
        } => {
            eprintln!(
                "{}",
                out.ui
                    .format_stats_footer(s, Some(*steps), active_threads, active_ctx)
            );
        }
        _ => {}
    }
    Ok(())
}
