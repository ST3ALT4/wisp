//! Streaming `wisp ask` and `wisp run` command handlers.

use std::io::{self, Write};

use anstyle::{Effects, Style};
use anyhow::Result;
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_proto::{AgentEvent, AskRequest, RpcMethod, RpcRequest, RunRequest};

use crate::cli::PromptExecArgs;
use crate::client::{current_cwd_string, execute_streaming_rpc, resolve_prompt_and_stdin};
use crate::output::CliOutput;

/// Combined options for `wisp run`.
pub(crate) struct RunArgs {
    pub(crate) exec: PromptExecArgs,
    pub(crate) harness: Option<String>,
    pub(crate) ide_socket: Option<String>,
    pub(crate) auto_approve: bool,
    pub(crate) max_steps: Option<u32>,
}

pub(crate) fn cmd_ask(config: &WispConfig, opts: PromptExecArgs, out: &CliOutput) -> Result<()> {
    let (prompt, context) = resolve_prompt_and_stdin(opts.prompt, opts.no_stdin)?;
    let cwd = current_cwd_string();
    let prompt = wisp_core::context::mentions::expand_mentions(&prompt, std::path::Path::new(&cwd));
    let ask_req = AskRequest {
        prompt,
        stdin_context: context,
        model_override: opts.model,
        cwd,
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Ask(ask_req));
    execute_and_stream(config, &req, opts.no_daemon, out)
}

pub(crate) fn cmd_run(config: &WispConfig, opts: RunArgs, out: &CliOutput) -> Result<()> {
    let (prompt, context) = resolve_prompt_and_stdin(opts.exec.prompt, opts.exec.no_stdin)?;
    let cwd = current_cwd_string();
    let prompt = wisp_core::context::mentions::expand_mentions(&prompt, std::path::Path::new(&cwd));
    let run_req = RunRequest {
        prompt,
        stdin_context: context,
        cwd,
        ide_socket: opts.ide_socket.or_else(|| config.ide.socket.clone()),
        model_override: opts.exec.model,
        reasoning_override: None,
        child_lifeline: None,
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
    let mut stdout = io::stdout();
    let mut mid_line = false;
    execute_streaming_rpc(config, req, no_daemon, |ev| {
        render_rpc_event(&ev, out, &mut stdout, &mut mid_line)
    })?;
    if !out.as_json && mid_line {
        writeln!(stdout)?;
        stdout.flush()?;
    }
    Ok(())
}

/// Print one streamed event: answer tokens to stdout, everything else (if shown) to stderr.
fn render_rpc_event(
    ev: &AgentEvent,
    out: &CliOutput,
    stdout: &mut io::Stdout,
    mid_line: &mut bool,
) -> Result<()> {
    if out.as_json {
        let line = serde_json::to_string(ev)?;
        writeln!(stdout, "{line}")?;
        stdout.flush()?;
        return Ok(());
    }
    match ev {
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
            if !text.is_empty() {
                *mid_line = !text.ends_with('\n');
            }
            write!(stdout, "{text}")?;
            stdout.flush()?;
        }
        _ => {
            if let Some(line) = out.ui.format_stderr_event(ev) {
                // Finish a partial answer line first so stderr lines never glue onto it.
                if *mid_line {
                    writeln!(stdout)?;
                    stdout.flush()?;
                    *mid_line = false;
                }
                eprintln!("{line}");
            }
        }
    }
    Ok(())
}
