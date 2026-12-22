//! Streaming `wisp ask` and `wisp run` command handlers.

use std::io::{self, IsTerminal, Write};

use anstyle::{Effects, Style};
use anyhow::Result;
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_proto::{AgentEvent, ApprovalDecision, AskRequest, RpcMethod, RpcRequest, RunRequest};

use crate::cli::PromptExecArgs;
use crate::client::{
    current_cwd_string, execute_streaming_rpc, explain_backend_error, require_user_config,
    resolve_prompt_and_stdin,
};
use crate::output::CliOutput;
use crate::ui::parse_approval_answer;

/// Combined options for `wisp run`.
pub(crate) struct RunArgs {
    pub(crate) exec: PromptExecArgs,
    pub(crate) harness: Option<String>,
    pub(crate) ide_socket: Option<String>,
    pub(crate) auto_approve: bool,
    pub(crate) max_steps: Option<u32>,
    pub(crate) continue_session: Option<String>,
    pub(crate) compact: bool,
    pub(crate) roles: Vec<(String, String)>,
    pub(crate) assistant: Option<wisp_proto::WorksAs>,
    pub(crate) plan: bool,
}

pub(crate) fn cmd_ask(config: &WispConfig, opts: PromptExecArgs, out: &CliOutput) -> Result<()> {
    let effective = require_user_config(config)?;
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
        .map_err(|e| explain_backend_error(&effective, e))
}

pub(crate) fn cmd_run(config: &WispConfig, opts: RunArgs, out: &CliOutput) -> Result<()> {
    let effective = require_user_config(config)?;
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
        // A script path is relative to here, not to wherever the daemon was started.
        harness: opts.harness.map(|h| match std::fs::canonicalize(&h) {
            Ok(path) if path.is_file() => path.display().to_string(),
            _ => h,
        }),
        auto_approve: opts.auto_approve,
        max_steps: opts.max_steps.map_or(0, |v| v.clamp(1, 24)),
        continue_session: opts.continue_session,
        compact: opts.compact,
        roles: opts.roles.into_iter().collect(),
        assistant_works_as: opts.assistant,
        // Ask in the terminal when nothing else will: not with --auto-approve, not for
        // --json consumers, and only when a terminal is there to answer.
        interactive_approval: !opts.auto_approve && !out.as_json && can_prompt(),
        read_only: opts.plan,
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Run(run_req));
    execute_and_stream(config, &req, opts.exec.no_daemon, out)
        .map_err(|e| explain_backend_error(&effective, e))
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
        if let AgentEvent::ApprovalRequested {
            approval_id,
            kind,
            summary,
            detail,
            ..
        } = &ev
        {
            if mid_line {
                writeln!(stdout)?;
                stdout.flush()?;
                mid_line = false;
            }
            let decision = ask_on_tty(out, kind, summary, detail);
            return Ok(Some(RpcMethod::ApprovalReply {
                approval_id: approval_id.clone(),
                decision,
            }));
        }
        render_rpc_event(&ev, out, &mut stdout, &mut mid_line).map(|()| None)
    })?;
    if !out.as_json && mid_line {
        writeln!(stdout)?;
        stdout.flush()?;
    }
    Ok(())
}

/// Print one streamed event: answer tokens to stdout, everything else (if shown) to stderr.
pub(crate) fn render_rpc_event(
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

/// Whether a person can answer prompts: stderr is a terminal and `/dev/tty` opens (stdin may
/// be a pipe carrying the prompt, so answers are read from the terminal directly).
pub(crate) fn can_prompt() -> bool {
    io::stderr().is_terminal() && std::fs::File::open("/dev/tty").is_ok()
}

/// Show an approval request on stderr and read the answer from the terminal. Any failure to
/// read counts as "no": an unanswered request must never turn into an allowed action.
pub(crate) fn ask_on_tty(
    out: &CliOutput,
    kind: &str,
    summary: &str,
    detail: &str,
) -> ApprovalDecision {
    eprint!("{}", out.ui.format_approval(kind, summary, detail));
    let _ = io::stderr().flush();
    let mut answer = String::new();
    let read = std::fs::File::open("/dev/tty")
        .map(io::BufReader::new)
        .and_then(|mut tty| io::BufRead::read_line(&mut tty, &mut answer));
    match read {
        Ok(n) if n > 0 => parse_approval_answer(&answer),
        _ => {
            eprintln!();
            ApprovalDecision::Deny
        }
    }
}
