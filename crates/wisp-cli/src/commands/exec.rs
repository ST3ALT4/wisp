//! Streaming `wisp ask` and `wisp run` command handlers.

use std::borrow::Cow;
use std::io::{self, IsTerminal};
use std::process::ExitCode;

use anstyle::{Effects, Style};
use anyhow::Result;
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_proto::{
    AgentEvent, ApprovalDecision, AskRequest, RpcMethod, RpcPayload, RpcRequest, RunRequest,
};

use crate::cli::PromptExecArgs;
use crate::client::{
    current_cwd_string, execute_streaming_rpc, explain_backend_error, require_user_config,
    resolve_prompt_and_stdin,
};
use crate::output::CliOutput;
use crate::ui::{Answer, EscapeFilter, read_answer};

/// Exit status of a run that stopped before the model ended by itself.
const INCOMPLETE_STATUS: u8 = 2;

/// Combined options for `wisp run`.
pub(crate) struct RunArgs {
    pub(crate) exec: PromptExecArgs,
    pub(crate) harness: Option<String>,
    pub(crate) ide_socket: Option<String>,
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
        .map(drop)
        .map_err(|e| explain_backend_error(&effective, e))
}

pub(crate) fn cmd_run(config: &WispConfig, opts: RunArgs, out: &CliOutput) -> Result<ExitCode> {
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
        // A script path is relative to here, not to wherever the daemon was started.
        harness: opts.harness.map(|h| match std::fs::canonicalize(&h) {
            Ok(path) if path.is_file() => path.display().to_string(),
            _ => h,
        }),
        auto_approve: false,
        max_steps: opts.max_steps.unwrap_or(0),
        continue_session: opts.continue_session,
        compact: opts.compact,
        roles: opts.roles.into_iter().collect(),
        assistant_works_as: opts.assistant,
        // Ask in the terminal, except for --json consumers and where no terminal can answer.
        interactive_approval: !out.as_json && can_prompt(),
        read_only: opts.plan,
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Run(run_req));
    let done = execute_and_stream(config, &req, opts.exec.no_daemon, out)
        .map_err(|e| explain_backend_error(&effective, e))?;
    Ok(match done {
        RpcPayload::RunDone {
            complete: false, ..
        } => ExitCode::from(INCOMPLETE_STATUS),
        _ => ExitCode::SUCCESS,
    })
}

fn execute_and_stream(
    config: &WispConfig,
    req: &RpcRequest,
    no_daemon: bool,
    out: &CliOutput,
) -> Result<RpcPayload> {
    let mut stream = StreamOutput::detect();
    let done = execute_streaming_rpc(config, req, no_daemon, |ev| {
        if let AgentEvent::ApprovalRequested {
            approval_id,
            kind,
            summary,
            detail,
            ..
        } = &ev
        {
            stream.end_line()?;
            let decision = match ask_on_tty(out, kind, summary, detail) {
                Answer::Decision(decision) => decision,
                // The daemon sees the connection close, stops the run and saves it.
                Answer::Interrupted => std::process::exit(130),
            };
            return Ok(Some(RpcMethod::ApprovalReply {
                approval_id: approval_id.clone(),
                decision,
            }));
        }
        stream.render(&ev, out).map(|()| None)
    })?;
    if !out.as_json {
        stream.end_line()?;
    }
    Ok(done)
}

/// Prints the events of one run: answer tokens to stdout, everything else (if shown) to stderr.
pub(crate) struct StreamOutput {
    /// The answer stopped in the middle of a line.
    mid_line: bool,
    /// Set for a terminal, which the model must not drive. A pipe or file gets the exact bytes.
    answer: Option<EscapeFilter>,
    reasoning: Option<EscapeFilter>,
}

impl StreamOutput {
    pub(crate) fn detect() -> Self {
        Self::new(io::stdout().is_terminal(), io::stderr().is_terminal())
    }

    fn new(stdout_tty: bool, stderr_tty: bool) -> Self {
        Self {
            mid_line: false,
            answer: stdout_tty.then(EscapeFilter::default),
            reasoning: stderr_tty.then(EscapeFilter::default),
        }
    }

    /// The part of an answer chunk to print.
    fn answer_text<'a>(&mut self, text: &'a str) -> Cow<'a, str> {
        clean(&mut self.answer, text)
    }

    /// Finish a partial answer line, so other output never glues onto it.
    pub(crate) fn end_line(&mut self) -> Result<()> {
        if std::mem::take(&mut self.mid_line) {
            sayln!()?;
        }
        Ok(())
    }

    pub(crate) fn render(&mut self, ev: &AgentEvent, out: &CliOutput) -> Result<()> {
        if out.as_json {
            return sayln!("{}", serde_json::to_string(ev)?);
        }
        match ev {
            AgentEvent::ReasoningDelta { text, .. } => {
                let text = clean(&mut self.reasoning, text);
                if out.ui.stderr_color() {
                    let dim = Style::new().effects(Effects::DIMMED);
                    noted!("{}{text}{}", dim.render(), dim.render_reset());
                } else {
                    noted!("{text}");
                }
            }
            AgentEvent::TokenDelta { text, .. } => {
                let text = self.answer_text(text);
                if !text.is_empty() {
                    self.mid_line = !text.ends_with('\n');
                }
                say!("{text}")?;
            }
            _ => {
                if let Some(line) = out.ui.format_stderr_event(ev) {
                    self.end_line()?;
                    notedln!("{line}");
                }
            }
        }
        Ok(())
    }
}

fn clean<'a>(filter: &mut Option<EscapeFilter>, text: &'a str) -> Cow<'a, str> {
    match filter {
        Some(filter) => Cow::Owned(filter.push(text)),
        None => Cow::Borrowed(text),
    }
}

/// Whether a person can answer prompts: stderr is a terminal and `/dev/tty` opens (stdin may
/// be a pipe carrying the prompt, so answers are read from the terminal directly).
pub(crate) fn can_prompt() -> bool {
    io::stderr().is_terminal() && std::fs::File::open("/dev/tty").is_ok()
}

/// Show an approval request on stderr and read the answer from the terminal. Any failure to
/// read counts as "no": an unanswered request must never turn into an allowed action.
pub(crate) fn ask_on_tty(out: &CliOutput, kind: &str, summary: &str, detail: &str) -> Answer {
    noted!("{}", out.ui.format_approval(kind, summary, detail));
    read_answer().unwrap_or_else(|_| {
        notedln!();
        Answer::Decision(ApprovalDecision::Deny)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_terminal_gets_filtered_answers() {
        let raw = "a\u{1b}[31mb\r\n";
        assert_eq!(StreamOutput::new(true, true).answer_text(raw), "ab\n");
        assert_eq!(StreamOutput::new(false, true).answer_text(raw), raw);
    }
}
