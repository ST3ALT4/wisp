//! `wisp chat`: a continuous terminal conversation with the agent.
//!
//! Every message is an ordinary `run` that continues the previous session, so approvals,
//! `wisp undo`, project instructions and the session log all work as in `wisp run`.
//! `/commands` mirror wisp.nvim's prompt commands. Ctrl-C stops the current reply (the partial
//! run is saved and the chat continues from it); at an empty prompt it exits.

use std::collections::BTreeMap;
use std::io::{self, BufRead, IsTerminal, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_proto::{AgentEvent, RpcMethod, RpcPayload, RpcRequest, RunRequest, WorksAs};

use super::exec::{StreamOutput, ask_on_tty, can_prompt};
use crate::client::{
    call_daemon, current_cwd_string, execute_streaming_rpc, explain_backend_error,
    require_user_config,
};
use crate::output::CliOutput;
use crate::ui::Answer;

/// Options for `wisp chat`.
pub(crate) struct ChatArgs {
    pub(crate) max_steps: Option<u32>,
    pub(crate) no_daemon: bool,
    pub(crate) continue_session: Option<String>,
    pub(crate) plan: bool,
}

/// What carries over from one message to the next.
#[derive(Debug, Default, PartialEq)]
pub(super) struct ChatState {
    /// Session the next message continues (`None` = a fresh chat).
    pub(super) session: Option<String>,
    /// Role → model overrides chosen with `/model`.
    pub(super) roles: BTreeMap<String, String>,
    /// Fold the chat into a summary on the next message (after a model switch).
    pub(super) compact_next: bool,
    /// Assistant mode chosen with `/assistant`.
    pub(super) assistant: Option<WorksAs>,
    /// Plan mode: no edits, only `tools.allow_commands` run.
    pub(super) read_only: bool,
}

/// Result of a `/command`.
#[derive(Debug, PartialEq)]
pub(super) enum CommandOutcome {
    Exit,
    Undo,
    Message(String),
}

impl ChatState {
    /// Build the `run` request that sends `message` as the next turn of this chat.
    pub(super) fn turn_request(
        &self,
        config: &WispConfig,
        message: &str,
        max_steps: Option<u32>,
        interactive_approval: bool,
    ) -> RpcRequest {
        let cwd = current_cwd_string();
        let prompt =
            wisp_core::context::mentions::expand_mentions(message, std::path::Path::new(&cwd));
        RpcRequest::new(
            Uuid::new_v4().to_string(),
            RpcMethod::Run(RunRequest {
                prompt,
                cwd,
                ide_socket: config.ide.socket.clone(),
                max_steps: max_steps.unwrap_or(0),
                continue_session: self.session.clone(),
                compact: self.compact_next && self.session.is_some(),
                roles: self.roles.clone(),
                assistant_works_as: self.assistant,
                read_only: self.read_only,
                interactive_approval,
                ..RunRequest::default()
            }),
        )
    }

    /// Carry the chat over after a turn. Even an interrupted or failed run saved its chat
    /// under the id it `started` with.
    pub(super) fn finish_turn(&mut self, started: Option<String>, result: &Result<RpcPayload>) {
        if started.is_some() {
            self.session = started;
            self.compact_next = false;
        }
        if let Ok(RpcPayload::RunDone { session_id, .. }) = result {
            self.session = Some(session_id.clone());
        }
    }
}

const HELP: &str = "\
/model <model>          switch main's model (or /model assistant=<model>); compacts the chat
/assistant thinker|worker  how the assistant helps main
/plan                   toggle plan mode: read and explain only, no edits
/undo                   revert the files the last reply changed
/new                    start a fresh chat
/session                show the current session id
/exit                   quit (also Ctrl-D, or Ctrl-C at an empty prompt)
End a line with \\ to continue the message on the next line. @path attaches a file.";

/// Apply a `/command` to the chat state.
pub(super) fn handle_command(line: &str, state: &mut ChatState) -> CommandOutcome {
    let mut parts = line.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or_default();
    let arg = parts.next().unwrap_or_default().trim();
    match cmd {
        "/exit" | "/quit" | "/q" => CommandOutcome::Exit,
        "/help" | "/?" => CommandOutcome::Message(HELP.to_string()),
        "/new" | "/clear" => {
            state.session = None;
            state.compact_next = false;
            CommandOutcome::Message("started a fresh chat".to_string())
        }
        "/session" => CommandOutcome::Message(
            state
                .session
                .clone()
                .unwrap_or_else(|| "no session yet".to_string()),
        ),
        "/undo" => CommandOutcome::Undo,
        "/plan" => {
            state.read_only = match arg {
                "on" => true,
                "off" => false,
                _ => !state.read_only,
            };
            CommandOutcome::Message(if state.read_only {
                "plan mode on: no edits, only allow-listed commands".to_string()
            } else {
                "plan mode off".to_string()
            })
        }
        "/model" => {
            if arg.is_empty() {
                return CommandOutcome::Message(
                    "usage: /model <model> or /model <role>=<model>".to_string(),
                );
            }
            let (role, model) = arg
                .split_once('=')
                .map_or(("main", arg), |(r, m)| (r.trim(), m.trim()));
            if role.is_empty() || model.is_empty() {
                return CommandOutcome::Message("usage: /model <role>=<model>".to_string());
            }
            state.roles.insert(role.to_string(), model.to_string());
            // A different model can't reuse the old KV cache or may not share its chat
            // template, so the chat so far is folded into a summary first.
            state.compact_next = state.session.is_some();
            CommandOutcome::Message(format!("{role} → {model} (from the next message)"))
        }
        "/assistant" => match arg {
            "thinker" => {
                state.assistant = Some(WorksAs::Thinker);
                CommandOutcome::Message("assistant works as thinker".to_string())
            }
            "worker" => {
                state.assistant = Some(WorksAs::Worker);
                CommandOutcome::Message("assistant works as worker".to_string())
            }
            _ => CommandOutcome::Message("usage: /assistant thinker|worker".to_string()),
        },
        _ => CommandOutcome::Message(format!("unknown command {cmd}; /help lists them")),
    }
}

/// Socket of the reply in flight, so Ctrl-C can stop just that reply.
#[derive(Clone, Default)]
struct Interrupt {
    active: Arc<Mutex<Option<StdUnixStream>>>,
    fired: Arc<AtomicBool>,
}

impl Interrupt {
    /// Listen for Ctrl-C on a background thread: stop the active reply, or exit when idle.
    fn install() -> Self {
        let this = Self::default();
        let handle = this.clone();
        std::thread::spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            rt.block_on(async move {
                while tokio::signal::ctrl_c().await.is_ok() {
                    handle.fire();
                }
            });
        });
        this
    }

    /// Stop the reply in flight, or quit when there is none to stop.
    fn fire(&self) {
        let active = self.active.lock().ok().and_then(|mut a| a.take());
        match active {
            Some(stream) => {
                self.fired.store(true, Ordering::SeqCst);
                let _ = stream.shutdown(Shutdown::Both);
            }
            None => {
                notedln!();
                std::process::exit(130);
            }
        }
    }

    fn arm(&self, stream: StdUnixStream) {
        self.fired.store(false, Ordering::SeqCst);
        if let Ok(mut a) = self.active.lock() {
            *a = Some(stream);
        }
    }

    fn disarm(&self) -> bool {
        if let Ok(mut a) = self.active.lock() {
            *a = None;
        }
        self.fired.load(Ordering::SeqCst)
    }
}

pub(crate) fn cmd_chat(config: &WispConfig, args: ChatArgs, out: &CliOutput) -> Result<()> {
    if out.as_json {
        bail!("wisp chat is interactive; use `wisp --json run` for machine output");
    }
    if !io::stdin().is_terminal() {
        bail!("wisp chat needs a terminal; use `wisp run` for scripts and pipes");
    }
    let effective = require_user_config(config)?;
    let interrupt = Interrupt::install();
    let mut state = ChatState {
        session: args.continue_session.clone(),
        read_only: args.plan,
        ..ChatState::default()
    };
    notedln!("wisp chat · /help for commands · Ctrl-D to quit");
    if !args.no_daemon {
        warm_quietly(config, &state);
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        let label = if state.read_only { "plan" } else { "wisp" };
        let Some(message) = read_message(&mut lines, label)? else {
            notedln!();
            return Ok(());
        };
        let message = message.trim();
        if message.is_empty() {
            continue;
        }
        if message.starts_with('/') {
            match handle_command(message, &mut state) {
                CommandOutcome::Exit => return Ok(()),
                CommandOutcome::Message(text) => notedln!("{text}"),
                CommandOutcome::Undo => {
                    if let Err(e) =
                        super::undo::cmd_undo(config, state.session.clone(), false, false, out)
                    {
                        notedln!("{e}");
                    }
                }
            }
            if !args.no_daemon {
                // A fresh chat, plan mode or another model: make sure that prefix is cached.
                warm_quietly(config, &state);
            }
            continue;
        }
        run_turn(
            config, &effective, &args, &mut state, message, &interrupt, out,
        );
    }
}

/// Warm main's prompt cache for this chat in the background, so the next reply starts fast.
///
/// Best effort: on failure the next reply just prefills the prompt itself, so the error is not
/// shown in the chat.
fn warm_quietly(config: &WispConfig, state: &ChatState) {
    if let Err(e) = super::warm::request_warm(config, true, state.read_only, state.roles.clone()) {
        tracing::debug!(error = %e, "warm-up request failed");
    }
}

/// Read one message: a line, joined with the next while it ends in `\`. `None` at EOF.
fn read_message(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    label: &str,
) -> Result<Option<String>> {
    let mut message = String::new();
    loop {
        if message.is_empty() {
            noted!("{label}> ");
        } else {
            noted!("...> ");
        }
        io::stderr().flush()?;
        let Some(line) = lines.next() else {
            return Ok((!message.is_empty()).then_some(message));
        };
        let line = line?;
        match line.strip_suffix('\\') {
            Some(head) => {
                message.push_str(head);
                message.push('\n');
            }
            None => {
                message.push_str(&line);
                return Ok(Some(message));
            }
        }
    }
}

/// Send one message as a `run` continuing the chat, streaming the reply.
fn run_turn(
    config: &WispConfig,
    effective: &WispConfig,
    args: &ChatArgs,
    state: &mut ChatState,
    message: &str,
    interrupt: &Interrupt,
    out: &CliOutput,
) {
    let req = state.turn_request(config, message, args.max_steps, can_prompt());

    let mut stream = StreamOutput::detect();
    let mut started: Option<String> = None;
    let mut on_event = |ev: AgentEvent| -> Result<Option<RpcMethod>> {
        if let AgentEvent::SessionStarted { session_id, .. } = &ev {
            started = Some(session_id.clone());
        }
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
                Answer::Interrupted => {
                    interrupt.fire();
                    bail!("interrupted");
                }
            };
            return Ok(Some(RpcMethod::ApprovalReply {
                approval_id: approval_id.clone(),
                decision,
            }));
        }
        stream.render(&ev, out).map(|()| None)
    };

    let result = if args.no_daemon {
        // In-process runs can't be interrupted separately: Ctrl-C quits the chat.
        execute_streaming_rpc(config, &req, true, &mut on_event)
    } else {
        stream_interruptibly(config, &req, interrupt, &mut on_event)
    };
    let interrupted = interrupt.disarm();
    if let Err(e) = stream.end_line() {
        notedln!("{e}");
    }
    state.finish_turn(started, &result);
    match result {
        Ok(_) => {}
        Err(_) if interrupted => notedln!("interrupted; the chat continues from what was said"),
        Err(e) => notedln!("error: {}", explain_backend_error(effective, e)),
    }
}

fn stream_interruptibly(
    config: &WispConfig,
    req: &RpcRequest,
    interrupt: &Interrupt,
    on_event: &mut impl FnMut(AgentEvent) -> Result<Option<RpcMethod>>,
) -> Result<RpcPayload> {
    let mut first = true;
    let arm = |stream: &StdUnixStream| -> Result<()> {
        if !std::mem::take(&mut first) && interrupt.fired.load(Ordering::SeqCst) {
            bail!("interrupted");
        }
        interrupt.arm(stream.try_clone()?);
        Ok(())
    };
    call_daemon(config, req, arm, on_event)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_switch_compacts_only_an_existing_chat() {
        let mut state = ChatState::default();
        handle_command("/model qwen-7b", &mut state);
        assert_eq!(state.roles.get("main").map(String::as_str), Some("qwen-7b"));
        assert!(!state.compact_next, "nothing to compact yet");

        state.session = Some("s1".to_string());
        handle_command("/model assistant = big", &mut state);
        assert_eq!(
            state.roles.get("assistant").map(String::as_str),
            Some("big")
        );
        assert!(state.compact_next);
    }

    #[test]
    fn commands_update_state() {
        let mut state = ChatState {
            session: Some("s1".to_string()),
            compact_next: true,
            ..ChatState::default()
        };
        assert_eq!(
            handle_command("/new", &mut state),
            CommandOutcome::Message("started a fresh chat".to_string())
        );
        assert_eq!(state.session, None);
        assert!(!state.compact_next);
        handle_command("/assistant worker", &mut state);
        assert_eq!(state.assistant, Some(WorksAs::Worker));
        assert_eq!(handle_command("/exit", &mut state), CommandOutcome::Exit);
        assert_eq!(handle_command("/undo", &mut state), CommandOutcome::Undo);
        assert!(
            matches!(handle_command("/nope", &mut state), CommandOutcome::Message(m) if m.contains("unknown"))
        );
    }

    #[test]
    fn firing_stops_only_the_reply_in_flight() -> Result<()> {
        use std::io::Read;
        let (ours, mut daemon) = StdUnixStream::pair()?;
        let interrupt = Interrupt::default();
        interrupt.arm(ours);
        interrupt.fire();
        assert_eq!(daemon.read(&mut [0; 1])?, 0, "the daemon sees the end");
        assert!(interrupt.disarm());
        Ok(())
    }

    #[test]
    fn backslash_continues_a_message() -> Result<()> {
        let mut input = vec![
            Ok("fix the bug \\".to_string()),
            Ok("in parse()".to_string()),
        ]
        .into_iter();
        assert_eq!(
            read_message(&mut input, "wisp")?,
            Some("fix the bug \nin parse()".to_string())
        );
        assert_eq!(read_message(&mut input, "wisp")?, None);
        Ok(())
    }
}
