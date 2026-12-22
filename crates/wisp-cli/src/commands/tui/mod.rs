//! `wisp -t`: the full-screen terminal UI.
//!
//! It drives the same chat as `wisp chat` (state, `/commands`, daemon runs). The UI thread owns
//! the screen; each reply runs on a worker thread that forwards events over a bounded channel.

mod app;
mod text;

use std::io::{self, IsTerminal};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyEventKind,
};
use ratatui::crossterm::execute;
use wisp_core::config::WispConfig;
use wisp_core::daemon::call_unix_stream_sync_replying;
use wisp_core::error::CoreError;
use wisp_proto::{AgentEvent, ApprovalDecision, RpcMethod, RpcPayload, RpcRequest};

use self::app::{Action, App};
use super::chat::{ChatState, CommandOutcome, handle_command};
use super::undo::undo_session;
use crate::cli::TuiArgs;
use crate::client::{connect_or_spawn_sync, explain_backend_error, require_user_config};
use crate::output::{CliOutput, Renderable};
use crate::ui::{CliColorMode, UiContext};

/// How long to wait for a key before looking for new events.
const TICK: Duration = Duration::from_millis(40);

/// What a reply's worker thread tells the UI.
enum WorkerMsg {
    /// The connection, so the UI can stop the reply.
    Connected(UnixStream),
    Event(AgentEvent),
    Done {
        started: Option<String>,
        result: Result<RpcPayload>,
    },
}

/// The reply in flight.
struct Turn {
    events: Receiver<WorkerMsg>,
    /// Dropping this denies a pending approval.
    decisions: SyncSender<ApprovalDecision>,
    stream: Option<UnixStream>,
    interrupted: bool,
}

impl Turn {
    fn start(config: &WispConfig, req: RpcRequest) -> Self {
        let (event_tx, events) = sync_channel(256);
        let (decisions, decision_rx) = sync_channel(1);
        let config = config.clone();
        std::thread::spawn(move || run_turn(&config, &req, &event_tx, &decision_rx));
        Self {
            events,
            decisions,
            stream: None,
            interrupted: false,
        }
    }

    fn interrupt(&mut self) {
        self.interrupted = true;
        if let Some(stream) = &self.stream {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

fn run_turn(
    config: &WispConfig,
    req: &RpcRequest,
    events: &SyncSender<WorkerMsg>,
    decisions: &Receiver<ApprovalDecision>,
) {
    let mut started = None;
    let closed = || CoreError::Internal("terminal UI closed".to_string());
    let result = connect_or_spawn_sync(config).and_then(|stream| {
        events
            .send(WorkerMsg::Connected(stream.try_clone()?))
            .map_err(|_| closed())?;
        call_unix_stream_sync_replying(stream, req, |ev| {
            if let AgentEvent::SessionStarted { session_id, .. } = &ev {
                started = Some(session_id.clone());
            }
            let approval = match &ev {
                AgentEvent::ApprovalRequested { approval_id, .. } => Some(approval_id.clone()),
                _ => None,
            };
            events.send(WorkerMsg::Event(ev)).map_err(|_| closed())?;
            // An unanswered request must never turn into an allowed action.
            Ok(approval.map(|approval_id| RpcMethod::ApprovalReply {
                approval_id,
                decision: decisions.recv().unwrap_or(ApprovalDecision::Deny),
            }))
        })
        .map_err(anyhow::Error::from)
    });
    let _ = events.send(WorkerMsg::Done { started, result });
}

/// Fail early, before any setup, when there is no terminal to draw on.
pub(crate) fn require_terminal(out: &CliOutput) -> Result<()> {
    if out.as_json {
        bail!("wisp -t is interactive; use `wisp --json run` for machine output");
    }
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        bail!("wisp -t needs a terminal; use `wisp run` for scripts and pipes");
    }
    Ok(())
}

pub(crate) fn cmd_tui(config: &WispConfig, args: TuiArgs) -> Result<()> {
    let effective = require_user_config(config)?;
    // Start the daemon now: its messages and errors belong on the normal screen.
    drop(connect_or_spawn_sync(config)?);
    let state = ChatState {
        session: args.continue_session.clone(),
        read_only: args.plan,
        ..ChatState::default()
    };
    let mut screen = Screen::enter()?;
    Session {
        config,
        effective: &effective,
        args: &args,
        state,
        app: App::new(effective.role_keys.main.clone()),
        turn: None,
    }
    .run(&mut screen.terminal)
}

/// The alternate screen; dropping it restores the terminal on every way out. Panics are covered
/// by the hook `ratatui::try_init` installs.
struct Screen {
    terminal: DefaultTerminal,
}

impl Screen {
    fn enter() -> Result<Self> {
        let terminal = match ratatui::try_init() {
            Ok(terminal) => terminal,
            Err(err) => {
                ratatui::restore();
                return Err(err).context("cannot open the terminal UI");
            }
        };
        let screen = Self { terminal };
        // Pasted text arrives as one event, so its newlines don't send the message.
        execute!(io::stdout(), EnableBracketedPaste)?;
        Ok(screen)
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), DisableBracketedPaste);
        ratatui::restore();
    }
}

struct Session<'a> {
    config: &'a WispConfig,
    effective: &'a WispConfig,
    args: &'a TuiArgs,
    state: ChatState,
    app: App,
    turn: Option<Turn>,
}

impl Session<'_> {
    fn run(mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        let mut dirty = true;
        loop {
            dirty |= self.drain_events();
            if dirty {
                self.app.plan_mode = self.state.read_only;
                terminal.draw(|frame| self.app.render(frame))?;
            }
            dirty = false;
            if !event::poll(TICK)? {
                continue;
            }
            dirty = true;
            let action = match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    self.app.on_key(key, Instant::now())
                }
                Event::Paste(text) => {
                    self.app.on_paste(&text);
                    Action::None
                }
                _ => Action::None,
            };
            match action {
                Action::None => {}
                Action::Quit => return Ok(()),
                Action::Interrupt => {
                    if let Some(turn) = &mut self.turn {
                        turn.interrupt();
                        let _ = turn.decisions.try_send(ApprovalDecision::Deny);
                    }
                }
                Action::Decide(decision) => {
                    if let Some(turn) = &self.turn {
                        let _ = turn.decisions.try_send(decision);
                    }
                }
                Action::Send(message) => {
                    if self.submit(&message) {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// Run a `/command` or send a message. Returns `true` when the user asked to quit.
    fn submit(&mut self, message: &str) -> bool {
        if message.starts_with('/') {
            match handle_command(message, &mut self.state) {
                CommandOutcome::Exit => return true,
                CommandOutcome::Message(text) => self.app.info(&text),
                CommandOutcome::Undo => {
                    match undo_session(self.config, self.state.session.clone(), false, false) {
                        Ok(view) => {
                            let ui = UiContext::detect(CliColorMode::Never);
                            self.app.info(&view.render_human(&ui));
                        }
                        Err(err) => self.app.error(&err.to_string()),
                    }
                }
            }
            return false;
        }
        let req = self.state.turn_request(
            self.config,
            message,
            self.args.auto_approve,
            self.args.max_steps,
            !self.args.auto_approve,
        );
        self.app.begin_turn(message);
        self.turn = Some(Turn::start(self.config, req));
        false
    }

    /// Apply everything the worker has sent so far; `true` if the screen changed.
    fn drain_events(&mut self) -> bool {
        let mut changed = false;
        while let Some(turn) = &mut self.turn {
            let msg = match turn.events.try_recv() {
                Ok(msg) => msg,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => WorkerMsg::Done {
                    started: None,
                    result: Err(anyhow::anyhow!("the reply stopped unexpectedly")),
                },
            };
            changed = true;
            match msg {
                WorkerMsg::Connected(stream) => {
                    turn.stream = Some(stream);
                    if turn.interrupted {
                        turn.interrupt();
                    }
                }
                WorkerMsg::Event(ev) => self.app.on_event(&ev, Instant::now()),
                WorkerMsg::Done { started, result } => {
                    let interrupted = turn.interrupted;
                    self.turn = None;
                    self.state.finish_turn(started, &result);
                    self.app.end_turn();
                    match result {
                        Ok(_) => {}
                        Err(_) if interrupted => self
                            .app
                            .info("interrupted; the chat continues from what was said"),
                        Err(err) => self
                            .app
                            .error(&explain_backend_error(self.effective, err).to_string()),
                    }
                }
            }
        }
        changed
    }
}
