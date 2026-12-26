//! Saves a session while it runs, so a stopped or crashed daemon loses at most the step it was in.

use tokio::sync::{mpsc, oneshot};
use wisp_proto::{AgentEvent, SessionSummary};

use crate::store::{ChatTurn, EventStore};

/// Writes waiting for the disk.
const QUEUE: usize = 1024;

enum Write {
    Start(Box<SessionSummary>, String),
    Event(AgentEvent),
    Chat(Vec<ChatTurn>),
    /// Answered once everything before it is written.
    Flush(oneshot::Sender<()>),
}

/// The log and chat of one session. A thread of its own does the writing: the runtime may have
/// a single thread, which a slow disk must not stop. The runtime waits for that thread when it
/// shuts down, so what was recorded is written.
pub(super) struct Transcript {
    session_id: String,
    writes: mpsc::Sender<Write>,
    problems: mpsc::Receiver<String>,
    /// Streamed text not in the log yet: it becomes one record when something else happens.
    reasoning: String,
    text: String,
    /// The chat as last saved (`None` = this session keeps none).
    chat: Option<Vec<ChatTurn>>,
    /// Answer text that is not part of `chat`.
    unsaved_answer: String,
    closed: bool,
}

impl Transcript {
    /// Start the files of a session. `chat` is what `--continue` finds from now on.
    pub(super) fn start(
        store: EventStore,
        summary: SessionSummary,
        prompt: &str,
        chat: Option<Vec<ChatTurn>>,
    ) -> Self {
        let (writes, queue) = mpsc::channel(QUEUE);
        let (problem, problems) = mpsc::channel(1);
        let session_id = summary.id.clone();
        let id = session_id.clone();
        tokio::task::spawn_blocking(move || write_all(&store, &id, queue, &problem));
        let mut this = Self {
            session_id,
            writes,
            problems,
            reasoning: String::new(),
            text: String::new(),
            chat: None,
            unsaved_answer: String::new(),
            closed: false,
        };
        this.queue(Write::Start(Box::new(summary), prompt.to_string()));
        if let Some(chat) = chat {
            this.save_chat(chat);
        }
        this
    }

    pub(super) fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Record `event`, in the order it happened.
    pub(super) fn record(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::TokenDelta { text, .. } => {
                self.text.push_str(text);
                self.unsaved_answer.push_str(text);
            }
            AgentEvent::ReasoningDelta { text, .. } => {
                if !self.text.is_empty() {
                    self.record_text();
                }
                self.reasoning.push_str(text);
            }
            other => {
                if matches!(other, AgentEvent::ToolCallObserved { .. }) {
                    self.unsaved_answer.clear();
                }
                self.record_text();
                self.queue(Write::Event(other.clone()));
            }
        }
    }

    fn record_text(&mut self) {
        let reasoning = std::mem::take(&mut self.reasoning);
        if !reasoning.is_empty() {
            self.queue(Write::Event(AgentEvent::ReasoningDelta {
                session_id: self.session_id.clone(),
                text: reasoning,
            }));
        }
        let text = std::mem::take(&mut self.text);
        if !text.is_empty() {
            self.queue(Write::Event(AgentEvent::TokenDelta {
                session_id: self.session_id.clone(),
                text,
            }));
        }
    }

    /// Save the chat as it stands after a step.
    pub(super) fn save_chat(&mut self, chat: Vec<ChatTurn>) {
        self.unsaved_answer.clear();
        self.queue(Write::Chat(chat.clone()));
        self.chat = Some(chat);
    }

    /// The session ended early: note why, and keep the part of the answer that was streamed.
    pub(super) fn interrupted(&mut self, why: &str) {
        self.closed = true;
        self.record(&AgentEvent::Notice {
            session_id: self.session_id.clone(),
            text: format!("run interrupted: {why}"),
        });
        let partial = std::mem::take(&mut self.unsaved_answer);
        if !partial.trim().is_empty()
            && let Some(mut chat) = self.chat.take()
        {
            chat.push(ChatTurn {
                role: "assistant".to_string(),
                content: format!("{}\n[interrupted]", partial.trim()),
                ..ChatTurn::default()
            });
            self.save_chat(chat);
        }
    }

    /// Nothing more comes: wait until everything recorded is written.
    pub(super) async fn finish(&mut self) {
        self.closed = true;
        self.record_text();
        let (done, written) = oneshot::channel();
        if self.writes.send(Write::Flush(done)).await.is_ok() {
            // An error means the writer went away with the runtime.
            let _ = written.await;
        }
    }

    /// Why the session cannot be saved; told once.
    pub(super) async fn problem(&mut self) -> Option<String> {
        self.problems.recv().await
    }

    /// Like [`Self::problem`], without waiting for one.
    pub(super) fn try_problem(&mut self) -> Option<String> {
        self.problems.try_recv().ok()
    }

    fn queue(&mut self, write: Write) {
        if self.writes.try_send(write).is_err() {
            tracing::warn!(session = %self.session_id, "the disk is too slow: part of the transcript is lost");
        }
    }
}

impl Drop for Transcript {
    fn drop(&mut self) {
        if !self.closed {
            self.interrupted("wisp stopped or the request failed");
        }
    }
}

fn write_all(
    store: &EventStore,
    session_id: &str,
    mut queue: mpsc::Receiver<Write>,
    problem: &mpsc::Sender<String>,
) {
    let mut told = false;
    while let Some(first) = queue.blocking_recv() {
        // Take what has gathered in one go. Only the newest chat counts.
        let (mut events, mut chat, mut flushed) = (Vec::new(), None, Vec::new());
        let mut started = Ok(());
        let mut next = Some(first);
        while let Some(write) = next {
            match write {
                Write::Start(summary, prompt) => started = store.create_session(&summary, &prompt),
                Write::Event(event) => events.push(event),
                Write::Chat(turns) => chat = Some(turns),
                Write::Flush(done) => flushed.push(done),
            }
            next = queue.try_recv().ok();
        }
        let logged = store.append_events(session_id, &events);
        let saved = chat.map_or(Ok(()), |turns| store.save_chat(session_id, &turns));
        if let Err(e) = started.and(logged).and(saved) {
            tracing::warn!(error = %e, session = %session_id, "could not save the session");
            if !std::mem::replace(&mut told, true) {
                // The session may be over already.
                let _ = problem.try_send(format!("this session is not saved: {e}"));
            }
        }
        for done in flushed {
            // The session may have stopped waiting.
            let _ = done.send(());
        }
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn summary() -> SessionSummary {
        SessionSummary {
            id: "s1".to_string(),
            cwd: "/ws".to_string(),
            role: "main".to_string(),
            model: "m".to_string(),
            title: "t".to_string(),
            created_at: 1,
        }
    }

    fn turn(role: &str, content: &str) -> ChatTurn {
        ChatTurn {
            role: role.to_string(),
            content: content.to_string(),
            ..ChatTurn::default()
        }
    }

    fn text(t: &str) -> AgentEvent {
        AgentEvent::TokenDelta {
            session_id: "s1".to_string(),
            text: t.to_string(),
        }
    }

    #[test]
    fn a_dropped_session_is_saved_when_the_runtime_ends() -> TestResult {
        let dir = TempDir::new()?;
        let store = EventStore::open(dir.path())?;
        let rt = tokio::runtime::Builder::new_current_thread().build()?;
        let (started, wait) = oneshot::channel();
        let writer = store.clone();
        rt.spawn(async move {
            let chat = vec![turn("user", "go")];
            let mut t = Transcript::start(writer, summary(), "go", Some(chat));
            for ev in [text("half an "), text("answer")] {
                t.record(&ev);
            }
            let _ = started.send(());
            std::future::pending::<()>().await;
            drop(t);
        });
        rt.block_on(wait)?;
        drop(rt);

        let store = EventStore::open(dir.path())?;
        let lines = store.load_session_lines("s1")?;
        let answers = lines.iter().filter(|l| l.contains("half an answer"));
        assert_eq!(answers.count(), 1, "{lines:?}");
        assert_eq!(
            store.load_chat("s1")?,
            [
                turn("user", "go"),
                turn("assistant", "half an answer\n[interrupted]")
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_store_that_cannot_write_is_reported_once() -> TestResult {
        let dir = TempDir::new()?;
        let root = dir.path().join("sessions");
        let store = EventStore::open(&root)?;
        std::fs::remove_dir_all(&root)?;
        let mut t = Transcript::start(store, summary(), "go", None);
        t.finish().await;
        t.record(&text("more"));
        t.finish().await;
        assert!(
            t.try_problem()
                .is_some_and(|p| p.starts_with("this session is not saved"))
        );
        assert_eq!(t.try_problem(), None);
        Ok(())
    }
}
