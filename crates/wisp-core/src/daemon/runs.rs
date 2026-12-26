//! The runs that use the loaded models, and which of them wait for their user.

use std::collections::BTreeMap;
use std::sync::Arc;

use tokio::sync::{mpsc, watch};
use wisp_proto::AgentEvent;

use super::client::Happened;

#[derive(Debug, Clone)]
pub(super) struct Run {
    title: String,
    /// Approvals it waits for.
    approvals: u32,
}

type Runs = BTreeMap<String, Run>;

/// Runs in progress, by session id. Clones share them.
#[derive(Debug, Clone)]
pub(super) struct ActiveRuns(Arc<watch::Sender<Runs>>);

impl Default for ActiveRuns {
    fn default() -> Self {
        Self(Arc::new(watch::Sender::new(Runs::new())))
    }
}

/// A run in progress, or an approval it waits for; over when dropped.
pub(super) struct Entry {
    runs: ActiveRuns,
    session_id: String,
    approval: bool,
}

impl Drop for Entry {
    fn drop(&mut self) {
        self.runs.0.send_modify(|runs| {
            if !self.approval {
                runs.remove(&self.session_id);
            } else if let Some(run) = runs.get_mut(&self.session_id) {
                run.approvals = run.approvals.saturating_sub(1);
            }
        });
    }
}

impl ActiveRuns {
    /// Note a run that holds the models it uses.
    pub(super) fn start(&self, session_id: &str, title: &str) -> Entry {
        let run = Run {
            title: title.to_string(),
            approvals: 0,
        };
        self.0.send_modify(|runs| {
            runs.insert(session_id.to_string(), run);
        });
        self.entry(session_id, false)
    }

    /// Note that a run waits for its user.
    pub(super) fn wait_for_approval(&self, session_id: &str) -> Entry {
        self.0.send_modify(|runs| {
            if let Some(run) = runs.get_mut(session_id) {
                run.approvals += 1;
            }
        });
        self.entry(session_id, true)
    }

    fn entry(&self, session_id: &str, approval: bool) -> Entry {
        Entry {
            runs: self.clone(),
            session_id: session_id.to_string(),
            approval,
        }
    }

    /// Told about every change.
    pub(super) fn watch(&self) -> watch::Receiver<Runs> {
        self.0.subscribe()
    }

    /// The runs in progress, in words.
    pub(super) fn names(&self) -> Option<String> {
        let runs = self.0.borrow();
        let (id, run) = runs.first_key_value()?;
        Some(match runs.len() - 1 {
            0 => name(id, run),
            more => format!("{} and {more} more", name(id, run)),
        })
    }

    /// A run that waits for its user, in words.
    pub(super) fn awaiting_approval(&self) -> Option<String> {
        let runs = self.0.borrow();
        let (id, run) = runs.iter().find(|(_, run)| run.approvals > 0)?;
        Some(name(id, run))
    }
}

fn name(id: &str, run: &Run) -> String {
    format!("run {id} (\"{}\")", run.title)
}

/// Tells the client of a request what the request is waiting for.
pub(super) struct Notes {
    pub(super) session_id: String,
    pub(super) events: mpsc::Sender<Happened>,
}

impl Notes {
    pub(super) fn say(&self, text: String) {
        let notice = AgentEvent::Notice {
            session_id: self.session_id.clone(),
            text,
        };
        // Only informs: a full or closed channel must not fail the request.
        let _ = self.events.try_send(Happened::Event(notice));
    }
}
