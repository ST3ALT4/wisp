//! Terminal approvals over the RPC connection: the agent asks, the CLI answers.
//!
//! [`RpcApprover`] emits [`AgentEvent::ApprovalRequested`] on the session's event channel and
//! waits for the matching [`RpcMethod::ApprovalReply`](wisp_proto::RpcMethod::ApprovalReply),
//! which the connection's stream loop routes back through [`PendingApprovals::resolve`].

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;
use wisp_proto::{AgentEvent, ApprovalDecision};

use super::client::Happened;
use super::runs::ActiveRuns;
use crate::tools::approval::Approver;

/// Approvals waiting for the client's reply on one connection.
#[derive(Debug, Clone, Default)]
pub struct PendingApprovals {
    waiting: Arc<Mutex<HashMap<String, oneshot::Sender<ApprovalDecision>>>>,
}

impl PendingApprovals {
    fn register(&self, approval_id: &str) -> Option<oneshot::Receiver<ApprovalDecision>> {
        let (tx, rx) = oneshot::channel();
        self.waiting
            .lock()
            .ok()?
            .insert(approval_id.to_string(), tx);
        Some(rx)
    }

    /// Deliver the client's answer; returns `false` when nothing was waiting for that id.
    pub fn resolve(&self, approval_id: &str, decision: ApprovalDecision) -> bool {
        let Some(tx) = self
            .waiting
            .lock()
            .ok()
            .and_then(|mut w| w.remove(approval_id))
        else {
            return false;
        };
        tx.send(decision).is_ok()
    }
}

/// [`Approver`] that asks the RPC client (the `wisp` CLI) and remembers "always" answers for
/// the rest of the session, per kind.
pub struct RpcApprover {
    session_id: String,
    events: mpsc::Sender<Happened>,
    pending: PendingApprovals,
    runs: ActiveRuns,
    always: Mutex<HashSet<String>>,
}

impl RpcApprover {
    /// Create an approver that sends requests on `events` and waits on `pending`.
    /// `runs` learns when this session waits for its user.
    #[must_use]
    pub(super) fn new(
        session_id: impl Into<String>,
        events: mpsc::Sender<Happened>,
        pending: PendingApprovals,
        runs: ActiveRuns,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            events,
            pending,
            runs,
            always: Mutex::new(HashSet::new()),
        }
    }
}

#[async_trait]
impl Approver for RpcApprover {
    async fn approve(&self, kind: &str, summary: &str, detail: &str) -> bool {
        if self.always.lock().is_ok_and(|a| a.contains(kind)) {
            return true;
        }
        let approval_id = Uuid::new_v4().to_string();
        let Some(rx) = self.pending.register(&approval_id) else {
            return false;
        };
        let ev = AgentEvent::ApprovalRequested {
            session_id: self.session_id.clone(),
            approval_id,
            kind: kind.to_string(),
            summary: summary.to_string(),
            detail: detail.to_string(),
        };
        // A model switch must not wait for the user of this run.
        let _waiting = self.runs.wait_for_approval(&self.session_id);
        if self.events.send(Happened::Event(ev)).await.is_err() {
            return false;
        }
        // No timeout: the user may take their time. If the client disconnects, the run is
        // dropped together with this future.
        match rx.await {
            Ok(ApprovalDecision::Allow) => true,
            Ok(ApprovalDecision::AllowAlways) => {
                if let Ok(mut a) = self.always.lock() {
                    a.insert(kind.to_string());
                }
                true
            }
            Ok(ApprovalDecision::Deny) | Err(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reply_resolves_request_and_always_sticks() -> Result<(), Box<dyn std::error::Error>> {
        let (tx, mut rx) = mpsc::channel(8);
        let pending = PendingApprovals::default();
        let approver = Arc::new(RpcApprover::new(
            "s",
            tx,
            pending.clone(),
            ActiveRuns::default(),
        ));

        let a = Arc::clone(&approver);
        let first = tokio::spawn(async move { a.approve("edit", "a.rs", "diff").await });
        let Some(Happened::Event(AgentEvent::ApprovalRequested { approval_id, .. })) =
            rx.recv().await
        else {
            return Err("expected an approval request".into());
        };
        assert!(pending.resolve(&approval_id, ApprovalDecision::Deny));
        assert!(!first.await?);

        let a = Arc::clone(&approver);
        let second = tokio::spawn(async move { a.approve("edit", "a.rs", "diff").await });
        let Some(Happened::Event(AgentEvent::ApprovalRequested { approval_id, .. })) =
            rx.recv().await
        else {
            return Err("expected an approval request".into());
        };
        assert!(pending.resolve(&approval_id, ApprovalDecision::AllowAlways));
        assert!(second.await?);

        // "always" for edits: no further prompt for edits, but shell still asks.
        assert!(approver.approve("edit", "b.rs", "diff").await);
        assert!(rx.try_recv().is_err());
        assert!(!pending.resolve("unknown", ApprovalDecision::Allow));
        Ok(())
    }
}
