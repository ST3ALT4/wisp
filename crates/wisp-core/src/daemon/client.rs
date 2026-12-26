//! A running session's connection to its client.

use std::task::Poll;

use futures_util::StreamExt;
use tokio::sync::mpsc;
use tokio_util::codec::LinesCodecError;
use wisp_proto::{AgentEvent, RpcMethod, RpcRequest, RpcResponse};

use super::approval::PendingApprovals;
use super::life::Life;
use super::outbox::{Connection, Outbox, client_gone};
use super::transcript::Transcript;
use crate::error::CoreError;
use crate::store::ChatTurn;

/// What a session reports while it works.
#[derive(Debug)]
pub(super) enum Happened {
    /// An event for the client and the log.
    Event(AgentEvent),
    /// A step is done; the chat so far.
    Step(Vec<ChatTurn>),
}

/// One request's side of the connection.
pub(super) struct Client<'a> {
    connection: &'a mut Connection,
    pub(super) out: Outbox,
}

/// Makes the error that ends a session early.
type EndedBy = fn() -> CoreError;

/// What [`Client::attend`] looks after besides the work itself.
#[derive(Default)]
pub(super) struct Attending<'a> {
    pub(super) transcript: Option<&'a mut Transcript>,
    pub(super) approvals: Option<&'a PendingApprovals>,
    /// Give up with this error when the daemon stops.
    pub(super) until_stop: Option<(&'a Life, EndedBy)>,
}

impl<'a> Client<'a> {
    pub(super) fn new(connection: &'a mut Connection, req_id: &str) -> Self {
        Self {
            connection,
            out: Outbox::new(req_id),
        }
    }

    /// Run `work` while passing on what it reports in `events` and reading the client's
    /// answers. The client never holds the work up, and the work ends when the client leaves.
    pub(super) async fn attend<T>(
        &mut self,
        mut events: mpsc::Receiver<Happened>,
        with: Attending<'_>,
        work: impl Future<Output = Result<T, CoreError>>,
    ) -> Result<T, CoreError> {
        let Attending {
            mut transcript,
            approvals,
            until_stop,
        } = with;
        let stop = async {
            match until_stop {
                Some((life, why)) => {
                    life.stopping().await;
                    why()
                }
                None => std::future::pending().await,
            }
        };
        tokio::pin!(work, stop);
        // Once every sender is gone `recv()` is instantly `None`; keep selecting on it and the
        // biased loop would spin forever without polling `work` again.
        let mut open = true;
        loop {
            let (connection, out) = (&mut *self.connection, &mut self.out);
            let problem = async {
                match transcript.as_deref_mut() {
                    Some(t) => t.problem().await.map(|p| (t.session_id().to_string(), p)),
                    None => None,
                }
            };
            tokio::select! {
                biased;
                happened = events.recv(), if open => match happened {
                    Some(happened) => self.pass_on(happened, transcript.as_deref_mut())?,
                    None => open = false,
                },
                // The client answers approvals on this connection, and its EOF means the user
                // quit (Ctrl-C): stop instead of generating for nobody.
                line = std::future::poll_fn(|cx| {
                    if let Poll::Ready(Err(e)) = out.poll_write(cx, connection) {
                        return Poll::Ready(Err(e));
                    }
                    connection.poll_next_unpin(cx).map(Ok)
                }) => self.answer(line?, approvals)?,
                Some((session_id, text)) = problem => {
                    self.out.push_event(AgentEvent::Notice { session_id, text })?;
                }
                why = &mut stop => return Err(why),
                res = &mut work => {
                    while let Ok(happened) = events.try_recv() {
                        self.pass_on(happened, transcript.as_deref_mut())?;
                    }
                    return res;
                }
            }
        }
    }

    fn pass_on(
        &mut self,
        happened: Happened,
        transcript: Option<&mut Transcript>,
    ) -> Result<(), CoreError> {
        match (happened, transcript) {
            (Happened::Event(event), Some(t)) => self.tell(t, event),
            (Happened::Event(event), None) => self.out.push_event(event),
            (Happened::Step(chat), Some(t)) => {
                t.save_chat(chat);
                Ok(())
            }
            (Happened::Step(_), None) => Ok(()),
        }
    }

    /// Record `event` and queue it for the client.
    pub(super) fn tell(
        &mut self,
        transcript: &mut Transcript,
        event: AgentEvent,
    ) -> Result<(), CoreError> {
        transcript.record(&event);
        self.out.push_event(event)
    }

    fn answer(
        &mut self,
        line: Option<Result<String, LinesCodecError>>,
        approvals: Option<&PendingApprovals>,
    ) -> Result<(), CoreError> {
        let Some(Ok(line)) = line else {
            return Err(client_gone("client disconnected during the run"));
        };
        let Ok(req) = serde_json::from_str::<RpcRequest>(&line) else {
            return Ok(());
        };
        if let (
            RpcMethod::ApprovalReply {
                approval_id,
                decision,
            },
            Some(pending),
        ) = (&req.call, approvals)
        {
            pending.resolve(approval_id, *decision);
            return Ok(());
        }
        let err =
            CoreError::Config("this connection is busy with a run; open another one".to_string());
        self.out.push_frame(&RpcResponse::Error {
            id: req.id,
            code: err.code().to_string(),
            message: err.to_string(),
        })
    }

    /// Write what is left. The session must hold nothing others wait for by now. Can be called
    /// again after it was given up.
    pub(super) async fn finish(&mut self) -> Result<(), CoreError> {
        self.out.finish(self.connection).await
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::net::UnixStream;
    use tokio_util::codec::{Framed, LinesCodec};

    use super::super::outbox::is_client_gone;
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn work_completes_after_event_senders_drop_early()
    -> Result<(), Box<dyn std::error::Error>> {
        let (a, _b) = UnixStream::pair()?;
        let mut connection = Framed::new(a, LinesCodec::new());
        let (tx, rx) = mpsc::channel(4);
        let work = async move {
            drop(tx);
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok::<u32, CoreError>(7)
        };
        let mut client = Client::new(&mut connection, "r");
        let out = tokio::time::timeout(
            Duration::from_secs(2),
            client.attend(rx, Attending::default(), work),
        )
        .await??;
        assert_eq!(out, 7);
        Ok(())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_client_that_does_not_read_does_not_hold_up_the_work()
    -> Result<(), Box<dyn std::error::Error>> {
        const CHUNKS: usize = 2048;
        let (a, far) = UnixStream::pair()?;
        let mut connection = Framed::new(a, LinesCodec::new());
        let (tx, rx) = mpsc::channel(4);
        let work = async move {
            for _ in 0..CHUNKS {
                let event = AgentEvent::TokenDelta {
                    session_id: "s".to_string(),
                    text: "x".repeat(1024),
                };
                tx.send(Happened::Event(event))
                    .await
                    .map_err(|e| CoreError::Internal(e.to_string()))?;
            }
            Ok(())
        };
        let mut client = Client::new(&mut connection, "r");
        tokio::time::timeout(
            Duration::from_secs(10),
            client.attend(rx, Attending::default(), work),
        )
        .await??;

        // Nothing is lost once it reads again.
        let reader = tokio::spawn(async move {
            let mut far = Framed::new(far, LinesCodec::new());
            let mut got = 0;
            while let Some(Ok(line)) = far.next().await {
                if let Ok(RpcResponse::Event {
                    event: AgentEvent::TokenDelta { text, .. },
                    ..
                }) = serde_json::from_str(&line)
                {
                    got += text.len();
                }
            }
            got
        });
        client.finish().await?;
        drop(connection);
        assert_eq!(reader.await?, CHUNKS * 1024);
        Ok(())
    }

    #[tokio::test]
    async fn work_ends_when_the_client_leaves() -> Result<(), Box<dyn std::error::Error>> {
        let (a, far) = UnixStream::pair()?;
        let mut connection = Framed::new(a, LinesCodec::new());
        let (_tx, rx) = mpsc::channel(4);
        drop(far);
        let mut client = Client::new(&mut connection, "r");
        let work = std::future::pending::<Result<(), CoreError>>();
        let ended = tokio::time::timeout(
            Duration::from_secs(2),
            client.attend(rx, Attending::default(), work),
        )
        .await?;
        assert!(ended.is_err_and(|e| is_client_gone(&e)));
        Ok(())
    }
}
