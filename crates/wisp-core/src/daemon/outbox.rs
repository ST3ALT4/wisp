//! Frames waiting for a client that may read slowly, or not at all.
//!
//! A session must not wait for its client: it holds hardware others need. So its events are
//! queued here and written whenever the socket takes them.

use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use futures_util::Sink;
use tokio::net::UnixStream;
use tokio_util::codec::{Framed, LinesCodec, LinesCodecError};
use wisp_proto::{AgentEvent, MAX_RPC_LINE_BYTES, RpcPayload, RpcResponse};

use crate::error::CoreError;

/// Most bytes queued for one client.
const MAX_BACKLOG_BYTES: usize = 4 * MAX_RPC_LINE_BYTES;

/// Text of one merged delta. Escaped as JSON it stays far below the frame limit.
const MAX_DELTA_BYTES: usize = 16 * 1024;

/// What a queued delta costs besides its text.
const DELTA_OVERHEAD: usize = 128;

const SKIPPED_NOTICE: &str = "some of the answer is not shown: this client did not read it in time";

const STOPPING: &str = "the wisp daemon is stopping; try again";

/// A client's connection.
pub(super) type Connection = Framed<UnixStream, LinesCodec>;

enum Queued {
    Line(String),
    /// Answer or reasoning text: consecutive ones are merged, and they are dropped first.
    Delta(AgentEvent),
}

impl Queued {
    fn bytes(&self) -> usize {
        match self {
            Self::Line(line) => line.len(),
            Self::Delta(
                AgentEvent::TokenDelta { text, .. } | AgentEvent::ReasoningDelta { text, .. },
            ) => text.len() + DELTA_OVERHEAD,
            Self::Delta(_) => DELTA_OVERHEAD,
        }
    }

    /// Add `next` to this delta if it goes on with the same kind of text.
    fn merge(&mut self, next: &AgentEvent) -> bool {
        match (self, next) {
            (
                Self::Delta(AgentEvent::TokenDelta { text, .. }),
                AgentEvent::TokenDelta { text: more, .. },
            )
            | (
                Self::Delta(AgentEvent::ReasoningDelta { text, .. }),
                AgentEvent::ReasoningDelta { text: more, .. },
            ) if text.len() + more.len() <= MAX_DELTA_BYTES => {
                text.push_str(more);
                true
            }
            _ => false,
        }
    }
}

/// The queue of one request's frames.
pub(super) struct Outbox {
    req_id: String,
    queue: VecDeque<Queued>,
    bytes: usize,
    /// Handed to the connection but not flushed.
    unflushed: bool,
    told_skipped: bool,
}

impl Outbox {
    pub(super) fn new(req_id: &str) -> Self {
        Self {
            req_id: req_id.to_string(),
            queue: VecDeque::new(),
            bytes: 0,
            unflushed: false,
            told_skipped: false,
        }
    }

    /// Queue `event`.
    ///
    /// # Errors
    /// Returns a [`client_gone`] error when the client left too much unread, even without the
    /// answer text.
    pub(super) fn push_event(&mut self, event: AgentEvent) -> Result<(), CoreError> {
        if !matches!(
            event,
            AgentEvent::TokenDelta { .. } | AgentEvent::ReasoningDelta { .. }
        ) {
            let id = self.req_id.clone();
            return self.push_frame(&RpcResponse::Event { id, event });
        }
        let before = self.queue.back().map_or(0, Queued::bytes);
        if let Some(last) = self.queue.back_mut()
            && last.merge(&event)
        {
            self.bytes += last.bytes() - before;
        } else {
            self.add(Queued::Delta(event));
        }
        self.keep_bounded()
    }

    /// Queue a frame that is never dropped. Fails like [`Self::push_event`].
    pub(super) fn push_frame(&mut self, frame: &RpcResponse) -> Result<(), CoreError> {
        self.add(Queued::Line(serde_json::to_string(frame)?));
        self.keep_bounded()
    }

    /// Queue the frame that ends the request. Fails like [`Self::push_event`].
    pub(super) fn push_result(&mut self, payload: RpcPayload) -> Result<(), CoreError> {
        let id = self.req_id.clone();
        self.push_frame(&RpcResponse::Result { id, payload })
    }

    fn add(&mut self, item: Queued) {
        self.bytes += item.bytes();
        self.queue.push_back(item);
    }

    fn keep_bounded(&mut self) -> Result<(), CoreError> {
        if self.bytes <= MAX_BACKLOG_BYTES {
            return Ok(());
        }
        let session = self.queue.iter().find_map(|q| match q {
            Queued::Delta(
                AgentEvent::TokenDelta { session_id, .. }
                | AgentEvent::ReasoningDelta { session_id, .. },
            ) => Some(session_id.clone()),
            _ => None,
        });
        if let Some(session_id) = session {
            self.queue.retain(|q| matches!(q, Queued::Line(_)));
            self.bytes = self.queue.iter().map(Queued::bytes).sum();
            if !std::mem::replace(&mut self.told_skipped, true) {
                let notice = RpcResponse::Event {
                    id: self.req_id.clone(),
                    event: AgentEvent::Notice {
                        session_id,
                        text: SKIPPED_NOTICE.to_string(),
                    },
                };
                self.add(Queued::Line(serde_json::to_string(&notice)?));
            }
        }
        if self.bytes > MAX_BACKLOG_BYTES {
            return Err(client_gone("the client stopped reading"));
        }
        Ok(())
    }

    /// Write what the socket takes; ready once everything is written. Nothing is lost when the
    /// caller stops polling in between.
    pub(super) fn poll_write(
        &mut self,
        cx: &mut Context<'_>,
        connection: &mut Connection,
    ) -> Poll<Result<(), CoreError>> {
        while !self.queue.is_empty() {
            ready!(Sink::<String>::poll_ready(Pin::new(&mut *connection), cx))
                .map_err(write_error)?;
            let Some(item) = self.queue.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(item.bytes());
            let line = match item {
                Queued::Line(line) => line,
                Queued::Delta(event) => serde_json::to_string(&RpcResponse::Event {
                    id: self.req_id.clone(),
                    event,
                })?,
            };
            Pin::new(&mut *connection)
                .start_send(line)
                .map_err(write_error)?;
            self.unflushed = true;
        }
        if self.unflushed {
            ready!(Sink::<String>::poll_flush(Pin::new(&mut *connection), cx))
                .map_err(write_error)?;
            self.unflushed = false;
        }
        Poll::Ready(Ok(()))
    }

    /// Write everything that is left, however long the client takes. Only for a session that
    /// holds nothing others wait for.
    pub(super) async fn finish(&mut self, connection: &mut Connection) -> Result<(), CoreError> {
        std::future::poll_fn(|cx| self.poll_write(cx, connection)).await
    }
}

/// The error that ends a session whose client cannot be reached any more.
pub(super) fn client_gone(why: &str) -> CoreError {
    CoreError::DaemonUnavailable(why.to_string())
}

/// Refuses a request that has not started because the daemon stops. Safe to send again.
pub(super) fn stopping() -> CoreError {
    CoreError::DaemonUnavailable(STOPPING.to_string())
}

/// Ends a session that was running when the daemon stops.
pub(super) fn stopped_during_session() -> CoreError {
    CoreError::Remote("the wisp daemon was stopped during this session".to_string())
}

/// Whether `err` is a [`client_gone`] error: there is nobody to send it to.
pub(super) fn is_client_gone(err: &CoreError) -> bool {
    matches!(err, CoreError::DaemonUnavailable(why) if why != STOPPING)
}

fn write_error(err: LinesCodecError) -> CoreError {
    client_gone(&format!("cannot write to the client: {err}"))
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;

    use super::*;

    fn text(t: &str) -> AgentEvent {
        AgentEvent::TokenDelta {
            session_id: "s".to_string(),
            text: t.to_string(),
        }
    }

    fn notice(t: &str) -> AgentEvent {
        AgentEvent::Notice {
            session_id: "s".to_string(),
            text: t.to_string(),
        }
    }

    #[tokio::test]
    async fn text_is_merged_without_loss_and_keeps_its_place() -> Result<(), CoreError> {
        let (near, far) = UnixStream::pair()?;
        let mut near = Framed::new(near, LinesCodec::new());
        let mut far = Framed::new(far, LinesCodec::new());
        let mut out = Outbox::new("r");
        for ev in [text("a"), text("b"), notice("between"), text("c")] {
            out.push_event(ev)?;
        }
        out.finish(&mut near).await?;
        assert_eq!(out.bytes, 0);
        drop(near);

        let mut got = Vec::new();
        while let Some(Ok(line)) = far.next().await {
            if let RpcResponse::Event { event, .. } = serde_json::from_str(&line)? {
                got.push(event);
            }
        }
        assert_eq!(got, [text("ab"), notice("between"), text("c")]);
        Ok(())
    }

    #[test]
    fn a_full_queue_drops_text_first_and_then_gives_up() -> Result<(), CoreError> {
        let mut out = Outbox::new("r");
        out.push_event(notice("first"))?;
        let chunk = "x".repeat(MAX_DELTA_BYTES);
        while !out.told_skipped {
            out.push_event(text(&chunk))?;
        }
        assert_eq!(out.queue.len(), 2, "the event and the note about the gap");
        assert!(out.bytes < MAX_DELTA_BYTES);

        let big = "y".repeat(MAX_BACKLOG_BYTES);
        let err = out.push_event(notice(&big)).err();
        assert!(err.as_ref().is_some_and(is_client_gone), "{err:?}");
        Ok(())
    }
}
