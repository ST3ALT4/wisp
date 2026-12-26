//! Whether the daemon takes work: the requests it is busy with, and its way to the end.

use std::sync::Arc;

use tokio::sync::watch;

use super::outbox::stopping;
use crate::error::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Running,
    /// Takes no new work and ends what runs.
    Stopping,
    /// Its model servers are gone.
    Stopped,
}

#[derive(Debug, Clone, Copy)]
struct State {
    phase: Phase,
    /// Requests that use a model, or wait for one.
    active: u32,
    /// Answers about the end that are still to be sent.
    replies: u32,
}

/// Clones share the state.
#[derive(Debug, Clone)]
pub(super) struct Life(Arc<watch::Sender<State>>);

impl Default for Life {
    fn default() -> Self {
        Self(Arc::new(watch::Sender::new(State {
            phase: Phase::Running,
            active: 0,
            replies: 0,
        })))
    }
}

/// Counts one request as active, or one reply as unsent, until dropped.
pub(super) struct Counted {
    life: Life,
    count: fn(&mut State) -> &mut u32,
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.life.0.send_modify(|s| {
            let n = (self.count)(s);
            *n = n.saturating_sub(1);
        });
    }
}

impl Life {
    /// Take on a request.
    ///
    /// # Errors
    /// Returns [`stopping`] once the daemon stops.
    pub(super) fn admit(&self) -> Result<Counted, CoreError> {
        let admitted = self.0.send_if_modified(|s| {
            let running = s.phase == Phase::Running;
            s.active += u32::from(running);
            running
        });
        if !admitted {
            return Err(stopping());
        }
        Ok(Counted {
            life: self.clone(),
            count: |s| &mut s.active,
        })
    }

    /// Requests in progress.
    pub(super) fn active(&self) -> u32 {
        self.0.borrow().active
    }

    /// Begin to stop, whatever runs.
    pub(super) fn stop(&self) {
        self.0.send_if_modified(|s| {
            let running = s.phase == Phase::Running;
            if running {
                s.phase = Phase::Stopping;
            }
            running
        });
    }

    /// Begin to stop unless something runs; nothing can start in between.
    ///
    /// # Errors
    /// Returns the number of requests in progress.
    pub(super) fn stop_if_idle(&self) -> Result<(), u32> {
        let mut active = 0;
        self.0.send_if_modified(|s| {
            active = s.active;
            let stop = s.phase == Phase::Running && active == 0;
            if stop {
                s.phase = Phase::Stopping;
            }
            stop
        });
        if active == 0 { Ok(()) } else { Err(active) }
    }

    /// The model servers are gone.
    pub(super) fn set_stopped(&self) {
        self.0.send_modify(|s| s.phase = Phase::Stopped);
    }

    /// Announce an answer that must still be sent before the process may end.
    pub(super) fn reply_pending(&self) -> Counted {
        self.0.send_modify(|s| s.replies += 1);
        Counted {
            life: self.clone(),
            count: |s| &mut s.replies,
        }
    }

    /// Ready once the daemon begins to stop.
    pub(super) async fn stopping(&self) {
        self.until(|s| s.phase != Phase::Running).await;
    }

    /// Ready once [`Self::set_stopped`] was called.
    pub(super) async fn stopped(&self) {
        self.until(|s| s.phase == Phase::Stopped).await;
    }

    /// Ready once no request is in progress.
    pub(super) async fn idle(&self) {
        self.until(|s| s.active == 0).await;
    }

    /// Ready once every announced answer was sent.
    pub(super) async fn replied(&self) {
        self.until(|s| s.replies == 0).await;
    }

    async fn until(&self, reached: impl FnMut(&State) -> bool) {
        // Only fails when the sender is gone, and `self` holds it.
        let _ = self.0.subscribe().wait_for(reached).await.map(drop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_only_when_idle_and_then_takes_nothing_more() -> Result<(), CoreError> {
        let life = Life::default();
        let first = life.admit()?;
        let second = life.admit()?;
        assert_eq!(life.stop_if_idle(), Err(2));
        drop(first);
        assert_eq!(life.stop_if_idle(), Err(1));
        // It said no, so it goes on.
        drop(life.admit()?);
        drop(second);
        assert_eq!(life.stop_if_idle(), Ok(()));
        assert!(life.admit().is_err());
        assert_eq!((life.active(), life.stop_if_idle()), (0, Ok(())));
        Ok(())
    }
}
