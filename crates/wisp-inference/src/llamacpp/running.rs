//! Where the servers wisp started really run, and what the user should know about it.
//!
//! A plan made before the start can turn out wrong: a GPU start fails, or only some layers fit.
//! What is recorded here after a server is healthy is what the permits and `wisp doctor` use.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use super::devices::ComputeUse;

/// Unread notices kept at most.
const MAX_NOTICES: usize = 16;

#[derive(Default)]
struct Running {
    servers: HashMap<String, (u64, RunsOn)>,
    notices: Vec<String>,
}

/// Where a running server's model is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunsOn {
    /// Hardware its requests keep busy.
    pub hardware: ComputeUse,
    /// The same in words.
    pub text: String,
}

fn running() -> MutexGuard<'static, Running> {
    static RUNNING: OnceLock<Mutex<Running>> = OnceLock::new();
    RUNNING
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Forgets a server when dropped.
#[derive(Debug)]
pub(super) struct Registration {
    endpoint: String,
    token: u64,
}

/// Note where the server at `endpoint` runs, until the result is dropped.
pub(super) fn register(endpoint: String, runs_on: RunsOn) -> Registration {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let token = NEXT.fetch_add(1, Ordering::Relaxed);
    running().servers.insert(endpoint.clone(), (token, runs_on));
    Registration { endpoint, token }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut running = running();
        // A newer server at the same address keeps its entry.
        if running
            .servers
            .get(&self.endpoint)
            .is_some_and(|(token, _)| *token == self.token)
        {
            running.servers.remove(&self.endpoint);
        }
    }
}

/// Where the server at `endpoint` runs; `None` when wisp has not started one there.
#[must_use]
pub fn runs_on(endpoint: &str) -> Option<RunsOn> {
    running().servers.get(endpoint).map(|(_, r)| r.clone())
}

/// Log a problem with a server start and keep it for the next run's output.
pub(super) fn notice(text: String) {
    tracing::warn!("{text}");
    let mut running = running();
    if running.notices.len() < MAX_NOTICES && !running.notices.contains(&text) {
        running.notices.push(text);
    }
}

/// Problems with server starts that no run has shown yet.
#[must_use]
pub fn take_start_notices() -> Vec<String> {
    std::mem::take(&mut running().notices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_server_does_not_forget_its_successor() {
        let on = |cpu| RunsOn {
            hardware: ComputeUse {
                cpu,
                devices: Vec::new(),
            },
            text: String::new(),
        };
        let url = "unix:///run/test-successor.sock";
        let old = register(url.to_string(), on(true));
        let new = register(url.to_string(), on(false));
        drop(old);
        assert_eq!(runs_on(url), Some(on(false)));
        drop(new);
        assert_eq!(runs_on(url), None);
    }
}
