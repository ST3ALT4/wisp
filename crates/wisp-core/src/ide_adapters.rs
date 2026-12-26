//! Editor-agnostic IDE adapter factory resolving [`wisp_ide::IdeBridge`] connections.
//!
//! Socket priority: `--ide-socket`, then `ide.socket` / `WISP_IDE_SOCKET`, then discovery of an
//! editor lockfile (`$XDG_RUNTIME_DIR/wisp/ide/<pid>.json`) whose `cwd` contains the run's cwd.
//! Discovery is what lets a plain `wisp run` in a tmux pane attach to the Neovim on that project.

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use wisp_ide::socket::SocketIdeBridge;
use wisp_ide::{DiffDecision, DynIdeBridge, IdeBridge, IdeError, LspQuery};
use wisp_proto::{AgentEvent, DiffHunk, EditorSnapshot, IdeCapabilities, RunRequest};

use crate::config::WispConfig;
use crate::config::paths::ide_lockfile_dir;

/// Most lockfiles inspected during discovery.
const MAX_LOCKFILES: usize = 64;
/// Largest lockfile accepted (bytes).
const MAX_LOCKFILE_BYTES: u64 = 4096;

/// Called when a wait for the user begins; the wait is over when the returned value is dropped.
pub type UserWait = Arc<dyn Fn() -> Box<dyn Send> + Send + Sync>;

/// An editor connection that reports when it waits for its user.
pub(crate) struct WatchedIde {
    inner: DynIdeBridge,
    on_wait: UserWait,
}

impl WatchedIde {
    pub(crate) fn boxed(inner: DynIdeBridge, on_wait: UserWait) -> DynIdeBridge {
        Box::new(Self { inner, on_wait })
    }
}

#[async_trait]
impl IdeBridge for WatchedIde {
    fn ide_name(&self) -> &str {
        self.inner.ide_name()
    }

    fn capabilities(&self) -> IdeCapabilities {
        self.inner.capabilities()
    }

    async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
        self.inner.fetch_snapshot().await
    }

    async fn propose_diff(
        &mut self,
        file: &str,
        hunks: &[DiffHunk],
        auto_approve: bool,
    ) -> Result<DiffDecision, IdeError> {
        let _waiting = (!auto_approve).then(|| (self.on_wait)());
        self.inner.propose_diff(file, hunks, auto_approve).await
    }

    async fn request_approval(
        &mut self,
        kind: &str,
        summary: &str,
        detail: &str,
    ) -> Result<bool, IdeError> {
        let _waiting = (self.on_wait)();
        self.inner.request_approval(kind, summary, detail).await
    }

    async fn reload_buffers(&mut self, files: &[String]) -> Result<(), IdeError> {
        self.inner.reload_buffers(files).await
    }

    async fn notify_event(&mut self, event: &Value) -> Result<(), IdeError> {
        self.inner.notify_event(event).await
    }

    async fn lsp_query(&mut self, query: &LspQuery) -> Result<String, IdeError> {
        self.inner.lsp_query(query).await
    }
}

/// An editor's announcement of its IDE socket.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct IdeLockfile {
    /// Unix socket the editor listens on.
    pub socket: String,
    /// Editor working directory (project root).
    pub cwd: String,
    /// Editor process id (dead editors are skipped).
    #[serde(default)]
    pub pid: Option<u32>,
    /// Editor name (`"nvim"`).
    #[serde(default)]
    pub ide_name: Option<String>,
}

/// Resolve and connect an active [`IdeBridge`](wisp_ide::IdeBridge) for `run_req` / `config`.
pub async fn connect_ide_bridge(config: &WispConfig, run_req: &RunRequest) -> Option<DynIdeBridge> {
    if !config.ide.enabled {
        return None;
    }

    let explicit = run_req
        .ide_socket
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            config
                .ide
                .socket
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        })
        .map(str::to_string);
    let (socket, connected) = match explicit {
        Some(socket) => {
            let connected = SocketIdeBridge::connect(&socket).await;
            (socket, connected)
        }
        None => {
            let uid = own_uid()
                .inspect_err(|e| tracing::warn!("cannot look for an editor: {e}"))
                .ok()?;
            let socket = discover_ide_socket(&ide_lockfile_dir(), &run_req.cwd, uid)?;
            let connected = SocketIdeBridge::connect_to_user(&socket, uid).await;
            (socket, connected)
        }
    };

    match connected {
        Ok(bridge) => Some(Box::new(bridge)),
        Err(err) => {
            tracing::warn!(socket = %socket, error = %err, "failed connecting IDE socket bridge");
            None
        }
    }
}

/// The user this process runs as.
fn own_uid() -> std::io::Result<u32> {
    // The peer of our own socket is us.
    Ok(tokio::net::UnixStream::pair()?.0.peer_cred()?.uid())
}

/// Find the socket of a live editor whose project contains `cwd`.
///
/// The editor answers approvals, and without `$XDG_RUNTIME_DIR` the folder is in the shared
/// `/tmp`, so everything that does not belong to `uid` is ignored.
#[must_use]
pub fn discover_ide_socket(dir: &Path, cwd: &str, uid: u32) -> Option<String> {
    let owner = std::fs::symlink_metadata(dir).ok()?;
    if !owner.is_dir() || owner.uid() != uid {
        if owner.uid() != uid {
            tracing::warn!(dir = %dir.display(), "ignoring editor lockfiles of another user");
        }
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut found = Vec::new();
    for entry in entries.flatten().take(MAX_LOCKFILES) {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() || meta.uid() != uid || meta.len() > MAX_LOCKFILE_BYTES {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(lock) = serde_json::from_str::<IdeLockfile>(&text) else {
            continue;
        };
        if let Some(pid) = lock.pid
            && cfg!(target_os = "linux")
            && !PathBuf::from(format!("/proc/{pid}")).exists()
        {
            continue;
        }
        if !Path::new(&lock.socket).exists() {
            continue;
        }
        found.push((lock, meta.modified().unwrap_or(SystemTime::UNIX_EPOCH)));
    }
    pick_ide_lockfile(&found, cwd).map(|l| l.socket.clone())
}

/// Pick the lockfile whose `cwd` is the deepest ancestor of `cwd` (newest wins ties).
#[must_use]
pub fn pick_ide_lockfile<'a>(
    entries: &'a [(IdeLockfile, SystemTime)],
    cwd: &str,
) -> Option<&'a IdeLockfile> {
    let run = Path::new(cwd);
    entries
        .iter()
        .filter(|(l, _)| !l.cwd.is_empty() && run.starts_with(Path::new(&l.cwd)))
        .max_by(|(a, at), (b, bt)| {
            Path::new(&a.cwd)
                .components()
                .count()
                .cmp(&Path::new(&b.cwd).components().count())
                .then(at.cmp(bt))
        })
        .map(|(l, _)| l)
}

/// Coarse editor-facing summary of an agent event (`None` = not forwarded).
///
/// Token and reasoning deltas are never forwarded; advice text and tool arguments stay out too.
#[must_use]
pub fn ide_event_summary(ev: &AgentEvent) -> Option<Value> {
    match ev {
        AgentEvent::ToolCallObserved { name, .. }
            if !matches!(name.as_str(), "ask_assistant" | "delegate") =>
        {
            Some(json!({ "type": "tool", "name": name }))
        }
        AgentEvent::EditProposed { file, applied, .. } => {
            Some(json!({ "type": "edit", "file": file, "applied": applied }))
        }
        AgentEvent::AssistantStarted {
            works_as,
            trigger,
            model,
            ..
        } => Some(json!({
            "type": "assistant", "works_as": works_as, "trigger": trigger, "model": model, "done": false
        })),
        AgentEvent::AssistantDone {
            works_as,
            trigger,
            model,
            ..
        } => Some(json!({
            "type": "assistant", "works_as": works_as, "trigger": trigger, "model": model, "done": true
        })),
        AgentEvent::InferenceCompleted { stats, .. } => {
            let tok_s = if stats.decode_ms > 0 {
                f64::from(stats.decode_tokens) * 1000.0 / stats.decode_ms as f64
            } else {
                0.0
            };
            Some(
                json!({ "type": "inference", "model": stats.model, "tok_s": (tok_s * 10.0).round() / 10.0 }),
            )
        }
        AgentEvent::Error { message, .. } => Some(json!({ "type": "error", "message": message })),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn lock(cwd: &str, sock: &str) -> IdeLockfile {
        IdeLockfile {
            socket: sock.to_string(),
            cwd: cwd.to_string(),
            pid: None,
            ide_name: Some("nvim".to_string()),
        }
    }

    #[test]
    fn picks_deepest_project_then_newest() {
        let t0 = SystemTime::UNIX_EPOCH;
        let t1 = t0 + Duration::from_secs(10);
        let entries = vec![
            (lock("/home/a", "/s/home"), t1),
            (lock("/home/a/proj", "/s/proj-old"), t0),
            (lock("/home/a/proj", "/s/proj-new"), t1),
            (lock("/home/a/projx", "/s/other"), t1),
        ];
        let pick = |cwd: &str| pick_ide_lockfile(&entries, cwd).map(|l| l.socket.as_str());
        assert_eq!(pick("/home/a/proj/src"), Some("/s/proj-new"));
        assert_eq!(pick("/home/a/docs"), Some("/s/home"));
        assert_eq!(pick("/tmp"), None);
    }

    #[test]
    fn discovery_skips_dead_editors_and_junk() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let sock = dir.path().join("nvim.sock");
        std::fs::write(&sock, b"")?;
        let me = std::process::id();
        let uid = std::fs::metadata(dir.path())?.uid();
        std::fs::write(
            dir.path().join("1.json"),
            format!(
                r#"{{"socket":"{}","cwd":"/work","pid":{me}}}"#,
                sock.display()
            ),
        )?;
        std::fs::write(
            dir.path().join("2.json"),
            r#"{"socket":"/nope.sock","cwd":"/work/deeper","pid":1}"#,
        )?;
        std::fs::write(dir.path().join("3.json"), "not json")?;
        assert_eq!(
            discover_ide_socket(dir.path(), "/work/deeper/x", uid),
            Some(sock.display().to_string())
        );
        assert_eq!(discover_ide_socket(dir.path(), "/elsewhere", uid), None);
        let other = uid.wrapping_add(1);
        assert_eq!(discover_ide_socket(dir.path(), "/work", other), None);
        Ok(())
    }

    #[test]
    fn only_coarse_events_reach_the_editor() {
        let delta = AgentEvent::TokenDelta {
            session_id: "s".into(),
            text: "x".into(),
        };
        assert!(ide_event_summary(&delta).is_none());
        let tool = AgentEvent::ToolCallObserved {
            session_id: "s".into(),
            call_id: "c".into(),
            name: "edit_file".into(),
            arguments_json: "{\"secret\":1}".into(),
        };
        let v = ide_event_summary(&tool);
        assert_eq!(v, Some(json!({ "type": "tool", "name": "edit_file" })));
    }

    #[tokio::test]
    async fn an_editor_review_counts_as_waiting_for_the_user() -> Result<(), IdeError> {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

        /// Counts waits in the first number, and those that ended in the second.
        type Counts = Arc<(AtomicU32, AtomicU32)>;
        struct Wait(Counts);
        impl Drop for Wait {
            fn drop(&mut self) {
                self.0.1.fetch_add(1, SeqCst);
            }
        }
        /// Answers with whether a wait is on while it is asked.
        struct Editor(Counts);
        impl Editor {
            fn waited_for(&self) -> bool {
                self.0.0.load(SeqCst) > self.0.1.load(SeqCst)
            }
        }
        #[async_trait]
        impl IdeBridge for Editor {
            fn ide_name(&self) -> &str {
                "test"
            }
            fn capabilities(&self) -> IdeCapabilities {
                IdeCapabilities::default()
            }
            async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
                Err(IdeError::Unsupported("no snapshot".into()))
            }
            async fn propose_diff(
                &mut self,
                _: &str,
                _: &[DiffHunk],
                _: bool,
            ) -> Result<DiffDecision, IdeError> {
                Ok(DiffDecision {
                    applied: self.waited_for(),
                    ..DiffDecision::default()
                })
            }
            async fn request_approval(
                &mut self,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<bool, IdeError> {
                Ok(self.waited_for())
            }
        }

        let counts = Counts::default();
        let seen = Arc::clone(&counts);
        let on_wait: UserWait = Arc::new(move || {
            seen.0.fetch_add(1, SeqCst);
            Box::new(Wait(Arc::clone(&seen)))
        });
        let mut ide = WatchedIde::boxed(Box::new(Editor(Arc::clone(&counts))), on_wait);
        assert!(ide.propose_diff("a", &[], false).await?.applied);
        assert!(!ide.propose_diff("a", &[], true).await?.applied);
        assert!(ide.request_approval("shell", "s", "d").await?);
        assert_eq!((counts.0.load(SeqCst), counts.1.load(SeqCst)), (2, 2));
        Ok(())
    }
}
