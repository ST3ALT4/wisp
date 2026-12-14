//! Editor-agnostic IDE adapter factory resolving [`wisp_ide::IdeBridge`] connections.
//!
//! Socket priority: `--ide-socket`, then `ide.socket` / `WISP_IDE_SOCKET`, then discovery of an
//! editor lockfile (`$XDG_RUNTIME_DIR/wisp/ide/<pid>.json`) whose `cwd` contains the run's cwd.
//! Discovery is what lets a plain `wisp run` in a tmux pane attach to the Neovim on that project.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::Deserialize;
use serde_json::{Value, json};
use wisp_ide::DynIdeBridge;
use wisp_ide::socket::SocketIdeBridge;
use wisp_proto::{AgentEvent, RunRequest};

use crate::config::WispConfig;
use crate::config::paths::ide_lockfile_dir;

/// Most lockfiles inspected during discovery.
const MAX_LOCKFILES: usize = 64;
/// Largest lockfile accepted (bytes).
const MAX_LOCKFILE_BYTES: u64 = 4096;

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
    let adapter = config.ide.adapter.trim().to_ascii_lowercase();
    if !matches!(adapter.as_str(), "auto" | "socket" | "ide" | "nvim") {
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
    let socket = explicit.or_else(|| discover_ide_socket(&ide_lockfile_dir(), &run_req.cwd))?;

    match SocketIdeBridge::connect(&socket).await {
        Ok(bridge) => Some(Box::new(bridge)),
        Err(err) => {
            tracing::warn!(socket = %socket, error = %err, "failed connecting IDE socket bridge");
            None
        }
    }
}

/// Find the socket of a live editor whose project contains `cwd`.
#[must_use]
pub fn discover_ide_socket(dir: &Path, cwd: &str) -> Option<String> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut found = Vec::new();
    for entry in entries.flatten().take(MAX_LOCKFILES) {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() || meta.len() > MAX_LOCKFILE_BYTES {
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
            discover_ide_socket(dir.path(), "/work/deeper/x"),
            Some(sock.display().to_string())
        );
        assert_eq!(discover_ide_socket(dir.path(), "/elsewhere"), None);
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
}
