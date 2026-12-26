//! Editor-agnostic NDJSON over Unix Domain Socket [`IdeBridge`] implementation.

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::time::timeout;
use wisp_proto::{DiffHunk, EditorSnapshot, IdeCapabilities};

use crate::{DiffDecision, IdeBridge, IdeError, LspQuery};

/// Maximum single NDJSON response line accepted from an IDE socket (1 MiB).
const MAX_IDE_LINE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
struct HandshakeResult {
    #[serde(default = "default_ide_name")]
    ide_name: String,
    #[serde(default)]
    capabilities: IdeCapabilities,
}

fn default_ide_name() -> String {
    "external-ide".to_string()
}

#[derive(Debug, Deserialize)]
struct IdeRpcResponse {
    id: Option<u64>,
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    result: Value,
    error: Option<String>,
}

/// Asynchronous NDJSON client connecting `wisp` to any external IDE listening on `--ide-socket`.
pub struct SocketIdeBridge {
    ide_name: String,
    capabilities: IdeCapabilities,
    reader: BufReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
    next_id: u64,
    /// Request bytes not written yet.
    unsent: Vec<u8>,
    /// Start of a response line whose end has not arrived.
    partial: Vec<u8>,
    /// In the middle of a line that was too long.
    skipping: bool,
}

impl SocketIdeBridge {
    /// Connect to an external IDE Unix Domain Socket and perform capability handshake.
    pub async fn connect(socket_path: impl AsRef<Path>) -> Result<Self, IdeError> {
        Self::connect_checked(socket_path.as_ref(), None).await
    }

    /// Like [`connect`](Self::connect), but only to an editor that runs as the user `uid`: for a
    /// socket that was found rather than named by the user.
    pub async fn connect_to_user(
        socket_path: impl AsRef<Path>,
        uid: u32,
    ) -> Result<Self, IdeError> {
        Self::connect_checked(socket_path.as_ref(), Some(uid)).await
    }

    async fn connect_checked(path: &Path, uid: Option<u32>) -> Result<Self, IdeError> {
        let stream = timeout(Duration::from_secs(3), UnixStream::connect(path))
            .await
            .map_err(|_| {
                IdeError::Connection(format!("timed out connecting to {}", path.display()))
            })?
            .map_err(|e| {
                IdeError::Connection(format!("failed connecting to {}: {e}", path.display()))
            })?;

        if let Some(uid) = uid {
            let peer = stream
                .peer_cred()
                .map_err(|e| IdeError::Connection(e.to_string()))?
                .uid();
            if peer != uid {
                return Err(IdeError::Connection(format!(
                    "{} belongs to another user (uid {peer})",
                    path.display()
                )));
            }
        }

        let (read_half, write_half) = stream.into_split();
        let mut bridge = Self {
            ide_name: default_ide_name(),
            capabilities: IdeCapabilities::default(),
            reader: BufReader::new(read_half),
            writer: write_half,
            next_id: 1,
            unsent: Vec::new(),
            partial: Vec::new(),
            skipping: false,
        };

        let hs_val = bridge
            .call("handshake", json!({}), Duration::from_secs(3))
            .await?;
        let hs: HandshakeResult =
            serde_json::from_value(hs_val).map_err(|e| IdeError::Protocol(e.to_string()))?;
        if !hs.ide_name.trim().is_empty() {
            bridge.ide_name = hs.ide_name;
        }
        bridge.capabilities = hs.capabilities;
        Ok(bridge)
    }

    async fn call(
        &mut self,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, IdeError> {
        let id = self.next_id;
        self.next_id += 1;

        let req = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        let line = serde_json::to_vec(&req).map_err(|e| IdeError::Protocol(e.to_string()))?;
        self.unsent.extend(line);
        self.unsent.push(b'\n');

        timeout(wait, async {
            // A call that times out part-way must not cut a line in two: what is left of it goes
            // out first next time.
            while !self.unsent.is_empty() {
                let n = self
                    .writer
                    .write(&self.unsent)
                    .await
                    .map_err(|e| IdeError::Connection(e.to_string()))?;
                if n == 0 {
                    return Err(IdeError::Connection("IDE socket closed".to_string()));
                }
                self.unsent.drain(..n);
            }

            loop {
                let raw = self.read_line().await?;
                let text = std::str::from_utf8(&raw)
                    .map_err(|e| IdeError::Protocol(e.to_string()))?
                    .trim();
                if text.is_empty() {
                    continue;
                }
                let resp: IdeRpcResponse =
                    serde_json::from_str(text).map_err(|e| IdeError::Protocol(e.to_string()))?;
                if let Some(resp_id) = resp.id
                    && resp_id != id
                {
                    continue;
                }
                if resp.ok {
                    return Ok(resp.result);
                }
                return Err(IdeError::Refused(
                    resp.error
                        .unwrap_or_else(|| format!("IDE RPC '{method}' failed")),
                ));
            }
        })
        .await
        .map_err(|_| IdeError::Connection(format!("IDE RPC '{method}' timed out")))?
    }

    /// Read one line. When cancelled, the part that arrived is kept for the next call.
    async fn read_line(&mut self) -> Result<Vec<u8>, IdeError> {
        loop {
            let chunk = self
                .reader
                .fill_buf()
                .await
                .map_err(|e| IdeError::Connection(e.to_string()))?;
            if chunk.is_empty() {
                return Err(IdeError::Connection(
                    "IDE socket closed before response".to_string(),
                ));
            }
            let end = chunk.iter().position(|b| *b == b'\n');
            let used = end.map_or(chunk.len(), |i| i + 1);
            let fits = self.partial.len() + used <= MAX_IDE_LINE_BYTES;
            if fits && !self.skipping {
                self.partial.extend_from_slice(&chunk[..used]);
            }
            self.reader.consume(used);
            if !fits && !self.skipping {
                // Drop the rest of the line as it comes, so later responses stay readable.
                self.partial = Vec::new();
                self.skipping = end.is_none();
                return Err(IdeError::Protocol(format!(
                    "IDE response line exceeded {MAX_IDE_LINE_BYTES} bytes"
                )));
            }
            if end.is_some() && !std::mem::take(&mut self.skipping) {
                return Ok(std::mem::take(&mut self.partial));
            }
        }
    }
}

/// How long a human may take to review a diff or approval in the editor.
const REVIEW_TIMEOUT: Duration = Duration::from_secs(600);

#[async_trait]
impl IdeBridge for SocketIdeBridge {
    fn ide_name(&self) -> &str {
        &self.ide_name
    }

    fn capabilities(&self) -> IdeCapabilities {
        self.capabilities
    }

    async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
        let val = self
            .call("fetch_snapshot", json!({}), Duration::from_secs(5))
            .await?;
        serde_json::from_value(val).map_err(|e| IdeError::Protocol(e.to_string()))
    }

    async fn propose_diff(
        &mut self,
        file: &str,
        hunks: &[DiffHunk],
        auto_approve: bool,
    ) -> Result<DiffDecision, IdeError> {
        if !self.capabilities.diff_review {
            return Ok(DiffDecision::default());
        }
        let val = self
            .call(
                "propose_diff",
                json!({
                    "file": file,
                    "hunks": hunks,
                    "auto_approve": auto_approve,
                }),
                REVIEW_TIMEOUT,
            )
            .await?;
        Ok(DiffDecision {
            applied: val
                .as_bool()
                .or_else(|| val.get("applied").and_then(Value::as_bool))
                .unwrap_or(false),
            edited: val.get("edited").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    async fn request_approval(
        &mut self,
        kind: &str,
        summary: &str,
        detail: &str,
    ) -> Result<bool, IdeError> {
        if !self.capabilities.approval_prompt {
            return Ok(false);
        }
        let val = self
            .call(
                "request_approval",
                json!({
                    "kind": kind,
                    "summary": summary,
                    "detail": detail,
                }),
                REVIEW_TIMEOUT,
            )
            .await?;
        Ok(val
            .as_bool()
            .or_else(|| val.get("approved").and_then(Value::as_bool))
            .unwrap_or(false))
    }

    async fn reload_buffers(&mut self, files: &[String]) -> Result<(), IdeError> {
        if !self.capabilities.buffer_reload {
            return Ok(());
        }
        let _ = self
            .call(
                "reload_buffers",
                json!({ "files": files }),
                Duration::from_secs(5),
            )
            .await?;
        Ok(())
    }

    async fn notify_event(&mut self, event: &Value) -> Result<(), IdeError> {
        if !self.capabilities.events {
            return Ok(());
        }
        let _ = self
            .call("event", event.clone(), Duration::from_secs(1))
            .await?;
        Ok(())
    }

    async fn lsp_query(&mut self, query: &LspQuery) -> Result<String, IdeError> {
        let val = self
            .call(
                "lsp_query",
                serde_json::to_value(query).map_err(|e| IdeError::Protocol(e.to_string()))?,
                Duration::from_secs(8),
            )
            .await?;
        if let Some(s) = val.as_str() {
            return Ok(s.to_string());
        }
        if let Some(s) = val.get("output").and_then(Value::as_str) {
            return Ok(s.to_string());
        }
        Err(IdeError::Protocol(
            "lsp_query response missing string output".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use tokio::net::UnixListener;

    use super::*;
    use crate::LspQueryKind;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// A bridge without a handshake, and the editor's end of the socket.
    fn pair() -> std::io::Result<(SocketIdeBridge, UnixStream)> {
        let (ours, editor) = UnixStream::pair()?;
        let (read_half, writer) = ours.into_split();
        let bridge = SocketIdeBridge {
            ide_name: String::new(),
            capabilities: IdeCapabilities::default(),
            reader: BufReader::new(read_half),
            writer,
            next_id: 1,
            unsent: Vec::new(),
            partial: Vec::new(),
            skipping: false,
        };
        Ok((bridge, editor))
    }

    #[tokio::test]
    async fn a_response_cut_by_a_timeout_does_not_break_the_next_call() -> TestResult {
        let (mut bridge, mut editor) = pair()?;
        editor.write_all(b"{\"id\":1,\"ok\":true,").await?;
        let first = bridge.call("a", json!({}), Duration::from_millis(50)).await;
        assert!(matches!(first, Err(IdeError::Connection(_))), "{first:?}");
        editor
            .write_all(b"\"result\":1}\n{\"id\":2,\"ok\":true,\"result\":2}\n")
            .await?;
        let second = bridge.call("b", json!({}), Duration::from_secs(5)).await?;
        assert_eq!(second, json!(2));
        Ok(())
    }

    #[tokio::test]
    async fn a_request_cut_by_a_timeout_is_finished_by_the_next_call() -> TestResult {
        let (mut bridge, editor) = pair()?;
        // More than a socket buffers, and nobody reads yet.
        let big = json!({ "text": "x".repeat(4 * 1024 * 1024) });
        let first = bridge.call("a", big, Duration::from_millis(50)).await;
        assert!(first.is_err());
        let editor = tokio::spawn(async move {
            let (read_half, mut write_half) = editor.into_split();
            let mut lines = BufReader::new(read_half).lines();
            let mut ids = Vec::new();
            while let Some(line) = lines.next_line().await? {
                let req: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
                ids.push(req["id"].clone());
                let resp = format!("{}\n", json!({ "id": req["id"], "ok": true }));
                write_half.write_all(resp.as_bytes()).await?;
            }
            Ok::<_, std::io::Error>(ids)
        });
        bridge.call("b", json!({}), Duration::from_secs(20)).await?;
        drop(bridge);
        assert_eq!(editor.await??, [json!(1), json!(2)]);
        Ok(())
    }

    #[tokio::test]
    async fn an_endless_response_line_is_refused_early_and_skipped() -> TestResult {
        let (mut bridge, mut editor) = pair()?;
        let writer = tokio::spawn(async move {
            editor
                .write_all(&vec![b'x'; 3 * MAX_IDE_LINE_BYTES])
                .await?;
            editor
                .write_all(b"\n{\"id\":2,\"ok\":true,\"result\":2}\n")
                .await?;
            Ok::<_, std::io::Error>(editor)
        });
        let first = bridge.call("a", json!({}), Duration::from_secs(20)).await;
        assert!(matches!(first, Err(IdeError::Protocol(_))), "{first:?}");
        assert!(bridge.partial.is_empty());
        let second = bridge.call("b", json!({}), Duration::from_secs(20)).await?;
        assert_eq!(second, json!(2));
        writer.await??;
        Ok(())
    }

    #[tokio::test]
    async fn a_found_socket_of_another_user_is_refused() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("ide.sock");
        let _listener = UnixListener::bind(&path)?;
        let me = UnixStream::pair()?.0.peer_cred()?.uid();
        let Err(err) = SocketIdeBridge::connect_to_user(&path, me.wrapping_add(1)).await else {
            return Err("connected to another user".into());
        };
        assert!(err.to_string().contains("another user"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn socket_ide_bridge_handles_handshake_snapshot_diff_lsp_and_reload()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let sock_path = dir.path().join("ide.sock");
        let listener = UnixListener::bind(&sock_path)?;

        let server = tokio::spawn(async move {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let (read_half, mut write_half) = stream.into_split();
            let mut reader = BufReader::new(read_half);
            let mut line = String::new();
            while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                let req: Value = serde_json::from_str(line.trim()).unwrap_or(Value::Null);
                let id = req["id"].as_u64().unwrap_or(0);
                let method = req["method"].as_str().unwrap_or("");
                let result = match method {
                    "handshake" => json!({
                        "ide_name": "nvim",
                        "capabilities": {
                            "diff_review": true,
                            "approval_prompt": true,
                            "diagnostics": true,
                            "buffer_reload": true
                        }
                    }),
                    "fetch_snapshot" => json!({
                        "ide_name": "nvim",
                        "cwd": "/repo",
                        "active_file": "src/lib.rs",
                        "language_id": "rust",
                        "cursor_line": 12,
                        "cursor_col": 4,
                        "diagnostics": []
                    }),
                    "propose_diff" => json!({ "applied": true, "edited": true }),
                    "request_approval" => json!({ "approved": true }),
                    "reload_buffers" => json!({ "ok": true }),
                    "lsp_query" => json!({ "output": "src/lib.rs:12:4" }),
                    _ => json!({}),
                };
                let resp = format!("{}\n", json!({ "id": id, "ok": true, "result": result }));
                let _ = write_half.write_all(resp.as_bytes()).await;
                let _ = write_half.flush().await;
                line.clear();
            }
        });

        let mut bridge = SocketIdeBridge::connect(&sock_path).await?;
        assert_eq!(bridge.ide_name(), "nvim");
        assert!(bridge.capabilities().diagnostics);

        let snap = bridge.fetch_snapshot().await?;
        assert_eq!(snap.active_file.as_deref(), Some("src/lib.rs"));
        assert_eq!(snap.cursor_line, 12);

        let decision = bridge.propose_diff("src/lib.rs", &[], false).await?;
        assert!(decision.applied && decision.edited);
        assert!(bridge.request_approval("shell", "test", "echo ok").await?);
        bridge.reload_buffers(&["src/lib.rs".to_string()]).await?;

        let lsp_out = bridge
            .lsp_query(&LspQuery {
                action: LspQueryKind::Definition,
                path: Some("src/lib.rs".to_string()),
                line: Some(12),
                col: Some(4),
                max_results: 10,
            })
            .await?;
        assert_eq!(lsp_out, "src/lib.rs:12:4");

        drop(bridge);
        let _ = server.await;
        Ok(())
    }
}
