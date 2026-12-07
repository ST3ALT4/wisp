//! Asynchronous Msgpack-RPC client talking to a live Neovim (`$NVIM`) socket.

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::time::timeout;
use wisp_ide::{IdeBridge, IdeError};
use wisp_proto::{DiffHunk, EditorSnapshot, IdeCapabilities};

use crate::msgpack::{DecodeStatus, MsgValue};
use crate::{
    DiagnosticItem, DiagnosticSeverity, DiffHunkProposal, NvimBridgeError, NvimContextSnapshot,
    SelectionRange,
};

/// Lua snippet executed inside Neovim to extract compact cursor, selection, and LSP diagnostics.
const SNAPSHOT_LUA: &str = r#"
local buf = vim.api.nvim_get_current_buf()
local name = vim.api.nvim_buf_get_name(buf)
local cwd = vim.fn.getcwd()
local ft = vim.bo[buf].filetype
local pos = vim.api.nvim_win_get_cursor(0)
local cursor_line = pos[1]
local diags = {}
for _, d in ipairs(vim.diagnostic.get(nil)) do
  if #diags >= 15 then break end
  local bname = vim.api.nvim_buf_get_name(d.bufnr)
  if bname == "" then bname = name end
  table.insert(diags, {
    file = bname,
    line = (d.lnum or 0) + 1,
    col = (d.col or 0) + 1,
    severity = d.severity or 1,
    message = d.message or "",
    source = d.source or ""
  })
end
return {
  cwd = cwd,
  active_file = name ~= "" and name or nil,
  filetype = ft ~= "" and ft or nil,
  cursor_line = cursor_line,
  diagnostics = diags
}
"#;

/// Lua snippet applying approved hunks into loaded buffers or files and refreshing `:checktime`.
const APPLY_HUNKS_LUA: &str = r#"
local file, hunks, auto_approve = ...
local ok, mod = pcall(require, "wisp")
if ok and type(mod.on_diff_proposal) == "function" then
  return mod.on_diff_proposal(file, hunks, auto_approve)
end
if not auto_approve then
  return false
end
local target_buf = nil
for _, b in ipairs(vim.api.nvim_list_bufs()) do
  if vim.api.nvim_buf_is_loaded(b) and vim.api.nvim_buf_get_name(b) == file then
    target_buf = b
    break
  end
end
if target_buf ~= nil then
  for i = #hunks, 1, -1 do
    local h = hunks[i]
    local start_idx = math.max(0, (h.start_line or 1) - 1)
    local end_idx = start_idx + #(h.old_lines or {})
    vim.api.nvim_buf_set_lines(target_buf, start_idx, end_idx, false, h.new_lines or {})
  end
  vim.api.nvim_buf_call(target_buf, function() vim.cmd("silent! write") end)
  return true
end
return false
"#;

/// Lua snippet prompting interactive approval via `require("wisp").on_approval` or `vim.fn.confirm`.
const REQUEST_APPROVAL_LUA: &str = r#"
local kind, summary, detail = ...
local ok, mod = pcall(require, "wisp")
if ok and type(mod.on_approval) == "function" then
  return mod.on_approval(kind, summary, detail) == true
end
local msg = string.format("[%s] %s\n%s", kind or "wisp", summary or "", detail or "")
local choice = vim.fn.confirm(msg, "&Approve\n&Deny", 2)
return choice == 1
"#;

/// Stateful Msgpack-RPC client connected to Neovim over a Unix Domain Socket.
pub struct NvimRpcClient {
    stream: UnixStream,
    read_buf: Vec<u8>,
    next_msgid: u64,
}

impl NvimRpcClient {
    /// Connect to a running Neovim `--listen` / `$NVIM` Unix socket.
    pub async fn connect(socket_path: impl AsRef<Path>) -> Result<Self, NvimBridgeError> {
        let stream = timeout(Duration::from_secs(2), UnixStream::connect(socket_path))
            .await
            .map_err(|_| NvimBridgeError::Connection("timed out connecting to Neovim".to_string()))?
            .map_err(|e| NvimBridgeError::Connection(e.to_string()))?;
        Ok(Self {
            stream,
            read_buf: Vec::with_capacity(4096),
            next_msgid: 1,
        })
    }

    /// Invoke an arbitrary Neovim Msgpack-RPC method and await its response.
    pub async fn call(
        &mut self,
        method: &str,
        params: Vec<MsgValue>,
    ) -> Result<MsgValue, NvimBridgeError> {
        let msgid = self.next_msgid;
        self.next_msgid = self.next_msgid.saturating_add(1);

        let frame = MsgValue::Array(vec![
            MsgValue::Uint(0),
            MsgValue::Uint(msgid),
            MsgValue::Str(method.to_string()),
            MsgValue::Array(params),
        ]);
        let mut encoded = Vec::with_capacity(256);
        frame.encode(&mut encoded);
        self.stream
            .write_all(&encoded)
            .await
            .map_err(|e| NvimBridgeError::Connection(e.to_string()))?;

        loop {
            let msg = timeout(Duration::from_secs(5), self.read_frame())
                .await
                .map_err(|_| {
                    NvimBridgeError::Connection("Neovim RPC response timeout".to_string())
                })??;

            let Some(arr) = msg.as_array() else {
                continue;
            };
            // Msgpack-RPC response: [1, msgid, error, result]
            if arr.first().and_then(MsgValue::as_u64) == Some(1)
                && arr.get(1).and_then(MsgValue::as_u64) == Some(msgid)
            {
                if let Some(err) = arr.get(2)
                    && *err != MsgValue::Nil
                {
                    return Err(NvimBridgeError::Protocol(format!("neovim error: {err:?}")));
                }
                return Ok(arr.get(3).cloned().unwrap_or(MsgValue::Nil));
            }
        }
    }

    /// Capture compact active-buffer, cursor, and `vim.diagnostic.get()` LSP state.
    pub async fn fetch_context_snapshot(&mut self) -> Result<NvimContextSnapshot, NvimBridgeError> {
        let result = self
            .call(
                "nvim_exec_lua",
                vec![
                    MsgValue::Str(SNAPSHOT_LUA.to_string()),
                    MsgValue::Array(Vec::new()),
                ],
            )
            .await?;

        parse_snapshot_value(&result)
    }

    /// Send diff hunk proposals to Neovim for review/application; returns `true` if Neovim applied them.
    pub async fn propose_diff_hunks(
        &mut self,
        file: &str,
        hunks: &[DiffHunkProposal],
        auto_approve: bool,
    ) -> Result<bool, NvimBridgeError> {
        let lua_hunks: Vec<MsgValue> = hunks
            .iter()
            .map(|h| {
                MsgValue::Map(vec![
                    (
                        MsgValue::Str("file".to_string()),
                        MsgValue::Str(h.file.clone()),
                    ),
                    (
                        MsgValue::Str("start_line".to_string()),
                        MsgValue::Uint(u64::from(h.start_line)),
                    ),
                    (
                        MsgValue::Str("old_lines".to_string()),
                        MsgValue::Array(h.old_lines.iter().cloned().map(MsgValue::Str).collect()),
                    ),
                    (
                        MsgValue::Str("new_lines".to_string()),
                        MsgValue::Array(h.new_lines.iter().cloned().map(MsgValue::Str).collect()),
                    ),
                    (
                        MsgValue::Str("rationale".to_string()),
                        MsgValue::Str(h.rationale.clone()),
                    ),
                ])
            })
            .collect();

        let res = self
            .call(
                "nvim_exec_lua",
                vec![
                    MsgValue::Str(APPLY_HUNKS_LUA.to_string()),
                    MsgValue::Array(vec![
                        MsgValue::Str(file.to_string()),
                        MsgValue::Array(lua_hunks),
                        MsgValue::Bool(auto_approve),
                    ]),
                ],
            )
            .await?;

        Ok(res.as_bool().unwrap_or(false))
    }

    /// Prompt interactive approval inside Neovim (`require("wisp").on_approval` or `vim.fn.confirm`).
    pub async fn request_user_approval(
        &mut self,
        kind: &str,
        summary: &str,
        detail: &str,
    ) -> Result<bool, NvimBridgeError> {
        let res = self
            .call(
                "nvim_exec_lua",
                vec![
                    MsgValue::Str(REQUEST_APPROVAL_LUA.to_string()),
                    MsgValue::Array(vec![
                        MsgValue::Str(kind.to_string()),
                        MsgValue::Str(summary.to_string()),
                        MsgValue::Str(detail.to_string()),
                    ]),
                ],
            )
            .await?;
        Ok(res.as_bool().unwrap_or(false))
    }

    /// Trigger `:checktime` in Neovim after disk edits so open buffers reload cleanly.
    pub async fn reload_buffers(&mut self) -> Result<(), NvimBridgeError> {
        let _ = self
            .call(
                "nvim_command",
                vec![MsgValue::Str("silent! checktime".to_string())],
            )
            .await?;
        Ok(())
    }

    async fn read_frame(&mut self) -> Result<MsgValue, NvimBridgeError> {
        loop {
            match MsgValue::decode(&self.read_buf) {
                Ok((val, consumed)) => {
                    self.read_buf.drain(..consumed);
                    return Ok(val);
                }
                Err(DecodeStatus::Incomplete) => {
                    let mut tmp = [0u8; 4096];
                    let n = self
                        .stream
                        .read(&mut tmp)
                        .await
                        .map_err(|e| NvimBridgeError::Connection(e.to_string()))?;
                    if n == 0 {
                        return Err(NvimBridgeError::Connection(
                            "Neovim closed RPC socket".to_string(),
                        ));
                    }
                    self.read_buf.extend_from_slice(&tmp[..n]);
                }
                Err(status) => return Err(status.into()),
            }
        }
    }
}

#[async_trait]
impl IdeBridge for NvimRpcClient {
    fn ide_name(&self) -> &str {
        "nvim"
    }

    fn capabilities(&self) -> IdeCapabilities {
        IdeCapabilities {
            diff_review: true,
            approval_prompt: true,
            diagnostics: true,
            buffer_reload: true,
        }
    }

    async fn fetch_snapshot(&mut self) -> Result<EditorSnapshot, IdeError> {
        let snap = self.fetch_context_snapshot().await?;
        Ok(snap.into())
    }

    async fn propose_diff(
        &mut self,
        file: &str,
        hunks: &[DiffHunk],
        auto_approve: bool,
    ) -> Result<bool, IdeError> {
        let proposals: Vec<DiffHunkProposal> = hunks.iter().map(DiffHunkProposal::from).collect();
        let applied = self
            .propose_diff_hunks(file, &proposals, auto_approve)
            .await?;
        Ok(applied)
    }

    async fn request_approval(
        &mut self,
        kind: &str,
        summary: &str,
        detail: &str,
    ) -> Result<bool, IdeError> {
        let approved = self.request_user_approval(kind, summary, detail).await?;
        Ok(approved)
    }

    async fn reload_buffers(&mut self, _files: &[String]) -> Result<(), IdeError> {
        self.reload_buffers().await?;
        Ok(())
    }
}

fn parse_snapshot_value(val: &MsgValue) -> Result<NvimContextSnapshot, NvimBridgeError> {
    let cwd = val
        .map_get("cwd")
        .and_then(MsgValue::as_str)
        .unwrap_or(".")
        .to_string();
    let active_file = val
        .map_get("active_file")
        .and_then(MsgValue::as_str)
        .map(ToString::to_string);
    let filetype = val
        .map_get("filetype")
        .and_then(MsgValue::as_str)
        .map(ToString::to_string);
    let cursor_line = val
        .map_get("cursor_line")
        .and_then(MsgValue::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(1);

    let mut diagnostics = Vec::new();
    if let Some(items) = val.map_get("diagnostics").and_then(MsgValue::as_array) {
        for item in items {
            let sev = match item
                .map_get("severity")
                .and_then(MsgValue::as_u64)
                .unwrap_or(1)
            {
                1 => DiagnosticSeverity::Error,
                2 => DiagnosticSeverity::Warn,
                3 => DiagnosticSeverity::Info,
                _ => DiagnosticSeverity::Hint,
            };
            diagnostics.push(DiagnosticItem {
                file: item
                    .map_get("file")
                    .and_then(MsgValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                line: item
                    .map_get("line")
                    .and_then(MsgValue::as_u64)
                    .and_then(|n| u32::try_from(n).ok())
                    .unwrap_or(1),
                col: item
                    .map_get("col")
                    .and_then(MsgValue::as_u64)
                    .and_then(|n| u32::try_from(n).ok())
                    .unwrap_or(1),
                severity: sev,
                message: item
                    .map_get("message")
                    .and_then(MsgValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                source: item
                    .map_get("source")
                    .and_then(MsgValue::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string),
            });
        }
    }

    let selection = val.map_get("selection").and_then(|sel| {
        Some(SelectionRange {
            start_line: sel.map_get("start_line")?.as_u64()? as u32,
            start_col: sel.map_get("start_col")?.as_u64()? as u32,
            end_line: sel.map_get("end_line")?.as_u64()? as u32,
            end_col: sel.map_get("end_col")?.as_u64()? as u32,
        })
    });
    let selected_text = val
        .map_get("selected_text")
        .and_then(MsgValue::as_str)
        .map(ToString::to_string);

    Ok(NvimContextSnapshot {
        cwd,
        active_file,
        filetype,
        cursor_line,
        selection,
        selected_text,
        diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use tokio::net::UnixListener;

    use super::*;

    #[tokio::test]
    async fn rpc_client_fetches_snapshot_over_mock_unix_socket()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let dir = tempfile::TempDir::new()?;
        let sock = dir.path().join("nvim.sock");
        let listener = UnixListener::bind(&sock)?;

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await?;
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).await?;
            let (req, _) = MsgValue::decode(&buf[..n]).map_err(NvimBridgeError::from)?;
            let msgid = req
                .as_array()
                .and_then(|a| a.get(1))
                .and_then(MsgValue::as_u64)
                .unwrap_or(1);

            let snapshot_val = MsgValue::Map(vec![
                (
                    MsgValue::Str("cwd".to_string()),
                    MsgValue::Str("/repo".to_string()),
                ),
                (
                    MsgValue::Str("active_file".to_string()),
                    MsgValue::Str("/repo/src/main.rs".to_string()),
                ),
                (
                    MsgValue::Str("filetype".to_string()),
                    MsgValue::Str("rust".to_string()),
                ),
                (MsgValue::Str("cursor_line".to_string()), MsgValue::Uint(18)),
                (
                    MsgValue::Str("diagnostics".to_string()),
                    MsgValue::Array(vec![MsgValue::Map(vec![
                        (
                            MsgValue::Str("file".to_string()),
                            MsgValue::Str("/repo/src/main.rs".to_string()),
                        ),
                        (MsgValue::Str("line".to_string()), MsgValue::Uint(18)),
                        (MsgValue::Str("col".to_string()), MsgValue::Uint(5)),
                        (MsgValue::Str("severity".to_string()), MsgValue::Uint(1)),
                        (
                            MsgValue::Str("message".to_string()),
                            MsgValue::Str("mismatched types".to_string()),
                        ),
                        (
                            MsgValue::Str("source".to_string()),
                            MsgValue::Str("rust-analyzer".to_string()),
                        ),
                    ])]),
                ),
            ]);

            let resp = MsgValue::Array(vec![
                MsgValue::Uint(1),
                MsgValue::Uint(msgid),
                MsgValue::Nil,
                snapshot_val,
            ]);
            let mut out = Vec::new();
            resp.encode(&mut out);
            stream.write_all(&out).await?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let mut client = NvimRpcClient::connect(&sock).await?;
        let bridge: &mut dyn IdeBridge = &mut client;
        assert_eq!(bridge.ide_name(), "nvim");
        assert!(bridge.capabilities().diff_review);
        assert!(bridge.capabilities().approval_prompt);
        let snap = bridge.fetch_snapshot().await?;
        assert_eq!(snap.ide_name, "nvim");
        assert_eq!(snap.cwd, "/repo");
        assert_eq!(snap.active_file.as_deref(), Some("/repo/src/main.rs"));
        assert_eq!(snap.language_id.as_deref(), Some("rust"));
        assert_eq!(snap.cursor_line, 18);
        assert_eq!(snap.diagnostics.len(), 1);
        assert_eq!(
            snap.diagnostics[0].severity,
            wisp_proto::EditorDiagnosticSeverity::Error
        );
        assert_eq!(snap.diagnostics[0].message, "mismatched types");

        server.await??;
        Ok(())
    }
}
