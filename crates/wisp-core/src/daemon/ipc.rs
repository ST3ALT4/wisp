//! Synchronous and asynchronous Unix Domain Socket NDJSON client/server framing helpers.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream as StdUnixStream;

use futures_util::{SinkExt, StreamExt};
use tokio::net::UnixStream;
use tokio_util::codec::{Framed, LinesCodec};
use wisp_proto::{AgentEvent, MAX_RPC_LINE_BYTES, RpcMethod, RpcPayload, RpcRequest, RpcResponse};

use crate::error::CoreError;

/// Send one RPC request over a synchronous `std::os::unix::net::UnixStream` (zero Tokio threads).
pub fn call_unix_stream_sync<F>(
    stream: StdUnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    call_unix_stream_sync_replying(stream, request, |ev| on_event(ev).map(|()| None))
}

/// Like [`call_unix_stream_sync`], but `on_event` may return a reply (such as
/// [`RpcMethod::ApprovalReply`]) that is written back on the same connection.
pub fn call_unix_stream_sync_replying<F>(
    mut stream: StdUnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<Option<RpcMethod>, CoreError>,
{
    let raw = serde_json::to_string(request)?;
    write_line_sync(&mut stream, &raw)?;
    let mut writer = stream
        .try_clone()
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        let n = (&mut reader)
            .take(MAX_RPC_LINE_BYTES as u64 + 1)
            .read_line(&mut line)
            .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_RPC_LINE_BYTES {
            return Err(CoreError::Inference(format!(
                "RPC response exceeded {MAX_RPC_LINE_BYTES} bytes"
            )));
        }
        if line.trim().is_empty() {
            continue;
        }
        let resp: RpcResponse = serde_json::from_str(&line)?;
        match resp {
            RpcResponse::Event { event, .. } => {
                if let Some(reply) = on_event(event)? {
                    let raw = serde_json::to_string(&RpcRequest::new(request.id.clone(), reply))?;
                    write_line_sync(&mut writer, &raw)?;
                }
            }
            RpcResponse::Result { payload, .. } => return Ok(payload),
            RpcResponse::Error { code, message, .. } => return Err(remote_error(&code, message)),
        }
    }

    Err(CoreError::DaemonUnavailable(
        "daemon closed connection before sending terminal result".to_string(),
    ))
}

/// The error a daemon answered with. The ones a client may act on keep their type.
fn remote_error(code: &str, message: String) -> CoreError {
    match code {
        "busy" => CoreError::Busy(message),
        "daemon_unavailable" => {
            let prefix = CoreError::DaemonUnavailable(String::new()).to_string();
            let why = message.strip_prefix(&prefix).unwrap_or(&message);
            CoreError::DaemonUnavailable(why.to_string())
        }
        // A daemon from before `wisp daemon stop` was part of its message.
        VERSION_MISMATCH if !message.contains(RESTART_ADVICE) => CoreError::Remote(format!(
            "{message}: the running daemon is of another wisp version; {RESTART_ADVICE}"
        )),
        _ => CoreError::Remote(message),
    }
}

/// Error code for a request of another protocol version.
pub(super) const VERSION_MISMATCH: &str = "version_mismatch";

/// What to do about [`VERSION_MISMATCH`].
pub(super) const RESTART_ADVICE: &str =
    "run `wisp daemon stop`; the next command starts the right one";

fn write_line_sync(stream: &mut StdUnixStream, line: &str) -> Result<(), CoreError> {
    let io = |e: std::io::Error| CoreError::DaemonUnavailable(e.to_string());
    stream.write_all(line.as_bytes()).map_err(io)?;
    stream.write_all(b"\n").map_err(io)?;
    stream.flush().map_err(io)
}

/// Send one RPC request over an existing async `UnixStream`, forwarding streaming events to `on_event`.
#[cfg(test)]
pub async fn call_unix_stream<F>(
    stream: UnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    call_unix_stream_replying(stream, request, |ev| on_event(ev).map(|()| None)).await
}

/// Send one RPC request over an async `UnixStream`. `on_event` may return a reply that is written back on the
/// same connection (used for [`RpcMethod::ApprovalReply`]).
pub async fn call_unix_stream_replying<F>(
    stream: UnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<Option<RpcMethod>, CoreError>,
{
    let mut framed = Framed::new(stream, LinesCodec::new_with_max_length(MAX_RPC_LINE_BYTES));
    let raw = serde_json::to_string(request)?;
    framed
        .send(raw)
        .await
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;

    while let Some(line_res) = framed.next().await {
        let line = line_res.map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
        let resp: RpcResponse = serde_json::from_str(&line)?;
        match resp {
            RpcResponse::Event { event, .. } => {
                if let Some(reply) = on_event(event)? {
                    let raw = serde_json::to_string(&RpcRequest::new(request.id.clone(), reply))?;
                    framed
                        .send(raw)
                        .await
                        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
                }
            }
            RpcResponse::Result { payload, .. } => return Ok(payload),
            RpcResponse::Error { code, message, .. } => return Err(remote_error(&code, message)),
        }
    }

    Err(CoreError::DaemonUnavailable(
        "daemon closed connection before sending terminal result".to_string(),
    ))
}

pub(super) async fn send_error(
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    err: &CoreError,
) -> Result<(), CoreError> {
    send_frame(
        framed,
        &RpcResponse::Error {
            id: req_id.to_string(),
            code: err.code().to_string(),
            message: err.to_string(),
        },
    )
    .await
}

pub(super) async fn send_frame(
    framed: &mut Framed<UnixStream, LinesCodec>,
    resp: &RpcResponse,
) -> Result<(), CoreError> {
    let line = serde_json::to_string(resp)?;
    framed
        .send(line)
        .await
        .map_err(|e| CoreError::Io(std::io::Error::other(e.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_daemon_error_keeps_its_meaning() {
        let sent = CoreError::DaemonUnavailable("stopping".to_string());
        let got = remote_error(sent.code(), sent.to_string());
        assert!(matches!(got, CoreError::DaemonUnavailable(why) if why == "stopping"));
        let got = remote_error("busy", "in use".to_string());
        assert_eq!((got.code(), got.to_string().as_str()), ("busy", "in use"));

        let old = "expected protocol version 1, got 2".to_string();
        let got = remote_error(VERSION_MISMATCH, old).to_string();
        assert!(got.contains("wisp daemon stop"), "{got}");
        assert_eq!(remote_error(VERSION_MISMATCH, got.clone()).to_string(), got);
    }
}
