//! Synchronous and asynchronous Unix Domain Socket NDJSON client/server framing helpers.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream as StdUnixStream;

use futures_util::{SinkExt, StreamExt};
use tokio::net::UnixStream;
use tokio_util::codec::{Framed, LinesCodec};
use wisp_proto::{AgentEvent, MAX_RPC_LINE_BYTES, RpcPayload, RpcRequest, RpcResponse};

use crate::error::CoreError;

/// Send one RPC request over a synchronous `std::os::unix::net::UnixStream` (zero Tokio threads).
pub fn call_unix_stream_sync<F>(
    mut stream: StdUnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let raw = serde_json::to_string(request)?;
    stream
        .write_all(raw.as_bytes())
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
    stream
        .write_all(b"\n")
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
    stream
        .flush()
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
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
            RpcResponse::Event { event, .. } => on_event(event)?,
            RpcResponse::Result { payload, .. } => return Ok(payload),
            RpcResponse::Error { code, message, .. } => {
                return Err(CoreError::Inference(format!("{code}: {message}")));
            }
        }
    }

    Err(CoreError::DaemonUnavailable(
        "daemon closed connection before sending terminal result".to_string(),
    ))
}

/// Send one RPC request over an existing async `UnixStream`, forwarding streaming events to `on_event`.
pub async fn call_unix_stream<F>(
    stream: UnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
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
            RpcResponse::Event { event, .. } => on_event(event)?,
            RpcResponse::Result { payload, .. } => return Ok(payload),
            RpcResponse::Error { code, message, .. } => {
                return Err(CoreError::Inference(format!("{code}: {message}")));
            }
        }
    }

    Err(CoreError::DaemonUnavailable(
        "daemon closed connection before sending terminal result".to_string(),
    ))
}

pub(super) async fn send_event(
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    event: &AgentEvent,
) -> Result<(), CoreError> {
    send_frame(
        framed,
        &RpcResponse::Event {
            id: req_id.to_string(),
            event: event.clone(),
        },
    )
    .await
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
