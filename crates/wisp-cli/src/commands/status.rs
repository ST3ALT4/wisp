//! `wisp status`: daemon liveness plus loaded child models (connect-only, never spawns).

use std::time::Instant;

use anyhow::{Result, bail};
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_core::daemon::call_unix_stream_sync;
use wisp_proto::{ChildStatus, RpcMethod, RpcPayload, RpcRequest};

use crate::client::connect_existing_sync;
use crate::output::{CliOutput, StatusReport};

/// Report daemon status; with `release`, unload one child (non-empty ID) or all children first.
pub(crate) fn cmd_status(
    config: &WispConfig,
    release: Option<String>,
    out: &CliOutput,
) -> Result<()> {
    let Some(stream) = connect_existing_sync(config)? else {
        return out.emit(&StatusReport::not_running());
    };
    let started = Instant::now();
    let ping = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Ping);
    let daemon = match call_unix_stream_sync(stream, &ping, |_| Ok(()))? {
        RpcPayload::Pong(status) => *status,
        other => bail!("unexpected ping payload: {other:?}"),
    };
    let rtt_ms = started.elapsed().as_secs_f64() * 1000.0;

    let method = match release {
        Some(id) if id.is_empty() => RpcMethod::ReleaseChild { child_id: None },
        Some(id) => RpcMethod::ReleaseChild { child_id: Some(id) },
        None => RpcMethod::ListChildren,
    };
    let Some(stream) = connect_existing_sync(config)? else {
        return out.emit(&StatusReport::not_running());
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), method);
    let children: Vec<ChildStatus> = match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::Children(list) => list,
        other => bail!("unexpected child payload: {other:?}"),
    };

    out.emit(&StatusReport {
        running: true,
        rtt_ms: Some(rtt_ms),
        daemon: Some(daemon),
        children,
    })
}
