//! `wisp child <status|release>` command handler (connect-only).

use anyhow::{Result, bail};
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_core::daemon::call_unix_stream_sync;
use wisp_proto::{ChildStatus, RpcMethod, RpcPayload, RpcRequest};

use crate::cli::ChildAction;
use crate::client::connect_existing_sync;
use crate::output::{ChildListReport, CliOutput};

pub(crate) fn cmd_child(config: &WispConfig, action: ChildAction, out: &CliOutput) -> Result<()> {
    let method = match action {
        ChildAction::Status => RpcMethod::ListChildren,
        ChildAction::Release { child_id } => RpcMethod::ReleaseChild { child_id },
    };

    let Some(stream) = connect_existing_sync(config)? else {
        return out.emit(&ChildListReport {
            daemon_running: false,
            children: Vec::new(),
        });
    };

    let req = RpcRequest::new(Uuid::new_v4().to_string(), method);
    let children: Vec<ChildStatus> = match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::Children(list) => list,
        other => bail!("unexpected child payload: {other:?}"),
    };

    out.emit(&ChildListReport {
        daemon_running: true,
        children,
    })
}
