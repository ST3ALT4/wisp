//! `wisp warm`: prefill main's KV prefix for this directory, or report whether it is warm.
//!
//! Editors call it when a chat opens so the first turn does not pay the prefill.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::Serialize;
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_core::daemon::call_unix_stream_sync;
use wisp_proto::{KvPrefixStatus, RpcMethod, RpcPayload, RpcRequest, WarmRequest};

use crate::client::{connect_or_spawn_sync, current_cwd_string};
use crate::output::{CliOutput, Renderable};
use crate::ui::UiContext;

/// Ask the daemon to warm (`start`) or just report main's KV prefix for a session in the cwd.
pub(crate) fn request_warm(
    config: &WispConfig,
    start: bool,
    read_only: bool,
    roles: BTreeMap<String, String>,
) -> Result<KvPrefixStatus> {
    let stream = connect_or_spawn_sync(config)?;
    let req = RpcRequest::new(
        Uuid::new_v4().to_string(),
        RpcMethod::Warm(WarmRequest {
            cwd: current_cwd_string(),
            read_only,
            roles,
            start,
        }),
    );
    match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::KvPrefix(status) => Ok(status),
        other => bail!("unexpected warm payload: {other:?}"),
    }
}

/// `wisp warm`.
pub(crate) fn cmd_warm(
    config: &WispConfig,
    status_only: bool,
    plan: bool,
    roles: Vec<(String, String)>,
    out: &CliOutput,
) -> Result<()> {
    let status = request_warm(config, !status_only, plan, roles.into_iter().collect())?;
    out.emit(&WarmView(status))
}

#[derive(Serialize)]
#[serde(transparent)]
struct WarmView(KvPrefixStatus);

impl Renderable for WarmView {
    fn render_human(&self, ui: &UiContext) -> String {
        format!("kv prefix  {}", ui.kv_prefix_text(&self.0))
    }
}
