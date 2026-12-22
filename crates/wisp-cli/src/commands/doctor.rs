//! `wisp doctor` diagnostic report handler.

use anyhow::{Result, bail};
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_core::daemon::call_unix_stream_sync;
use wisp_proto::{DoctorReport, RpcMethod, RpcPayload, RpcRequest};

use crate::client::{
    build_inprocess_runtime, build_tokio_runtime, connect_or_spawn_sync, require_user_config,
};
use crate::output::{CliOutput, DoctorView};

pub(crate) fn cmd_doctor(config: &WispConfig, no_daemon: bool, out: &CliOutput) -> Result<()> {
    let mut effective_cfg = config.clone();
    // Report on the defaults when init.lua is broken, but still fail at the end.
    let config_error = match require_user_config(config) {
        Ok(cfg) => {
            effective_cfg = cfg;
            None
        }
        Err(err) => Some(err),
    };
    // A daemon cannot start on a broken config, so report from this process then.
    let report = if no_daemon || config_error.is_some() {
        let rt = build_tokio_runtime(1)?;
        rt.block_on(async {
            let runtime = build_inprocess_runtime(effective_cfg.clone()).await?;
            let _ = runtime.reload_lua().await;
            Ok::<DoctorReport, anyhow::Error>(runtime.build_doctor_report().await)
        })?
    } else {
        let stream = connect_or_spawn_sync(config)?;
        let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Doctor);
        match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
            RpcPayload::Doctor(report) => *report,
            other => bail!("unexpected doctor payload: {other:?}"),
        }
    };

    out.emit(&DoctorView {
        config: &effective_cfg,
        report: &report,
    })?;
    match config_error {
        Some(err) => Err(err),
        None => Ok(()),
    }
}
