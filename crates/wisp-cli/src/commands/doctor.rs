//! `wisp doctor` diagnostic report handler.

use anyhow::{Result, bail};
use uuid::Uuid;
use wisp_core::config::WispConfig;
use wisp_core::daemon::call_unix_stream_sync;
use wisp_proto::{DoctorReport, RpcMethod, RpcPayload, RpcRequest};

use crate::client::{
    apply_user_lua_setup_for_cli, build_inprocess_runtime, build_tokio_runtime,
    connect_or_spawn_sync,
};
use crate::output::{CliOutput, DoctorView};

pub(crate) fn cmd_doctor(config: &WispConfig, no_daemon: bool, out: &CliOutput) -> Result<()> {
    let mut effective_cfg = config.clone();
    let report = if no_daemon {
        let _ = apply_user_lua_setup_for_cli(&mut effective_cfg);
        let rt = build_tokio_runtime(1)?;
        rt.block_on(async {
            let runtime = build_inprocess_runtime(effective_cfg.clone()).await?;
            let _ = runtime.reload_lua_and_conf().await;
            Ok::<DoctorReport, anyhow::Error>(runtime.build_doctor_report().await)
        })?
    } else {
        let stream = connect_or_spawn_sync(config, true)?;
        let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Doctor);
        match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
            RpcPayload::Doctor(report) => *report,
            other => bail!("unexpected doctor payload: {other:?}"),
        }
    };

    out.emit(&DoctorView {
        config: &effective_cfg,
        report: &report,
    })
}
