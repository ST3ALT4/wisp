//! `wisp daemon start|stop|reload` command handlers.

use std::io::{self, IsTerminal};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;
use uuid::Uuid;
use wisp_core::build_provider;
use wisp_core::config::WispConfig;
use wisp_core::daemon::{
    DaemonRuntime, bind_unix_socket, call_unix_stream_sync, serve_until_shutdown,
};
use wisp_core::store::EventStore;
use wisp_core::sysprobe::{
    build_pinned_command, current_cpu_affinity_matches, probe_host_for_config, resolve_harness_cpus,
};
use wisp_proto::{AgentEvent, RpcMethod, RpcPayload, RpcRequest};

use crate::client::{
    apply_user_lua_setup_for_cli, build_tokio_runtime, connect_existing_sync, connect_or_spawn_sync,
};
use crate::output::{CliOutput, DaemonDetachedReport, DaemonStopReport, ReloadReport};

pub(crate) fn cmd_daemon_start(
    mut config: WispConfig,
    detach: bool,
    out: &CliOutput,
) -> Result<()> {
    if detach {
        drop(connect_or_spawn_sync(&config)?);
        return out.emit(&DaemonDetachedReport {
            status: "listening",
            socket: config.socket_path.display().to_string(),
        });
    }
    // Editor completion follows upgrades: rewrite `lua/wisp_meta.lua` if this build changed it.
    let init_path = config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(wisp_core::config::default_lua_init_path);
    let _ = wisp_core::config::refresh_luals_support(&init_path);
    apply_user_lua_setup_for_cli(&mut config)?;
    maybe_reexec_pinned_daemon(&config)?;
    init_daemon_tracing();
    run_daemon(config)
}

pub(crate) fn cmd_daemon_stop(config: &WispConfig, out: &CliOutput) -> Result<()> {
    let Some(stream) = connect_existing_sync(config)? else {
        return out.emit(&DaemonStopReport { stopped: false });
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Shutdown);
    match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::ShuttingDown => out.emit(&DaemonStopReport { stopped: true }),
        other => bail!("unexpected shutdown payload: {other:?}"),
    }
}

pub(crate) fn cmd_reload(config: &WispConfig, out: &CliOutput) -> Result<()> {
    let Some(stream) = connect_existing_sync(config)? else {
        bail!(
            "daemon not running at {} (start it with `wisp daemon start --detach`)",
            config.socket_path.display()
        );
    };
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::ReloadLua);
    let on_event = |ev| {
        if let AgentEvent::Notice { text, .. } = ev {
            notedln!("{text}");
        }
        Ok(())
    };
    match call_unix_stream_sync(stream, &req, on_event)? {
        RpcPayload::Reloaded {
            hooks,
            tools,
            harnesses,
        } => out.emit(&ReloadReport {
            hooks,
            tools,
            harnesses,
        }),
        other => bail!("unexpected reload payload: {other:?}"),
    }
}

fn init_daemon_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .with_ansi(io::stderr().is_terminal())
        .try_init();
}

fn maybe_reexec_pinned_daemon(config: &WispConfig) -> Result<()> {
    if std::env::var_os("WISP_PINNED").is_some() {
        return Ok(());
    }
    let host = probe_host_for_config(config);
    let harness_cpus = resolve_harness_cpus(&host, config);
    if harness_cpus.is_empty() || current_cpu_affinity_matches(&harness_cpus) {
        return Ok(());
    }
    let exe = std::env::current_exe().context("cannot locate current wisp executable")?;
    let mut cmd = build_pinned_command(exe.as_os_str(), &harness_cpus);
    cmd.args(["daemon", "start"]).env("WISP_PINNED", "1");
    let status = cmd.status().context("failed to launch pinned daemon")?;
    std::process::exit(status.code().unwrap_or(0));
}

fn run_daemon(config: WispConfig) -> Result<()> {
    let rt = build_tokio_runtime(config.daemon_worker_threads())?;
    rt.block_on(async move {
        let provider =
            build_provider(&config).context("failed to initialize inference provider")?;
        let store = EventStore::open(&config.db_path).context("failed to open plain-text store")?;
        let socket_path = config.socket_path.clone();
        let listener = bind_unix_socket(&socket_path)
            .await
            .context("failed to bind daemon Unix socket")?;
        let runtime = Arc::new(DaemonRuntime::new(
            config,
            provider,
            store,
            socket_path.clone(),
        ));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        tracing::info!(socket = %socket_path.display(), "wispd started");

        tokio::spawn(async move {
            wait_for_shutdown_signal().await;
            let _ = shutdown_tx.send(true);
        });

        serve_until_shutdown(listener, runtime, shutdown_rx)
            .await
            .context("daemon server failed")?;
        Ok(())
    })
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}
