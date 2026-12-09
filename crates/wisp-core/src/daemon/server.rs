//! Unix domain socket listener loop, memory/swap watchdog, and in-process stream serving.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use wisp_proto::WarmupMode;

use super::handlers::handle_connection;
use super::runtime::DaemonRuntime;
use crate::error::CoreError;
use crate::lua_bridge::apply_lua_state;
use crate::sysprobe::probe_memory_snapshot;

/// Bind a Unix Domain Socket listener, cleaning up stale sockets from crashed daemons.
pub async fn bind_unix_socket(socket_path: &Path) -> Result<UnixListener, CoreError> {
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    if socket_path.exists() {
        if UnixStream::connect(socket_path).await.is_ok() {
            return Err(CoreError::DaemonUnavailable(format!(
                "another daemon is already listening on {}",
                socket_path.display()
            )));
        }
        fs::remove_file(socket_path)?;
    }

    let listener = UnixListener::bind(socket_path)?;
    Ok(listener)
}

/// Serve UDS RPC connections until `shutdown_rx` signals `true`, then remove the socket file.
pub async fn serve_until_shutdown(
    listener: UnixListener,
    runtime: Arc<DaemonRuntime>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(), CoreError> {
    match runtime
        .lua_worker
        .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
        .await
    {
        Ok(state) => {
            let prev = runtime.config.read().await.clone();
            let mut next = prev.clone();
            if let Err(err) = apply_lua_state(&mut next, &state) {
                tracing::warn!(error = %err, "invalid Lua startup config");
            } else {
                if let Err(err) = runtime.rebuild_providers_if_changed(&prev, &next).await {
                    tracing::warn!(error = %err, "failed updating providers from Lua startup config");
                }
                *runtime.config.write().await = next;
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed loading Lua startup config");
        }
    }

    runtime.ensure_primary_backend_started().await;

    if runtime.config.read().await.models.warmup != WarmupMode::Off {
        let rt_warm = Arc::clone(&runtime);
        tokio::spawn(async move {
            rt_warm.run_startup_warmup().await;
        });
    }

    spawn_memory_watchdog(Arc::clone(&runtime), shutdown_rx.clone());

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            () = runtime.shutdown_signal.notified() => {
                tracing::info!("shutdown requested over RPC");
                break;
            }
            accepted = listener.accept() => {
                let (stream, _) = accepted?;
                let rt = Arc::clone(&runtime);
                let Ok(permit) = Arc::clone(&rt.conn_semaphore).try_acquire_owned() else {
                    tracing::warn!("connection limit reached; rejecting client");
                    continue;
                };
                tokio::spawn(async move {
                    let _permit = permit;
                    if let Err(err) = handle_connection(stream, rt).await {
                        tracing::debug!(error = %err, "client connection closed with error");
                    }
                });
            }
        }
    }

    runtime.child_manager.shutdown_all().await;
    if runtime.socket_path.exists() {
        let _ = fs::remove_file(&runtime.socket_path);
    }
    Ok(())
}

/// Serve a single connected Unix socket stream (used by `--no-daemon` in-process mode).
pub async fn serve_single_stream(
    stream: UnixStream,
    runtime: Arc<DaemonRuntime>,
) -> Result<(), CoreError> {
    handle_connection(stream, runtime).await
}

fn spawn_memory_watchdog(rt_watch: Arc<DaemonRuntime>, mut watch_shutdown: watch::Receiver<bool>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(3));
        loop {
            tokio::select! {
                _ = watch_shutdown.changed() => {
                    if *watch_shutdown.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    let mem = probe_memory_snapshot();
                    let cfg = rt_watch.config.read().await;
                    let floor = cfg.effective_min_avail_ram_mib(mem.total_mib);
                    let critical_ram = mem.available_mib > 0 && mem.available_mib < floor.saturating_sub(512).max(1024);
                    let swap_crit = cfg.resources.max_swap_used_mib > 0
                        && mem.swap_used_mib > cfg.resources.max_swap_used_mib * 2;
                    let slot = cfg.models.primary_slot;
                    drop(cfg);

                    for (cid, model, reason) in rt_watch
                        .child_manager
                        .reap_idle_and_pressure(critical_ram || swap_crit)
                        .await
                    {
                        tracing::info!(child = %cid, model = %model, reason = %reason, "reaped child worker");
                    }

                    if (critical_ram || swap_crit)
                        && let Ok(_permit) = rt_watch.gates.main.try_acquire()
                    {
                        let provider = rt_watch.primary_provider().await;
                        let _ = provider.erase_slot(slot).await;
                        tracing::warn!(
                            avail_mib = mem.available_mib,
                            swap_used_mib = mem.swap_used_mib,
                            "critical memory/swap pressure: erased primary KV slot"
                        );
                    }
                }
            }
        }
    });
}
