//! Unix domain socket listener loop, memory/swap watchdog, and in-process stream serving.

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;

use super::handlers::handle_connection;
use super::runtime::DaemonRuntime;
use crate::error::CoreError;
use crate::lua_bridge::apply_lua_state;
use crate::sysprobe::{
    PressureLatch, PressureLevel, classify_pressure, probe_memory_psi, probe_memory_snapshot,
};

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
    // Owner-only: anyone who can connect can run commands and edit files as this user.
    fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600))?;
    Ok(listener)
}

/// Only the user who owns the daemon (the socket file's owner) may talk to it.
fn peer_allowed(stream: &UnixStream, owner_uid: Option<u32>) -> bool {
    match (owner_uid, stream.peer_cred()) {
        (Some(owner), Ok(cred)) => cred.uid() == owner,
        // Without an owner to compare against, the 0600 socket mode is the guard.
        (None, _) => true,
        (Some(_), Err(_)) => false,
    }
}

/// Serve UDS RPC connections until `shutdown_rx` signals `true`, then remove the socket file.
pub async fn serve_until_shutdown(
    listener: UnixListener,
    runtime: Arc<DaemonRuntime>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(), CoreError> {
    // A broken init.lua stops the daemon: serving on built-in defaults would quietly run a
    // different model and profile. (`reload` keeps the last good config instead.)
    let state = runtime
        .lua_worker
        .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
        .await?;
    let prev = runtime.config.read().await.clone();
    let mut next = prev.clone();
    apply_lua_state(&mut next, &state)?;
    if let Err(err) = runtime.rebuild_providers_if_changed(&prev, &next).await {
        tracing::warn!(error = %err, "failed updating providers from Lua startup config");
    }
    *runtime.config.write().await = next;

    stop_leftovers().await;
    runtime.ensure_primary_backend_started().await;

    if runtime.config.read().await.models.warmup {
        // Best guess until a client opens a session and warms its own cwd.
        let cwd = std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        // Nobody waits for the outcome here.
        drop(super::warm::spawn_warm(
            &runtime,
            wisp_proto::WarmRequest {
                cwd,
                start: true,
                ..Default::default()
            },
        ));
    }

    spawn_memory_watchdog(Arc::clone(&runtime), shutdown_rx.clone());
    let owner_uid = fs::metadata(&runtime.socket_path).map(|m| m.uid()).ok();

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
                if !peer_allowed(&stream, owner_uid) {
                    tracing::warn!("rejected a connection from another user");
                    continue;
                }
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
    stop_leftovers().await;
    handle_connection(stream, runtime).await
}

/// Stop model servers of a wisp that crashed, before anything could take them for its own.
async fn stop_leftovers() {
    match tokio::task::spawn_blocking(crate::inference::stop_leftover_servers).await {
        Ok(0) => {}
        Ok(n) => tracing::info!("stopped {n} model server(s) left by a crashed wisp"),
        Err(e) => tracing::warn!("cannot look for leftover model servers: {e}"),
    }
}

fn spawn_memory_watchdog(rt_watch: Arc<DaemonRuntime>, mut watch_shutdown: watch::Receiver<bool>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(3));
        let mut latch = PressureLatch::default();
        // Main's slot was erased for memory; re-warm it once the pressure is gone.
        let mut rewarm_after_pressure = false;
        loop {
            tokio::select! {
                _ = watch_shutdown.changed() => {
                    if *watch_shutdown.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    rt_watch.unload_if_idle().await;
                    let mem = probe_memory_snapshot();
                    let cfg = rt_watch.config.read().await;
                    let policy = crate::sysprobe::PressurePolicy::from_config(&cfg, mem.total_mib);
                    let slot = cfg.models.primary_slot;
                    let main_gate = rt_watch.gates.for_main(&cfg);
                    drop(cfg);
                    let level = classify_pressure(&mem, probe_memory_psi(), &policy);
                    if level == PressureLevel::None
                        && std::mem::take(&mut rewarm_after_pressure)
                        && let Some(target) = rt_watch.warm.target()
                    {
                        drop(super::warm::spawn_warm(&rt_watch, target));
                    }

                    for (cid, model, reason) in rt_watch
                        .child_manager
                        .reap_idle_and_pressure(level >= PressureLevel::Stall)
                        .await
                    {
                        tracing::info!(child = %cid, model = %model, reason = %reason, "reaped child worker");
                    }

                    if latch.admit(level) == Some(PressureLevel::Critical)
                        && let Some(_permit) = main_gate.try_acquire()
                    {
                        let provider = rt_watch.primary_provider().await;
                        match provider.erase_slot(slot).await {
                            Ok(()) => {
                                rt_watch.warm.lost("memory pressure");
                                rewarm_after_pressure = true;
                                tracing::warn!(
                                    avail_mib = mem.available_mib,
                                    swap_used_mib = mem.swap_used_mib,
                                    "critical memory/swap pressure: erased primary KV slot"
                                );
                            }
                            // llama-server refuses slot actions without `--slot-save-path`.
                            Err(err) => tracing::warn!(
                                avail_mib = mem.available_mib,
                                error = %err,
                                "critical memory/swap pressure: could not erase primary KV slot"
                            ),
                        }
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn socket_is_owner_only_and_same_user_is_allowed()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("wisp.sock");
        let listener = bind_unix_socket(&path).await?;
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);

        let owner = Some(fs::metadata(&path)?.uid());
        let _client = UnixStream::connect(&path).await?;
        let (server_side, _) = listener.accept().await?;
        assert!(peer_allowed(&server_side, owner));
        let other_user = owner.map(|u| u.wrapping_add(1));
        assert!(!peer_allowed(&server_side, other_user));
        Ok(())
    }
}
