//! Unix domain socket listener loop, memory/swap watchdog, and in-process stream serving.

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use wisp_lua::HookEvent;
use wisp_lua::runtime::NoopSdkHandler;
use wisp_proto::MemorySnapshot;

use super::handlers::handle_connection;
use super::runtime::DaemonRuntime;
use crate::error::CoreError;
use crate::lua_bridge::apply_lua_state;
use crate::pressure::PressurePlan;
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

/// Serve UDS RPC connections until `shutdown_rx` signals `true` or a client asks to stop, then
/// remove the socket file and stop the model servers. Preloaded models load meanwhile.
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
    let provider = if prev.backend == next.backend {
        Some(runtime.primary_provider().await)
    } else {
        crate::build_provider(&next)
            .inspect_err(|e| tracing::warn!(error = %e, "cannot use the main model's backend"))
            .ok()
    };
    runtime.start_with(next, provider).await;
    runtime.claim_socket();

    // Taken before the first request can come, so that none starts a server of its own.
    if let Some(models) = runtime.take_models() {
        runtime.spawn_loading(models, false);
    }
    spawn_memory_watchdog(Arc::clone(&runtime));
    let owner_uid = fs::metadata(&runtime.socket_path).map(|m| m.uid()).ok();

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            () = runtime.life.stopping() => {
                tracing::info!("shutdown requested over RPC");
                break;
            }
            accepted = listener.accept() => {
                let stream = match accepted {
                    Ok((stream, _)) => stream,
                    // Such as no file descriptor left: the sessions that run may free some.
                    Err(e) => {
                        tracing::warn!("cannot accept a connection: {e}");
                        tokio::time::sleep(ACCEPT_PAUSE).await;
                        continue;
                    }
                };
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

    shut_down(listener, &runtime).await;
    Ok(())
}

/// Pause after a failed accept, which would fail again at once.
const ACCEPT_PAUSE: Duration = Duration::from_millis(100);

/// End the sessions, then the model servers. The next daemon can take the socket at once; it
/// should wait for the answer to `Shutdown` before it loads the same models.
async fn shut_down(listener: UnixListener, runtime: &DaemonRuntime) {
    const SESSIONS_END: Duration = Duration::from_secs(3);
    const REPLIES_SENT: Duration = Duration::from_secs(1);

    runtime.life.stop();
    runtime.release_socket();
    drop(listener);
    if tokio::time::timeout(SESSIONS_END, runtime.life.idle())
        .await
        .is_err()
    {
        tracing::warn!("some sessions did not end in time");
    }
    let servers = async {
        tokio::join!(
            runtime.child_manager.shutdown_all(),
            runtime.stop_managed_servers()
        );
    };
    if tokio::time::timeout(SERVERS_STOP, servers).await.is_err() {
        tracing::warn!("some model servers did not stop in time; killing them");
    }
    runtime.life.set_stopped();
    // A client that does not read must not keep the process alive.
    let _ = tokio::time::timeout(REPLIES_SENT, runtime.life.replied()).await;
}

/// Longest a stopping daemon waits for its model servers.
const SERVERS_STOP: Duration = Duration::from_secs(10);

/// Longest a `Shutdown` waits for its answer: more than all steps of the end together.
pub(super) const SHUTDOWN_WAIT: Duration = Duration::from_secs(20);

/// Serve a single connected Unix socket stream (used by `--no-daemon` in-process mode).
pub async fn serve_single_stream(
    stream: UnixStream,
    runtime: Arc<DaemonRuntime>,
) -> Result<(), CoreError> {
    stop_leftovers().await;
    handle_connection(stream, runtime).await
}

/// Stop model servers of a wisp that crashed, before anything could take them for its own.
pub(super) async fn stop_leftovers() {
    match tokio::task::spawn_blocking(crate::inference::stop_leftover_servers).await {
        Ok(0) => {}
        Ok(n) => tracing::info!("stopped {n} model server(s) left by a crashed wisp"),
        Err(e) => tracing::warn!("cannot look for leftover model servers: {e}"),
    }
}

/// The plan for a new pressure episode between runs, after asking `on_memory_pressure`.
async fn pressure_plan(
    rt: &DaemonRuntime,
    level: PressureLevel,
    mem: &MemorySnapshot,
    floor_mib: u64,
) -> PressurePlan {
    // The hook may wait behind one that is waiting for a model; memory cannot.
    const HOOK_WAIT: Duration = Duration::from_secs(2);
    let mut plan = PressurePlan::for_level(level, 0);
    (plan.max_ctx, plan.compact) = (None, false);
    let payload = plan.payload(level, mem, floor_mib, None);
    let asked = rt
        .lua_worker
        .call_hook(HookEvent::OnMemoryPressure, payload, &NoopSdkHandler);
    let problem = match tokio::time::timeout(HOOK_WAIT, asked).await {
        Ok(Ok(Some(answer))) => plan.apply(&answer).err(),
        Ok(Ok(None)) => None,
        Ok(Err(e)) => Some(e.to_string()),
        Err(_) => Some("no answer in time".to_string()),
    };
    if let Some(problem) = problem {
        tracing::warn!("on_memory_pressure: {problem}; using the default plan");
    }
    plan
}

fn spawn_memory_watchdog(rt_watch: Arc<DaemonRuntime>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(3));
        let mut latch = PressureLatch::default();
        let mut plan = PressurePlan::default();
        // Main's slot was erased for memory; re-warm it once the pressure is gone.
        let mut rewarm_after_pressure = false;
        loop {
            tokio::select! {
                () = rt_watch.life.stopping() => break,
                _ = interval.tick() => {
                    rt_watch.apply_postponed_reload().await;
                    rt_watch.unload_if_idle().await;
                    let mem = probe_memory_snapshot();
                    let cfg = rt_watch.config.read().await;
                    let policy = crate::sysprobe::PressurePolicy::from_config(&cfg, mem.total_mib);
                    let slot = cfg.models.primary_slot;
                    let main_gate = rt_watch.gates.for_main(&cfg);
                    // Its slot takes no memory of this machine.
                    let remote_main = cfg.backend.is_remote();
                    drop(cfg);
                    let level = classify_pressure(&mem, probe_memory_psi(), &policy);
                    let admitted = latch.admit(level);
                    if let Some(level) = admitted {
                        plan = pressure_plan(&rt_watch, level, &mem, policy.floor_mib).await;
                        plan.erase_slot &= !remote_main;
                    }
                    if level == PressureLevel::None
                        && std::mem::take(&mut rewarm_after_pressure)
                        && let Some(target) = rt_watch.warm.target()
                    {
                        drop(super::warm::spawn_warm(&rt_watch, target));
                    }

                    for (cid, model, reason) in rt_watch
                        .child_manager
                        .reap_idle_and_pressure(level >= PressureLevel::Stall && plan.unload_idle)
                        .await
                    {
                        tracing::info!(child = %cid, model = %model, reason = %reason, "reaped child worker");
                    }

                    if admitted.is_some()
                        && plan.erase_slot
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
                                    "memory pressure: erased primary KV slot"
                                );
                            }
                            // llama-server refuses slot actions without `--slot-save-path`.
                            Err(err) => tracing::warn!(
                                avail_mib = mem.available_mib,
                                error = %err,
                                "memory pressure: could not erase primary KV slot"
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
