//! Daemon auto-spawning, UDS / in-process RPC client helpers, Lua setup, and stdin reading.

use std::io::{self, IsTerminal, Read};
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tokio::net::UnixStream as AsyncUnixStream;
use wisp_core::build_provider;
use wisp_core::config::{MAX_STDIN_CONTEXT_BYTES, WispConfig};
use wisp_core::daemon::{
    DaemonRuntime, call_unix_stream_replying, call_unix_stream_sync_replying, serve_single_stream,
};
use wisp_core::lua_bridge::{apply_lua_state, build_lua_runtime_config};
use wisp_core::store::EventStore;
use wisp_core::sysprobe::{probe_host_for_config, resolve_harness_cpus};
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AgentEvent, RpcMethod, RpcPayload, RpcRequest};

/// Build a single- or multi-threaded Tokio runtime matching `worker_threads`.
pub(crate) fn build_tokio_runtime(worker_threads: usize) -> Result<tokio::runtime::Runtime> {
    if worker_threads <= 1 {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed creating single-thread Tokio runtime")
    } else {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(worker_threads)
            .enable_all()
            .build()
            .context("failed creating daemon Tokio runtime")
    }
}

/// Load `init.lua` configuration overrides asynchronously into `config`.
///
/// A broken or unloadable config is reported once on stderr (defaults stay in effect)
/// instead of being silently ignored.
pub(crate) async fn apply_user_lua_setup_async(config: &mut WispConfig) {
    match try_user_lua_setup(config).await {
        Ok(()) => {}
        Err(err) => {
            // Several code paths load the config in one process; warn only once.
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!("wisp: Lua config not applied, using defaults: {err}");
            }
        }
    }
}

/// Load `init.lua` into `config`, or return why it cannot be used (`config` is then unchanged).
async fn try_user_lua_setup(config: &mut WispConfig) -> Result<()> {
    try_lua_setup_in(config, None).await
}

/// Like [`try_user_lua_setup`], plus the trusted `.wisp/init.lua` of `project` on top.
async fn try_lua_setup_in(config: &mut WispConfig, project: Option<&Path>) -> Result<()> {
    let worker = LuaWorker::new(build_lua_runtime_config(config, project, &[], false));
    let state = worker
        .load_configured_scripts_with_sys(Some(wisp_core::sysprobe::collect_lua_sys_info()))
        .await?;
    apply_lua_state(config, &state)?;
    Ok(())
}

/// Resolve `init.lua` on top of `config`, returning the raw config error if it is broken.
pub(crate) fn resolve_user_config(config: &WispConfig) -> Result<WispConfig> {
    let mut effective = config.clone();
    build_tokio_runtime(1)?.block_on(try_user_lua_setup(&mut effective))?;
    Ok(effective)
}

/// Resolve the config a run in `project` would get: `init.lua`, then its `.wisp/init.lua`.
pub(crate) fn resolve_project_config(config: &WispConfig, project: &Path) -> Result<WispConfig> {
    let mut effective = config.clone();
    build_tokio_runtime(1)?.block_on(try_lua_setup_in(&mut effective, Some(project)))?;
    Ok(effective)
}

/// Like [`resolve_user_config`], for commands that must not run on a broken config: the error
/// names the file and says how to check a fix.
pub(crate) fn require_user_config(config: &WispConfig) -> Result<WispConfig> {
    resolve_user_config(config).map_err(|err| {
        let path = config
            .sandbox
            .init_path
            .clone()
            .unwrap_or_else(wisp_core::config::default_lua_init_path);
        anyhow::anyhow!(
            "{} was not applied: {err}\nFix it, then run `wisp config check`.",
            path.display()
        )
    })
}

/// Whether the config names no model at all, so only the default local socket could answer.
pub(crate) fn has_no_model(config: &WispConfig) -> bool {
    config.model_endpoints.is_empty() && config.backend == WispConfig::baseline().backend
}

/// Next step to print when no model is configured.
pub(crate) const NO_MODEL_HINT: &str = "no model is set up yet. Run `wisp config init --force` to set one up here, or `wisp config prompt` to have your cloud AI write the config";

/// Turn a bare connection failure into the next command to run.
pub(crate) fn explain_backend_error(effective: &WispConfig, err: anyhow::Error) -> anyhow::Error {
    if !err.to_string().contains("backend transport error") {
        return err;
    }
    if has_no_model(effective) {
        return anyhow::anyhow!(NO_MODEL_HINT);
    }
    anyhow::anyhow!(
        "cannot reach the model server at {}: {err}\nCheck that it is running, then run `wisp doctor`.",
        effective.active_backend_url()
    )
}

/// Synchronously apply `init.lua` overrides for CLI commands that run without `wispd`.
pub(crate) fn apply_user_lua_setup_for_cli(config: &mut WispConfig) -> Result<()> {
    let rt = build_tokio_runtime(1)?;
    rt.block_on(apply_user_lua_setup_async(config));
    Ok(())
}

/// Connect to the running `wispd` UDS listener, optionally auto-spawning it when `auto_spawn == true`.
pub(crate) fn connect_or_spawn_sync(config: &WispConfig) -> Result<StdUnixStream> {
    let socket_path = &config.socket_path;
    if let Ok(stream) = StdUnixStream::connect(socket_path) {
        return Ok(stream);
    }
    spawn_detached_daemon(config)?;
    StdUnixStream::connect(socket_path)
        .with_context(|| format!("failed to connect to {}", socket_path.display()))
}

/// Connect directly to an already-running `wispd` daemon without auto-spawning.
pub(crate) fn connect_existing_sync(config: &WispConfig) -> Result<Option<StdUnixStream>> {
    match StdUnixStream::connect(&config.socket_path) {
        Ok(s) => Ok(Some(s)),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) =>
        {
            Ok(None)
        }
        Err(err) => Err(err).with_context(|| {
            format!(
                "failed connecting to daemon socket {}",
                config.socket_path.display()
            )
        }),
    }
}

/// Spawn `wispd` detached pinned to reserved harness CPUs and wait up to 3s for its socket.
pub(crate) fn spawn_detached_daemon(config: &WispConfig) -> Result<()> {
    let socket_path = &config.socket_path;
    if StdUnixStream::connect(socket_path).is_ok() {
        return Ok(());
    }

    let mut effective_cfg = config.clone();
    let _ = apply_user_lua_setup_for_cli(&mut effective_cfg);
    let host = probe_host_for_config(&effective_cfg);
    let harness_cpus = resolve_harness_cpus(&host, &effective_cfg);
    let exe = std::env::current_exe().context("cannot locate current wisp executable")?;
    let mut cmd: Command =
        wisp_core::sysprobe::build_pinned_command(exe.as_os_str(), &harness_cpus);
    // Own process group: Ctrl-C in the terminal goes to the foreground group, and must stop
    // only the CLI, never the shared background daemon (and its loaded models).
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    cmd.args(["daemon", "start"])
        .env("WISP_PINNED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("failed to spawn detached wisp daemon")?;

    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if StdUnixStream::connect(socket_path).is_ok() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    bail!(
        "timed out waiting for wisp daemon socket at {}",
        socket_path.display()
    );
}

/// Construct an in-process [`DaemonRuntime`] (used by `--no-daemon`).
pub(crate) async fn build_inprocess_runtime(
    effective_cfg: WispConfig,
) -> Result<Arc<DaemonRuntime>> {
    let provider = build_provider(&effective_cfg)?;
    let store = EventStore::open(&effective_cfg.db_path)?;
    let socket_path = effective_cfg.socket_path.clone();
    Ok(Arc::new(DaemonRuntime::new(
        effective_cfg,
        provider,
        store,
        socket_path,
    )))
}

/// Execute an RPC request against `wispd` or an in-process `--no-daemon` stream.
///
/// `on_event` may return a reply (an approval answer) to send back on the connection.
pub(crate) fn execute_streaming_rpc<F>(
    config: &WispConfig,
    req: &RpcRequest,
    no_daemon: bool,
    mut on_event: F,
) -> Result<RpcPayload>
where
    F: FnMut(AgentEvent) -> Result<Option<RpcMethod>>,
{
    if no_daemon {
        let rt = build_tokio_runtime(1)?;
        rt.block_on(async {
            let mut effective_cfg = config.clone();
            apply_user_lua_setup_async(&mut effective_cfg).await;
            let (client_stream, server_stream) = AsyncUnixStream::pair()?;
            let runtime = build_inprocess_runtime(effective_cfg).await?;
            tokio::spawn(async move {
                let _ = serve_single_stream(server_stream, runtime).await;
            });
            call_unix_stream_replying(client_stream, req, |ev| {
                on_event(ev).map_err(|e| wisp_core::error::CoreError::Inference(e.to_string()))
            })
            .await
            .map_err(anyhow::Error::from)
        })
    } else {
        let stream = connect_or_spawn_sync(config)?;
        call_unix_stream_sync_replying(stream, req, |ev| {
            on_event(ev).map_err(|e| wisp_core::error::CoreError::Inference(e.to_string()))
        })
        .map_err(anyhow::Error::from)
    }
}

/// Resolve prompt parts plus optional bounded stdin context (`<= 256 KiB`).
pub(crate) fn resolve_prompt_and_stdin(
    prompt_parts: Vec<String>,
    no_stdin: bool,
) -> Result<(String, Option<String>)> {
    let stdin_context = if no_stdin || io::stdin().is_terminal() {
        None
    } else {
        read_bounded_stdin()?
    };

    let mut prompt = prompt_parts.join(" ").trim().to_string();
    let mut context = stdin_context;
    if prompt.is_empty() {
        if let Some(piped) = context.take() {
            prompt = piped;
        } else {
            bail!("prompt is required (pass arguments or pipe input via stdin)");
        }
    }
    Ok((prompt, context))
}

/// Return current working directory string with `.` fallback.
pub(crate) fn current_cwd_string() -> String {
    std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string())
}

fn read_bounded_stdin() -> Result<Option<String>> {
    let mut buf = Vec::new();
    let limit = u64::try_from(MAX_STDIN_CONTEXT_BYTES).unwrap_or(256 * 1024);
    io::stdin()
        .take(limit + 1)
        .read_to_end(&mut buf)
        .context("failed reading stdin")?;
    let truncated = buf.len() > MAX_STDIN_CONTEXT_BYTES;
    if truncated {
        buf.truncate(MAX_STDIN_CONTEXT_BYTES);
    }
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        text.push_str("\n[truncated stdin context at 256 KiB]");
    }
    if text.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(text))
    }
}
