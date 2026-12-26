//! Daemon auto-spawning, UDS / in-process RPC client helpers, Lua setup, and stdin reading.

use std::fs;
use std::io::{self, IsTerminal, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tokio::net::UnixStream as AsyncUnixStream;
use uuid::Uuid;
use wisp_core::build_provider;
use wisp_core::config::{
    MAX_STDIN_CONTEXT_BYTES, WispConfig, default_socket_path, default_state_dir,
};
use wisp_core::daemon::{
    DaemonRuntime, build_id, call_unix_stream_replying, call_unix_stream_sync,
    call_unix_stream_sync_replying, serve_single_stream,
};
use wisp_core::error::CoreError;
use wisp_core::lua_bridge::{apply_lua_state, build_lua_runtime_config};
use wisp_core::store::EventStore;
use wisp_core::sysprobe::{probe_host_for_config, resolve_harness_cpus};
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AgentEvent, RpcMethod, RpcPayload, RpcRequest};

use crate::started::{Started, create_private};

/// How long a daemon that is still running may take to open its socket; slow machines need more
/// than a moment. One that stops is reported at once.
const DAEMON_START_TIMEOUT: Duration = Duration::from_secs(30);
/// After this long, say that wisp is waiting for stdin.
const STDIN_HINT_DELAY: Duration = Duration::from_secs(2);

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
/// A broken config is an error: running on built-in defaults instead would quietly use a
/// different model, socket and machine mode than the user wrote.
pub(crate) async fn apply_user_lua_setup_async(config: &mut WispConfig) -> Result<()> {
    let path = init_path_of(config);
    try_user_lua_setup(config).await.with_context(|| {
        format!(
            "{} was not applied. Fix it, then run `wisp config check`",
            path.display()
        )
    })
}

fn init_path_of(config: &WispConfig) -> PathBuf {
    config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(wisp_core::config::default_lua_init_path)
}

/// Load `init.lua` into `config`, or return why it cannot be used (`config` is then unchanged).
async fn try_user_lua_setup(config: &mut WispConfig) -> Result<()> {
    try_lua_setup_in(config, None).await
}

/// Like [`try_user_lua_setup`], plus the trusted `.wisp/init.lua` of `project` on top.
async fn try_lua_setup_in(config: &mut WispConfig, project: Option<&Path>) -> Result<()> {
    let worker = LuaWorker::new(build_lua_runtime_config(config, project));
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
    let mut effective = config.clone();
    apply_user_lua_setup_for_cli(&mut effective)?;
    Ok(effective)
}

/// Turn a bare connection failure into the next command to run.
pub(crate) fn explain_backend_error(effective: &WispConfig, err: anyhow::Error) -> anyhow::Error {
    if !err.to_string().contains("backend transport error") {
        return err;
    }
    if let Some(hint) = effective.missing_model_message() {
        return anyhow::anyhow!(hint);
    }
    anyhow::anyhow!(
        "cannot reach the model server at {}: {err}\nCheck that it is running, then run `wisp doctor`.",
        effective.active_backend_url()
    )
}

/// Synchronously apply `init.lua` overrides for CLI commands that run without `wispd`.
pub(crate) fn apply_user_lua_setup_for_cli(config: &mut WispConfig) -> Result<()> {
    let rt = build_tokio_runtime(1)?;
    rt.block_on(apply_user_lua_setup_async(config))
}

/// Connect to the daemon, starting it if needed. The first call also replaces an idle daemon of
/// another build, such as the one from before an upgrade.
pub(crate) fn connect_or_spawn_sync(config: &WispConfig) -> Result<StdUnixStream> {
    // Once per wisp process: two builds in use at the same time must not take turns forever.
    static CHECKED: AtomicBool = AtomicBool::new(false);
    let socket_path = &config.socket_path;
    if !CHECKED.load(Ordering::Relaxed) {
        ensure_current_daemon(config)?;
        CHECKED.store(true, Ordering::Relaxed);
    }
    if let Ok(stream) = StdUnixStream::connect(socket_path) {
        return Ok(stream);
    }
    spawn_detached_daemon(config)?;
    StdUnixStream::connect(socket_path)
        .with_context(|| format!("failed to connect to {}", socket_path.display()))
}

/// Send `req` to the daemon. `on_connect` gets each connection before it is used.
///
/// A request that a stopping daemon did not take is sent again, once, to the next one.
pub(crate) fn call_daemon<C, F>(
    config: &WispConfig,
    req: &RpcRequest,
    mut on_connect: C,
    mut on_event: F,
) -> Result<RpcPayload>
where
    C: FnMut(&StdUnixStream) -> Result<()>,
    F: FnMut(AgentEvent) -> Result<Option<RpcMethod>>,
{
    let mut first = true;
    loop {
        let stream = connect_or_spawn_sync(config)?;
        on_connect(&stream)?;
        let mut begun = false;
        let done = call_unix_stream_sync_replying(stream, req, |ev| {
            begun = true;
            on_event(ev).map_err(|e| CoreError::Inference(e.to_string()))
        });
        match done {
            Err(CoreError::DaemonUnavailable(_)) if first && !begun => first = false,
            done => return Ok(done?),
        }
    }
}

/// What listens on the daemon's socket.
#[derive(Debug, PartialEq, Eq)]
enum Listening {
    Nothing,
    ThisBuild,
    OtherBuild,
    /// A daemon too old or too new to say.
    Unknown,
}

fn ask(socket: &Path, call: RpcMethod) -> Result<RpcPayload, CoreError> {
    let stream =
        StdUnixStream::connect(socket).map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
    let req = RpcRequest::new(Uuid::new_v4().to_string(), call);
    call_unix_stream_sync(stream, &req, |_| Ok(()))
}

fn who_listens(socket: &Path) -> Listening {
    match ask(socket, RpcMethod::Build) {
        Ok(RpcPayload::Build { build, .. }) if build == build_id() => Listening::ThisBuild,
        Ok(RpcPayload::Build { .. }) => Listening::OtherBuild,
        // Nobody there, or it closed the connection because it stops.
        Err(CoreError::DaemonUnavailable(_)) => Listening::Nothing,
        Ok(_) | Err(_) => Listening::Unknown,
    }
}

/// Replace a daemon of another build if it is idle; otherwise say that it goes on.
fn ensure_current_daemon(config: &WispConfig) -> Result<()> {
    let socket = &config.socket_path;
    if matches!(
        who_listens(socket),
        Listening::Nothing | Listening::ThisBuild
    ) {
        return Ok(());
    }
    let lock = lock_daemon(socket);
    // Another wisp may have replaced it while this one waited for the lock.
    match who_listens(socket) {
        Listening::Nothing | Listening::ThisBuild => return Ok(()),
        Listening::Unknown => bail!(
            "the running wisp daemon is of another version that this one cannot work with, and it \
             does not say whether it is busy. Once no run is in progress, stop it with \
             `wisp daemon stop`; the next command starts the new one"
        ),
        Listening::OtherBuild => {}
    }
    if !started_in_background(socket) {
        notedln!(
            "the old version of the wisp daemon is still serving; wisp did not start it in the \
             background, so restart it where you did"
        );
        return Ok(());
    }
    // Find out what would keep the new one from starting before the old one is gone.
    let cmd = daemon_command(config)?;
    match ask(socket, RpcMethod::ShutdownIfIdle) {
        Ok(RpcPayload::ShuttingDown) | Err(CoreError::DaemonUnavailable(_)) => {
            launch_daemon(cmd, socket)?;
        }
        Ok(RpcPayload::NotIdle { active_runs }) => notedln!(
            "the old version of the wisp daemon is still serving, because it is busy \
             (requests in progress: {active_runs}); a later command replaces it"
        ),
        Ok(other) => bail!("unexpected answer to a shutdown request: {other:?}"),
        Err(e) => return Err(e.into()),
    }
    drop(lock);
    Ok(())
}

/// Whether the daemon on `socket` is one that [`launch_daemon`] started. Others belong to a
/// terminal or a service manager.
fn started_in_background(socket: &Path) -> bool {
    let Some(noted) = Started::read(&daemon_file(socket, "pid")).filter(Started::is_running) else {
        return false;
    };
    matches!(ask(socket, RpcMethod::Ping), Ok(RpcPayload::Pong(status)) if status.pid == noted.pid)
}

/// Let one wisp at a time start or replace the daemon. `None` when the file cannot be locked:
/// then the daemon's own check of the socket has to do.
fn lock_daemon(socket: &Path) -> Option<fs::File> {
    let path = daemon_file(socket, "lock");
    fs::create_dir_all(path.parent()?).ok()?;
    let file = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .open(path)
        .ok()?;
    file.lock().ok()?;
    Some(file)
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

/// Start the daemon in the background unless one listens already.
fn spawn_detached_daemon(config: &WispConfig) -> Result<()> {
    let socket = &config.socket_path;
    // Held until the new one listens.
    let _lock = lock_daemon(socket);
    if StdUnixStream::connect(socket).is_ok() {
        return Ok(());
    }
    launch_daemon(daemon_command(config)?, socket)
}

/// The command for a background daemon, pinned to the reserved harness CPUs.
fn daemon_command(config: &WispConfig) -> Result<Command> {
    let mut effective_cfg = config.clone();
    // The detached daemon would fail on the same config; say why here, not as a socket timeout.
    apply_user_lua_setup_for_cli(&mut effective_cfg)?;
    let host = probe_host_for_config(&effective_cfg);
    let harness_cpus = resolve_harness_cpus(&host, &effective_cfg);
    let exe = std::env::current_exe().context("cannot locate current wisp executable")?;
    if !exe.is_file() {
        bail!(
            "{} was replaced or removed while this wisp runs; start wisp again",
            exe.display()
        );
    }
    let mut cmd = wisp_core::sysprobe::build_pinned_command(exe.as_os_str(), &harness_cpus);
    // Own process group: Ctrl-C in the terminal goes to the foreground group, and must stop
    // only the CLI, never the shared background daemon (and its loaded models).
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    cmd.args(["daemon", "start"])
        .env("WISP_PINNED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    Ok(cmd)
}

/// Run `cmd` and wait for its socket. When it cannot start, the error quotes what it said.
fn launch_daemon(mut cmd: Command, socket: &Path) -> Result<()> {
    let log = daemon_file(socket, "log");
    let stderr = create_private(&log);
    let has_log = stderr.is_ok();
    let mut child = cmd
        .stderr(stderr.map_or_else(|_| Stdio::null(), Stdio::from))
        .spawn()
        .context("failed to spawn detached wisp daemon")?;
    wait_for_daemon(
        &mut child,
        socket,
        has_log.then_some(log.as_path()),
        DAEMON_START_TIMEOUT,
    )?;
    // Without the note an upgrade does not replace this daemon by itself, and says so.
    if child.try_wait()?.is_none()
        && let Err(e) = Started::now(child.id()).write(&daemon_file(socket, "pid"))
    {
        tracing::debug!("{e:#}");
    }
    Ok(())
}

/// A file about the background daemon: `log` (its stderr, replaced at each start), `pid` or
/// `lock`. A daemon with a socket of its own has them next to it, apart from the usual one's.
fn daemon_file(socket: &Path, kind: &str) -> PathBuf {
    if socket == default_socket_path() {
        return default_state_dir().join(format!("daemon.{kind}"));
    }
    let mut name = socket.as_os_str().to_owned();
    name.push(format!(".{kind}"));
    PathBuf::from(name)
}

fn wait_for_daemon(
    child: &mut Child,
    socket: &Path,
    log: Option<&Path>,
    patience: Duration,
) -> Result<()> {
    let deadline = Instant::now() + patience;
    let answers = || StdUnixStream::connect(socket).is_ok();
    loop {
        if answers() {
            return Ok(());
        }
        let stopped = child.try_wait()?;
        // It also stops when another one started at the same time and has the socket by now.
        if stopped.is_some() && answers() {
            return Ok(());
        }
        let what = match stopped {
            Some(status) => format!("the wisp daemon could not start ({status})"),
            None if Instant::now() >= deadline => format!(
                "the wisp daemon (pid {}) did not open {} within {} s",
                child.id(),
                socket.display(),
                patience.as_secs()
            ),
            None => {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        let Some(log) = log else {
            bail!("{what}. Run `wisp daemon start` to see why");
        };
        match last_lines(log) {
            Some(tail) => bail!("{what}:\n{tail}\n(log: {})", log.display()),
            None => bail!("{what} (log: {})", log.display()),
        }
    }
}

/// The last lines of a log, for an error message.
pub(crate) fn last_lines(log: &Path) -> Option<String> {
    const LINES: usize = 12;
    let text = String::from_utf8_lossy(&fs::read(log).ok()?).into_owned();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    (!lines.is_empty()).then(|| lines[lines.len().saturating_sub(LINES)..].join("\n"))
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
            apply_user_lua_setup_async(&mut effective_cfg).await?;
            let (client_stream, server_stream) = AsyncUnixStream::pair()?;
            let runtime = build_inprocess_runtime(effective_cfg).await?;
            tokio::spawn(async move {
                let _ = serve_single_stream(server_stream, runtime).await;
            });
            call_unix_stream_replying(client_stream, req, |ev| {
                on_event(ev).map_err(|e| CoreError::Inference(e.to_string()))
            })
            .await
            .map_err(anyhow::Error::from)
        })
    } else {
        call_daemon(config, req, |_| Ok(()), on_event)
    }
}

/// Resolve prompt parts plus optional bounded stdin context (`<= 256 KiB`).
pub(crate) fn resolve_prompt_and_stdin(
    prompt_parts: Vec<String>,
    no_stdin: bool,
) -> Result<(String, Option<String>)> {
    let mut prompt = prompt_parts.join(" ").trim().to_string();
    let stdin_context = if no_stdin || io::stdin().is_terminal() {
        None
    } else {
        read_bounded_stdin(!prompt.is_empty())?
    };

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

fn read_bounded_stdin(has_prompt: bool) -> Result<Option<String>> {
    let mut buf = Vec::new();
    // Dropped when stdin has ended, which cancels the hint.
    let (_reading, ended) = mpsc::channel::<()>();
    if has_prompt {
        std::thread::spawn(move || {
            if ended.recv_timeout(STDIN_HINT_DELAY) == Err(mpsc::RecvTimeoutError::Timeout) {
                notedln!(
                    "waiting for stdin to end, to add it as context; use --no-stdin to skip it"
                );
            }
        });
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_daemon_that_stops_is_reported_with_its_log() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let socket = dir.path().join("wisp.sock");
        let log = daemon_file(&socket, "log");
        // A link planted under the log's name is replaced, not followed.
        let target = dir.path().join("target");
        fs::write(&target, "kept")?;
        std::os::unix::fs::symlink(&target, &log)?;

        let start = |script: &str| -> Result<Child> {
            Ok(Command::new("sh")
                .args(["-c", script])
                .stderr(create_private(&log)?)
                .spawn()?)
        };
        let mut child = start("echo 'cannot open the session store' >&2; exit 3")?;
        let Err(err) = wait_for_daemon(&mut child, &socket, Some(&log), DAEMON_START_TIMEOUT)
        else {
            bail!("a stopped daemon is an error");
        };
        assert!(
            err.to_string().contains("cannot open the session store"),
            "{err}"
        );
        assert_eq!(fs::read_to_string(&target)?, "kept");

        // Another daemon won the race: its socket is as good.
        let _listener = std::os::unix::net::UnixListener::bind(&socket)?;
        let mut child = start("exit 1")?;
        wait_for_daemon(&mut child, &socket, Some(&log), DAEMON_START_TIMEOUT)
    }

    /// The Lua that `wisp-eval` puts in front of the user's `init.lua`.
    #[test]
    fn eval_limits_win_over_the_user_config_and_keep_its_hidden_paths() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let init = dir.path().join("init.lua");
        let prelude = include_str!("../../wisp-eval/src/limits.lua").replace("{{HIDE}}", "\"/t\"");
        fs::create_dir(dir.path().join("plugin"))?;
        fs::write(
            dir.path().join("plugin/zz.lua"),
            "wisp.setup({ agent = { auto_approve = false }, tools = { sandbox = 'off' } })",
        )?;
        fs::write(
            &init,
            format!(
                "{prelude}wisp.setup({{ tools = {{ allow_outside_workspace = true, \
                 sandbox = {{ mode = 'off', hide = {{ '/user' }} }} }} }})"
            ),
        )?;
        let mut config = WispConfig::baseline();
        config.sandbox.init_path = Some(init);
        let tools = resolve_user_config(&config)?;
        assert!(tools.agent.auto_approve);
        let tools = tools.tools;
        assert!(!tools.allow_outside_workspace);
        assert_eq!(
            tools.shell.sandbox,
            wisp_core::config::SandboxMode::Required
        );
        assert_eq!(tools.shell.sandbox_hide, ["/user", "/t"]);
        Ok(())
    }
}
