//! Unified `wisp` CLI client, config/server manager, and headless daemon entrypoint.

mod server;
mod ui;

use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anstyle::{Effects, Style};
use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use tokio::net::UnixStream as AsyncUnixStream;
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;
use uuid::Uuid;
use wisp_core::conf::{ensure_default_init_lua, render_default_conf, render_default_init_lua};
use wisp_core::config::{
    MAX_STDIN_CONTEXT_BYTES, WispConfig, default_conf_path, default_lua_init_path,
    default_trust_path,
};
use wisp_core::daemon::{
    DaemonRuntime, bind_unix_socket, call_unix_stream, call_unix_stream_sync, serve_single_stream,
    serve_until_shutdown,
};
use wisp_core::lua_bridge::{apply_lua_state, build_lua_runtime_config};
use wisp_core::store::EventStore;
use wisp_core::sysprobe::{
    build_pinned_command, current_cpu_affinity_matches, probe_host_for_config, resolve_harness_cpus,
};
use wisp_core::{build_fast_provider, build_provider};
use wisp_lua::TrustRegistry;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AgentEvent, AskRequest, ChildLifelinePolicy, ChildStatus, DoctorReport, ModelTier,
    OrchestrationMode, ReasoningEffort, RpcMethod, RpcPayload, RpcRequest, RunRequest,
};

use server::{ServerAction, cmd_server, cmd_server_cmd};
use ui::{CliColorMode, UiContext};

/// `wisp` — hardware-adaptive CPU-first coding agent harness.
#[derive(Debug, Parser)]
#[command(
    name = "wisp",
    version,
    about = "Hardware-adaptive CPU-first coding agent harness"
)]
struct Cli {
    /// Emit structured JSON output instead of human-readable formatting.
    #[arg(long, global = true)]
    json: bool,

    /// Control ANSI colors in terminal output.
    #[arg(long, global = true, value_enum, default_value_t = CliColorMode::Auto)]
    color: CliColorMode,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the headless Unix-socket daemon (`wispd`).
    Daemon {
        /// Spawn daemon detached in the background and exit immediately.
        #[arg(long)]
        detach: bool,
    },
    /// Probe host CPU/RAM, discover local models, and inspect computed adaptive limits.
    Doctor {
        /// Run diagnostic probe directly without connecting to or spawning the daemon.
        #[arg(long)]
        no_daemon: bool,
    },
    /// Ping the daemon to measure UDS round-trip latency and RSS.
    Ping {
        /// Do not auto-spawn the daemon if it is not already running.
        #[arg(long)]
        no_spawn: bool,
    },
    /// Stream a single-turn prompt (and optional piped stdin context) to the local model.
    Ask {
        /// Prompt text; if omitted, stdin must supply input.
        #[arg(trailing_var_arg = true)]
        prompt: Vec<String>,
        /// Routing tier (`fast` or `think`).
        #[arg(long, value_enum)]
        tier: Option<CliTier>,
        /// Explicit model identifier overriding adaptive tier selection.
        #[arg(long)]
        model: Option<String>,
        /// Ignore piped stdin even if present.
        #[arg(long)]
        no_stdin: bool,
        /// Run directly in-process without auto-spawning the daemon.
        #[arg(long)]
        no_daemon: bool,
    },
    /// Run the multi-turn, tool-using CPU-first agent loop (primarily for Neovim + LSP).
    Run {
        /// Goal or coding prompt; if omitted, stdin must supply input.
        #[arg(trailing_var_arg = true)]
        prompt: Vec<String>,
        /// Force routing tier (`fast` or `think`).
        #[arg(long, value_enum)]
        tier: Option<CliTier>,
        /// Explicit model identifier overriding orchestrator routing.
        #[arg(long)]
        model: Option<String>,
        /// Override dynamic reasoning effort (`off`, `low`, `high`).
        #[arg(long, value_enum)]
        reasoning: Option<CliReasoning>,
        /// Named Lua harness (`wisp.register_harness`) or standalone `.lua` script path.
        #[arg(long)]
        harness: Option<String>,
        /// Optional IDE RPC socket path.
        #[arg(long)]
        ide_socket: Option<String>,
        /// Orchestration mode override (`auto`, `single_model`, `orchestrator`).
        #[arg(long, value_enum)]
        mode: Option<CliOrchestrationMode>,
        /// Child model/server lifeline after completion (`free_immediately`, `idle_ttl`, `wait_for_user`).
        #[arg(long, value_enum)]
        child_lifeline: Option<CliChildLifeline>,
        /// Idle timeout in seconds when `--child-lifeline idle-ttl` is selected.
        #[arg(long, default_value_t = 30)]
        idle_ttl_secs: u64,
        /// Automatically apply diff edits and safe commands without confirmation.
        #[arg(long)]
        auto_approve: bool,
        /// Maximum agent tool-loop steps before terminating (defaults to `max_steps_default`).
        #[arg(long)]
        max_steps: Option<u32>,
        /// Ignore piped stdin even if present.
        #[arg(long)]
        no_stdin: bool,
        /// Run directly in-process without auto-spawning the daemon.
        #[arg(long)]
        no_daemon: bool,
    },
    /// Inspect or release warm orchestrator child models/servers inside `wispd`.
    Child {
        #[command(subcommand)]
        action: ChildAction,
    },
    /// Manage user-editable `wisp.conf` and `init.lua` configuration files.
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Print recommended `taskset`-pinned `llama-server` command(s) from `wisp.conf` + `sysprobe`.
    ServerCmd {
        /// Override `[llama].model` GGUF path.
        #[arg(long)]
        model: Option<String>,
        /// Print command for the `[fast_llama]` sidecar instead of primary `Think` server.
        #[arg(long)]
        fast: bool,
    },
    /// Start or stop managed `llama-server` instance(s) configured in `wisp.conf` / `init.lua`.
    Server {
        #[command(subcommand)]
        action: ServerAction,
    },
    /// Trust a project-local `.wisp/*.lua` script by recording its SHA-256 digest.
    Trust {
        /// Path to `.wisp/init.lua` or custom `.lua` harness script.
        path: PathBuf,
    },
    /// Hot-reload `wisp.conf` and Lua scripts inside the running `wispd` daemon.
    Reload,
    /// List, search, or inspect recorded plain-text sessions.
    Sessions {
        /// Optional substring search query.
        #[arg(long)]
        search: Option<String>,
        /// Maximum number of sessions to display.
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Show the chronological plain-text transcript for a specific session ID.
        #[arg(long)]
        show: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigAction {
    /// Write starter `~/.config/wisp/wisp.conf` and `~/.config/wisp/init.lua` files.
    Init {
        /// Overwrite existing config files if they already exist.
        #[arg(long)]
        force: bool,
    },
    /// Print active paths for `wisp.conf`, `init.lua`, and sessions store.
    Path,
}

#[derive(Debug, Subcommand)]
enum ChildAction {
    /// List active or waiting child models/servers inside `wispd`.
    Status,
    /// Release one or all warm/waiting child models and managed child servers.
    Release {
        /// Optional child ID (`fast_sidecar`, role name); omits to release all.
        child_id: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOrchestrationMode {
    Auto,
    SingleModel,
    Orchestrator,
}

impl From<CliOrchestrationMode> for OrchestrationMode {
    fn from(value: CliOrchestrationMode) -> Self {
        match value {
            CliOrchestrationMode::Auto => Self::Auto,
            CliOrchestrationMode::SingleModel => Self::SingleModel,
            CliOrchestrationMode::Orchestrator => Self::Orchestrator,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliChildLifeline {
    FreeImmediately,
    IdleTtl,
    WaitForUser,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTier {
    Fast,
    Think,
}

impl From<CliTier> for ModelTier {
    fn from(value: CliTier) -> Self {
        match value {
            CliTier::Fast => Self::Fast,
            CliTier::Think => Self::Think,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliReasoning {
    Off,
    Low,
    High,
}

impl From<CliReasoning> for ReasoningEffort {
    fn from(value: CliReasoning) -> Self {
        match value {
            CliReasoning::Off => Self::Off,
            CliReasoning::Low => Self::Low,
            CliReasoning::High => Self::High,
        }
    }
}

struct CliOutput {
    as_json: bool,
    ui: UiContext,
}

struct AskCommandArgs {
    prompt: Vec<String>,
    tier: Option<CliTier>,
    model: Option<String>,
    no_stdin: bool,
    no_daemon: bool,
}

struct RunCommandArgs {
    prompt: Vec<String>,
    tier: Option<CliTier>,
    model: Option<String>,
    reasoning: Option<CliReasoning>,
    harness: Option<String>,
    ide_socket: Option<String>,
    mode: Option<CliOrchestrationMode>,
    child_lifeline: Option<CliChildLifeline>,
    idle_ttl_secs: u64,
    auto_approve: bool,
    max_steps: Option<u32>,
    no_stdin: bool,
    no_daemon: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut config = WispConfig::load().context("failed loading wisp.conf configuration")?;
    if config.lua_enabled {
        let init_path = config
            .lua_init_path
            .clone()
            .unwrap_or_else(default_lua_init_path);
        let _ = ensure_default_init_lua(&init_path);
    }
    let color_mode = if cli.json {
        CliColorMode::Never
    } else {
        cli.color
    };
    let out = CliOutput {
        as_json: cli.json,
        ui: UiContext::detect(color_mode),
    };

    match cli.command {
        Commands::Daemon { detach } => {
            if detach {
                spawn_detached_daemon(&config)?;
                println!("wispd listening on {}", config.socket_path.display());
                Ok(())
            } else {
                maybe_reexec_pinned_daemon(&config)?;
                init_daemon_tracing();
                run_daemon(config)
            }
        }
        Commands::Doctor { no_daemon } => cmd_doctor(&config, no_daemon, &out),
        Commands::Ping { no_spawn } => cmd_ping(&config, no_spawn, &out),
        Commands::Ask {
            prompt,
            tier,
            model,
            no_stdin,
            no_daemon,
        } => cmd_ask(
            &config,
            AskCommandArgs {
                prompt,
                tier,
                model,
                no_stdin,
                no_daemon,
            },
            &out,
        ),
        Commands::Run {
            prompt,
            tier,
            model,
            reasoning,
            harness,
            ide_socket,
            mode,
            child_lifeline,
            idle_ttl_secs,
            auto_approve,
            max_steps,
            no_stdin,
            no_daemon,
        } => cmd_run(
            &config,
            RunCommandArgs {
                prompt,
                tier,
                model,
                reasoning,
                harness,
                ide_socket,
                mode,
                child_lifeline,
                idle_ttl_secs,
                auto_approve,
                max_steps,
                no_stdin,
                no_daemon,
            },
            &out,
        ),
        Commands::Child { action } => cmd_child(&config, action, &out),
        Commands::Config { action } => cmd_config(&config, action, &out),
        Commands::ServerCmd { model, fast } => {
            apply_user_lua_setup_for_cli(&mut config)?;
            cmd_server_cmd(&config, model, fast)
        }
        Commands::Server { action } => {
            apply_user_lua_setup_for_cli(&mut config)?;
            cmd_server(&config, action)
        }
        Commands::Trust { path } => cmd_trust(&path),
        Commands::Reload => cmd_reload(&config, &out),
        Commands::Sessions {
            search,
            limit,
            show,
        } => cmd_sessions(&config, search, limit, show, &out),
    }
}

fn build_tokio_runtime(worker_threads: usize) -> Result<tokio::runtime::Runtime> {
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

async fn apply_user_lua_setup_async(config: &mut WispConfig) {
    if !config.lua_enabled {
        return;
    }
    let lua_cfg = build_lua_runtime_config(config, None, &[], false);
    let worker = LuaWorker::new(lua_cfg);
    if let Ok(state) = worker
        .load_configured_scripts_with_sys(Some(wisp_core::sysprobe::collect_lua_sys_info()))
        .await
    {
        apply_lua_state(config, &state);
    }
}

fn apply_user_lua_setup_for_cli(config: &mut WispConfig) -> Result<()> {
    if !config.lua_enabled {
        return Ok(());
    }
    let rt = build_tokio_runtime(1)?;
    rt.block_on(apply_user_lua_setup_async(config));
    Ok(())
}

fn init_daemon_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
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
    cmd.arg("daemon").env("WISP_PINNED", "1");
    let status = cmd.status().context("failed to launch pinned daemon")?;
    std::process::exit(status.code().unwrap_or(0));
}

fn run_daemon(config: WispConfig) -> Result<()> {
    let rt = build_tokio_runtime(config.daemon_worker_threads())?;
    rt.block_on(async move {
        let provider =
            build_provider(&config).context("failed to initialize inference provider")?;
        let fast_provider =
            build_fast_provider(&config).context("failed to initialize fast sidecar provider")?;
        let store = EventStore::open(&config.db_path).context("failed to open plain-text store")?;
        let socket_path = config.socket_path.clone();
        let listener = bind_unix_socket(&socket_path)
            .await
            .context("failed to bind daemon Unix socket")?;
        let runtime = Arc::new(DaemonRuntime::with_fast_provider(
            config,
            provider,
            fast_provider,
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

fn connect_or_spawn_sync(config: &WispConfig, auto_spawn: bool) -> Result<StdUnixStream> {
    let socket_path = &config.socket_path;
    if let Ok(stream) = StdUnixStream::connect(socket_path) {
        return Ok(stream);
    }
    if !auto_spawn {
        bail!(
            "daemon not listening at {} (start with `wisp daemon` or omit `--no-spawn`)",
            socket_path.display()
        );
    }
    spawn_detached_daemon(config)?;
    StdUnixStream::connect(socket_path)
        .with_context(|| format!("failed to connect to {}", socket_path.display()))
}

fn spawn_detached_daemon(config: &WispConfig) -> Result<()> {
    let socket_path = &config.socket_path;
    if StdUnixStream::connect(socket_path).is_ok() {
        return Ok(());
    }

    let host = probe_host_for_config(config);
    let harness_cpus = resolve_harness_cpus(&host, config);
    let exe = std::env::current_exe().context("cannot locate current wisp executable")?;
    let mut cmd: Command = build_pinned_command(exe.as_os_str(), &harness_cpus);
    cmd.arg("daemon")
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

fn cmd_config(config: &WispConfig, action: ConfigAction, out: &CliOutput) -> Result<()> {
    let conf_path = default_conf_path();
    let init_path = config
        .lua_init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);

    match action {
        ConfigAction::Path => {
            let rows = [
                ("wisp.conf", conf_path.display().to_string()),
                ("init.lua", init_path.display().to_string()),
                ("trust", default_trust_path().display().to_string()),
                ("sessions", config.db_path.display().to_string()),
                ("socket", config.socket_path.display().to_string()),
            ];
            println!("{}", out.ui.render_config_paths(&rows));
        }
        ConfigAction::Init { force } => {
            if let Some(parent) = conf_path.parent() {
                fs::create_dir_all(parent)?;
            }
            if !conf_path.exists() || force {
                fs::write(&conf_path, render_default_conf())?;
                println!("wrote {}", conf_path.display());
            } else {
                println!(
                    "exists (pass --force to overwrite): {}",
                    conf_path.display()
                );
            }

            if !init_path.exists() || force {
                fs::write(&init_path, render_default_init_lua())?;
                println!("wrote {}", init_path.display());
            } else {
                println!(
                    "exists (pass --force to overwrite): {}",
                    init_path.display()
                );
            }
        }
    }
    Ok(())
}

fn cmd_child(config: &WispConfig, action: ChildAction, out: &CliOutput) -> Result<()> {
    let method = match action {
        ChildAction::Status => RpcMethod::ListChildren,
        ChildAction::Release { child_id } => RpcMethod::ReleaseChild { child_id },
    };

    let Ok(stream) = StdUnixStream::connect(&config.socket_path) else {
        if out.as_json {
            println!("[]");
        } else {
            println!("No active or waiting child workers (daemon not running).");
        }
        return Ok(());
    };

    let req = RpcRequest::new(Uuid::new_v4().to_string(), method);
    let children: Vec<ChildStatus> = match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::Children(list) => list,
        other => bail!("unexpected child payload: {other:?}"),
    };

    if out.as_json {
        println!("{}", serde_json::to_string_pretty(&children)?);
    } else {
        println!("{}", out.ui.render_children(&children));
    }
    Ok(())
}

fn cmd_trust(path: &Path) -> Result<()> {
    let reg = TrustRegistry::new(default_trust_path());
    let digest = reg.trust_file(path)?;
    println!("trusted {} (sha256={digest})", path.display());
    Ok(())
}

fn cmd_reload(config: &WispConfig, out: &CliOutput) -> Result<()> {
    let stream = connect_or_spawn_sync(config, true)?;
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::ReloadLua);
    match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::Reloaded {
            hooks,
            tools,
            harnesses,
        } => {
            if out.as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "hooks": hooks,
                        "tools": tools,
                        "harnesses": harnesses,
                    }))?
                );
            } else {
                println!("{}", out.ui.render_reload(hooks, tools, &harnesses));
            }
        }
        other => bail!("unexpected reload payload: {other:?}"),
    }
    Ok(())
}

fn cmd_doctor(config: &WispConfig, no_daemon: bool, out: &CliOutput) -> Result<()> {
    let mut effective_cfg = config.clone();
    let report = if no_daemon {
        let _ = apply_user_lua_setup_for_cli(&mut effective_cfg);
        let rt = build_tokio_runtime(1)?;
        rt.block_on(async {
            let provider = build_provider(&effective_cfg)?;
            let fast_provider = build_fast_provider(&effective_cfg)?;
            let store = EventStore::open(&effective_cfg.db_path)?;
            let runtime = DaemonRuntime::with_fast_provider(
                effective_cfg.clone(),
                provider,
                fast_provider,
                store,
                effective_cfg.socket_path.clone(),
            );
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

    if out.as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}", out.ui.render_doctor(&effective_cfg, &report));
    }
    Ok(())
}

fn cmd_ping(config: &WispConfig, no_spawn: bool, out: &CliOutput) -> Result<()> {
    let started = Instant::now();
    let stream = connect_or_spawn_sync(config, !no_spawn)?;
    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Ping);
    let status = match call_unix_stream_sync(stream, &req, |_| Ok(()))? {
        RpcPayload::Pong(status) => *status,
        other => bail!("unexpected ping payload: {other:?}"),
    };
    let rtt_ms = started.elapsed().as_secs_f64() * 1000.0;

    if out.as_json {
        let json_out = serde_json::json!({
            "rtt_ms": rtt_ms,
            "status": status,
        });
        println!("{}", serde_json::to_string_pretty(&json_out)?);
    } else {
        println!("{}", out.ui.render_ping(&status, rtt_ms));
    }
    Ok(())
}

fn cmd_ask(config: &WispConfig, opts: AskCommandArgs, out: &CliOutput) -> Result<()> {
    let (prompt, context) = resolve_prompt_and_stdin(opts.prompt, opts.no_stdin)?;
    let cwd = current_cwd_string();
    let resolved_tier = opts.tier.map_or(config.default_tier, ModelTier::from);
    let ask_req = AskRequest {
        prompt,
        stdin_context: context,
        tier: resolved_tier,
        model_override: opts.model,
        cwd,
    };

    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Ask(ask_req));
    execute_rpc(config, &req, opts.no_daemon, out)
}

fn cmd_run(config: &WispConfig, opts: RunCommandArgs, out: &CliOutput) -> Result<()> {
    let (prompt, context) = resolve_prompt_and_stdin(opts.prompt, opts.no_stdin)?;
    let cwd = current_cwd_string();
    let child_lifeline = opts.child_lifeline.map(|l| match l {
        CliChildLifeline::FreeImmediately => ChildLifelinePolicy::FreeImmediately,
        CliChildLifeline::IdleTtl => ChildLifelinePolicy::IdleTtl {
            secs: opts.idle_ttl_secs.max(1),
        },
        CliChildLifeline::WaitForUser => ChildLifelinePolicy::WaitForUser,
    });
    let run_req = RunRequest {
        prompt,
        stdin_context: context,
        cwd,
        ide_socket: opts.ide_socket.or_else(|| config.ide.socket.clone()),
        tier: opts.tier.map(ModelTier::from),
        model_override: opts.model,
        reasoning_override: opts.reasoning.map(ReasoningEffort::from),
        orchestration_mode: opts.mode.map(OrchestrationMode::from),
        child_lifeline,
        harness: opts.harness,
        auto_approve: opts.auto_approve,
        max_steps: opts.max_steps.map_or(0, |v| v.clamp(1, 24)),
    };

    let req = RpcRequest::new(Uuid::new_v4().to_string(), RpcMethod::Run(run_req));
    execute_rpc(config, &req, opts.no_daemon, out)
}

fn resolve_prompt_and_stdin(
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

fn current_cwd_string() -> String {
    std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string())
}

fn execute_rpc(
    config: &WispConfig,
    req: &RpcRequest,
    no_daemon: bool,
    out: &CliOutput,
) -> Result<()> {
    let mut active_threads = 0usize;
    let mut active_ctx = 0u32;
    let mut stdout = io::stdout();

    let payload = if no_daemon {
        let rt = build_tokio_runtime(1)?;
        rt.block_on(async {
            let mut effective_cfg = config.clone();
            apply_user_lua_setup_async(&mut effective_cfg).await;
            let (client_stream, server_stream) = AsyncUnixStream::pair()?;
            let provider = build_provider(&effective_cfg)?;
            let fast_provider = build_fast_provider(&effective_cfg)?;
            let store = EventStore::open(&effective_cfg.db_path)?;
            let socket_path = effective_cfg.socket_path.clone();
            let runtime = Arc::new(DaemonRuntime::with_fast_provider(
                effective_cfg,
                provider,
                fast_provider,
                store,
                socket_path,
            ));
            tokio::spawn(async move {
                let _ = serve_single_stream(server_stream, runtime).await;
            });
            call_unix_stream(client_stream, req, |ev| {
                render_rpc_event(ev, out, &mut stdout, &mut active_threads, &mut active_ctx)
            })
            .await
            .map_err(anyhow::Error::from)
        })?
    } else {
        let stream = connect_or_spawn_sync(config, true)?;
        call_unix_stream_sync(stream, req, |ev| {
            render_rpc_event(ev, out, &mut stdout, &mut active_threads, &mut active_ctx)
        })?
    };

    finish_rpc_output(&payload, out, &mut stdout, active_threads, active_ctx)
}

fn render_rpc_event<E>(
    ev: AgentEvent,
    out: &CliOutput,
    stdout: &mut io::Stdout,
    active_threads: &mut usize,
    active_ctx: &mut u32,
) -> std::result::Result<(), E>
where
    E: From<io::Error> + From<serde_json::Error>,
{
    if out.as_json {
        let line = serde_json::to_string(&ev)?;
        writeln!(stdout, "{line}")?;
        stdout.flush()?;
        return Ok(());
    }
    match &ev {
        AgentEvent::ProfileComputed { profile, .. } => {
            *active_threads = profile.inference_threads;
            *active_ctx = profile.max_num_ctx;
        }
        AgentEvent::ReasoningDelta { text, .. } => {
            if out.ui.stderr_color() {
                let dim = Style::new().effects(Effects::DIMMED);
                eprint!("{}{text}{}", dim.render(), dim.render_reset());
            } else {
                eprint!("{text}");
            }
            let _ = io::stderr().flush();
        }
        AgentEvent::TokenDelta { text, .. } => {
            write!(stdout, "{text}")?;
            stdout.flush()?;
        }
        _ => {
            if let Some(line) = out.ui.format_stderr_event(&ev) {
                eprintln!("{line}");
            }
        }
    }
    Ok(())
}

fn finish_rpc_output(
    payload: &RpcPayload,
    out: &CliOutput,
    stdout: &mut io::Stdout,
    active_threads: usize,
    active_ctx: u32,
) -> Result<()> {
    if out.as_json {
        return Ok(());
    }

    writeln!(stdout)?;
    stdout.flush()?;

    match payload {
        RpcPayload::AskDone { stats: Some(s), .. } => {
            eprintln!(
                "{}",
                out.ui
                    .format_stats_footer(s, None, active_threads, active_ctx)
            );
        }
        RpcPayload::RunDone {
            steps,
            stats: Some(s),
            ..
        } => {
            eprintln!(
                "{}",
                out.ui
                    .format_stats_footer(s, Some(*steps), active_threads, active_ctx)
            );
        }
        _ => {}
    }
    Ok(())
}

fn cmd_sessions(
    config: &WispConfig,
    search: Option<String>,
    limit: usize,
    show: Option<String>,
    out: &CliOutput,
) -> Result<()> {
    let store = EventStore::open(&config.db_path)?;
    if let Some(session_id) = show {
        let lines = store.load_session_lines(&session_id)?;
        if out.as_json {
            println!("{}", serde_json::to_string_pretty(&lines)?);
        } else if lines.is_empty() {
            println!("No transcript lines found for session '{session_id}'.");
        } else {
            for line in lines {
                println!("{line}");
            }
        }
        return Ok(());
    }
    let sessions = store.list_sessions(search.as_deref(), limit)?;
    if out.as_json {
        println!("{}", serde_json::to_string_pretty(&sessions)?);
    } else {
        println!("{}", out.ui.render_sessions(&sessions));
    }
    Ok(())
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
