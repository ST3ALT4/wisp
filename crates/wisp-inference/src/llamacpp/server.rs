//! Hardware-pinned `llama-server` and custom `backend.exec` command builders shared by `wispd` and `wisp server`.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use wisp_proto::{BackendKind, HostCapabilities, ModelProfile};

use super::devices::{
    Claims, DevicePlan, GpuDevice, GpuOffload, OffloadReport, hardware_key, is_auto, moves_layers,
    parse_offload_report, plan_devices, refresh_devices,
};
use super::gguf::{context_mib_per_1k, read_numbers};
use super::ownership::{ManagedServer, StartLock, backend_healthy, ready_after_loading, turn};
use super::running::{Registration, RunsOn, notice, register, runs_on};
use crate::leftovers::state_dir;
use crate::{InferenceError, class_of, estimate_params_billions};
use wisp_config::paths::model_stem;
use wisp_config::{
    BackendConfig, LlamaServerConfig, WispConfig, default_state_dir, format_cpu_list, model_bytes,
    model_files, server_log_path,
};
use wisp_sysprobe::{
    bounded_context, can_pin, compute_adaptive_profile, context_ceiling, context_steps,
    model_ram_budget_mib, probe_host_for_config, probe_memlock_soft_bytes,
};

/// Resolved launch specification (`program`, `args`, `endpoint`) for a managed backend process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaLaunchSpec {
    /// Executable program name or path (e.g., `"taskset"`, `"llama-server"`, `"vllm"`).
    pub program: String,
    /// Arguments passed to `program`.
    pub args: Vec<String>,
    /// Target HTTP, HTTPS, or Unix domain socket endpoint URL.
    pub endpoint: String,
    /// Where the model and its draft model go.
    pub plan: DevicePlan,
    /// Context size in tokens (`None` for a custom command).
    pub ctx: Option<u32>,
    /// Set when the RAM is too small for it.
    pub ram_warning: Option<String>,
    /// File the server's stdout and stderr go to (`None` = discarded).
    pub log_path: Option<PathBuf>,
}

/// Log file for `backend`'s managed server: named after its GGUF, else its model name.
#[must_use]
pub fn server_log_path_for(backend: &BackendConfig) -> PathBuf {
    let name = backend
        .llama
        .model
        .as_deref()
        .and_then(|m| model_stem(Path::new(m)))
        .or_else(|| backend.model.clone())
        .unwrap_or_default();
    let path = server_log_path(&name);
    match path.strip_prefix(default_state_dir()) {
        Ok(inside) => state_dir().join(inside),
        Err(_) => path,
    }
}

/// Last lines of a server log, to explain why the server stopped.
fn log_tail(path: &Path) -> Option<String> {
    const TAIL_BYTES: u64 = 4096;
    const TAIL_LINES: usize = 20;
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    file.seek(SeekFrom::Start(len.saturating_sub(TAIL_BYTES)))
        .ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(TAIL_LINES);
    (!lines.is_empty()).then(|| lines[start..].join("\n"))
}

/// The last few errors in a llama-server log (`None` = it names none).
fn log_errors(path: &Path) -> Option<String> {
    const MAX_ERRORS: usize = 4;
    let tail = log_tail(path)?;
    // `0.00.066.370 E gguf_init: ...`
    let is_error = |l: &&str| l.split_whitespace().nth(1) == Some("E");
    let errors: Vec<&str> = tail.lines().filter(is_error).collect();
    let start = errors.len().saturating_sub(MAX_ERRORS);
    (!errors.is_empty()).then(|| errors[start..].join("\n"))
}

/// The program `spec` runs, without the `taskset` in front of it.
fn shown_program(spec: &LlamaLaunchSpec) -> &str {
    match (spec.program.as_str(), spec.args.as_slice()) {
        ("taskset", [_, _, program, ..]) => program,
        (program, _) => program,
    }
}

/// Check the model files before a server start: a clearer answer than its log, and no retries.
fn check_model_files(cfg: &LlamaServerConfig) -> Result<(), InferenceError> {
    let draft = cfg.speculative.as_ref().and_then(|s| s.draft.as_deref());
    for model in cfg.model.as_deref().into_iter().chain(draft) {
        for file in model_files(Path::new(model)) {
            let bad = |why: &str| {
                Err(InferenceError::Config(format!(
                    "model file {}: {why}",
                    file.display()
                )))
            };
            let mut magic = [0u8; 4];
            match std::fs::File::open(&file).and_then(|mut f| f.read_exact(&mut magic)) {
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return bad("not a GGUF file (it is empty; an unfinished download?)");
                }
                Err(e) => return bad(&e.to_string()),
                Ok(()) if magic != *b"GGUF" => {
                    return bad("not a GGUF file (damaged, or another format)");
                }
                Ok(()) => {}
            }
        }
    }
    Ok(())
}

/// stdout/stderr for a server: its log file, truncated per start, else discarded.
///
/// The file is handed to the child directly, so logging costs wisp nothing per token.
pub fn server_log_stdio(path: Option<&Path>) -> (Stdio, Stdio) {
    let Some(path) = path else {
        return (Stdio::null(), Stdio::null());
    };
    let opened = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::File::create(path))
        .and_then(|f| Ok((f.try_clone()?, f)));
    match opened {
        Ok((out, err)) => (Stdio::from(out), Stdio::from(err)),
        Err(e) => {
            // The server still starts; only its log is lost, and this says so.
            tracing::warn!(error = %e, path = %path.display(), "cannot open server log");
            (Stdio::null(), Stdio::null())
        }
    }
}

/// ` (log: <path>)` plus its last lines, for a startup failure message.
fn log_context(spec: &LlamaLaunchSpec) -> String {
    let Some(path) = spec.log_path.as_deref() else {
        return String::new();
    };
    match log_errors(path).or_else(|| log_tail(path)) {
        Some(tail) => format!(" (log: {})\n{tail}", path.display()),
        None => format!(" (log: {})", path.display()),
    }
}

/// Which managed server to launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerTarget<'a> {
    /// The `roles.main` model.
    Main,
    /// Any `models` key (main's key resolves to [`ServerTarget::Main`]).
    Model(&'a str),
}

/// Resolve the launch command, arguments, and endpoint for a managed model server.
pub fn resolve_backend_launch_spec(
    config: &WispConfig,
    target: ServerTarget<'_>,
) -> Result<LlamaLaunchSpec, InferenceError> {
    launch_spec_for(config, target_backend(config, target)?)
}

fn target_backend<'a>(
    config: &'a WispConfig,
    target: ServerTarget<'_>,
) -> Result<&'a BackendConfig, InferenceError> {
    Ok(match target {
        ServerTarget::Model(key) if config.role_keys.main.as_deref() != Some(key) => {
            config.model_endpoints.get(key).ok_or_else(|| {
                let have: Vec<&str> = config.model_endpoints.keys().map(String::as_str).collect();
                InferenceError::Config(format!(
                    "no models.{key} in init.lua (have: {})",
                    if have.is_empty() {
                        "none".to_string()
                    } else {
                        have.join(", ")
                    }
                ))
            })?
        }
        _ => &config.backend,
    })
}

/// Launch spec for one model endpoint (`exec.cmd`, or a pinned `llama-server` for `file = ...`).
/// Asks `llama-server` for its GPUs, so call it off the async threads.
pub fn launch_spec_for(
    config: &WispConfig,
    backend_cfg: &BackendConfig,
) -> Result<LlamaLaunchSpec, InferenceError> {
    let devices = devices_of(backend_cfg);
    launch_spec_with(config, backend_cfg, &devices, &Retry::default())
}

/// GPUs `backend`'s server can use, with the memory that is free now.
fn devices_of(backend: &BackendConfig) -> Vec<GpuDevice> {
    if backend.exec.cmd.is_some() || backend.kind != BackendKind::LlamaCpp {
        return Vec::new();
    }
    refresh_devices(&backend.llama.bin)
}

/// What earlier starts of the same server taught.
#[derive(Debug, Clone, Default)]
struct Retry {
    /// GPUs that turned out too small.
    full: Claims,
    /// Expect the model to be split between the GPU and the CPU.
    split: bool,
    /// Leave the draft model out.
    no_draft: bool,
    /// Use no GPU at all.
    cpu_only: bool,
    /// Start without what `on_server_start` chose.
    no_tuning: bool,
    /// The build does not know `-ngl auto`.
    count_layers: bool,
    /// The build takes `-fa` without a value.
    bare_flash_attn: bool,
    /// How to read the weights for a GPU.
    load: Load,
}

/// How a server reads the weights when the config does not say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Load {
    /// As `llama-server` does by default: memory-mapped.
    #[default]
    Default,
    /// Not mapped (`-lm none`).
    Unmapped,
    /// The same for builds that do not know `-lm` (`--no-mmap`).
    UnmappedOldFlag,
}

/// `llama-server` flags that choose how weights are read.
const LOAD_FLAGS: &[&str] = &[
    "-lm",
    "--load-mode",
    "--mmap",
    "--no-mmap",
    "--mlock",
    "-dio",
    "--direct-io",
    "-ndio",
    "--no-direct-io",
];

/// Whether the user chose how weights are read.
fn load_is_set(cfg: &LlamaServerConfig) -> bool {
    cfg.load_mode.is_some()
        || cfg.extra_args.iter().any(|a| {
            let flag = a.split('=').next().unwrap_or(a);
            LOAD_FLAGS.contains(&flag)
        })
}

/// Models that load onto a GPU only this way, so that later starts need not find out again.
static LOADS: Mutex<BTreeMap<String, Load>> = Mutex::new(BTreeMap::new());

fn learned_load(cfg: &LlamaServerConfig) -> Load {
    let loads = LOADS.lock().unwrap_or_else(PoisonError::into_inner);
    let known = cfg.model.as_ref().and_then(|m| loads.get(m));
    known.copied().unwrap_or_default()
}

/// Smallest context for which a model stays on a dedicated GPU instead of getting a larger one
/// that needs slower memory.
const GPU_CTX: u32 = 8192;

/// Decides where a server with this config would run.
type Planner<'a> = &'a dyn Fn(&LlamaServerConfig) -> Result<DevicePlan, InferenceError>;

/// `cfg` with the context size its server gets: the configured one, else the largest that fits
/// where `plan` puts the model.
fn with_context(
    config: &WispConfig,
    cfg: &LlamaServerConfig,
    devices: &[GpuDevice],
    plan: Planner<'_>,
) -> Result<LlamaServerConfig, InferenceError> {
    let with = |ctx: u32| LlamaServerConfig {
        ctx_size: Some(ctx),
        ..cfg.clone()
    };
    let by_ram = cpu_placement(config, cfg).ctx;
    let known = gguf_model_profile(cfg).filter(|m| m.ctx_mib_per_1k.is_some());
    let own_size = cfg.ctx_size.is_some() || cfg.side || config.models.num_ctx.is_some();
    let Some(model) = known.filter(|_| !own_size) else {
        return Ok(with(by_ram));
    };
    let host = probe_host_for_config(config);
    Ok(with(fitting_context(
        config,
        &host,
        model.max_ctx_trained,
        devices,
        &with,
        plan,
    )?))
}

/// Largest context for which a server `sized` for it fits where `plan` puts it.
fn fitting_context(
    config: &WispConfig,
    host: &HostCapabilities,
    trained: Option<u32>,
    devices: &[GpuDevice],
    sized: &dyn Fn(u32) -> LlamaServerConfig,
    plan: Planner<'_>,
) -> Result<u32, InferenceError> {
    let mode = config.resolved_active_mode_spec(
        host.preferred_inference_cores,
        host.physical_cores,
        host.total_ram_mib,
        host.available_ram_mib,
    );
    let ceiling = context_ceiling(&mode, trained);
    let budget = model_ram_budget_mib(host, config);
    let mut fits = None;
    for ctx in context_steps(ceiling) {
        let cfg = sized(ctx);
        let plan = plan(&cfg)?;
        if ctx >= GPU_CTX.min(ceiling) && plan.on_dedicated(devices) {
            fits = Some(ctx);
            break;
        }
        if fits.is_none() && plan.ram_mib(&cfg, devices) <= budget {
            fits = Some(ctx);
        }
    }
    Ok(bounded_context(fits.unwrap_or(0), ceiling, &mode))
}

/// GPU memory to keep free for main, which gets first pick, while its server is not running.
fn room_for_main(config: &WispConfig, backend: &BackendConfig) -> Claims {
    let main = &config.backend;
    if backend.same_server(main)
        || main.exec.cmd.is_some()
        || !main.is_wisp_managed()
        || is_up(main)
    {
        return Claims::new();
    }
    let devices = devices_of(main);
    let plan = |cfg: &LlamaServerConfig| plan_devices(cfg, &devices, true, &[]);
    let planned = with_context(config, &main.llama, &devices, &plan)
        .and_then(|llama| Ok((plan(&llama)?, llama)));
    match planned {
        Ok((plan, llama)) => plan.claims(&llama, &devices),
        Err(e) => {
            // Main's own start reports it.
            tracing::debug!("cannot tell which GPU main needs: {e}");
            Claims::new()
        }
    }
}

/// Whether something listens at `backend`'s address (its memory use is then already measured).
fn is_up(backend: &BackendConfig) -> bool {
    let url = backend.effective_url();
    if runs_on(&url).is_some() {
        return true;
    }
    if let Some(path) = url.strip_prefix("unix://") {
        return std::os::unix::net::UnixStream::connect(path).is_ok();
    }
    let address = url
        .split_once("://")
        .map_or(url.as_str(), |(_, rest)| rest)
        .split('/')
        .next()
        .unwrap_or_default();
    std::net::ToSocketAddrs::to_socket_addrs(address)
        .ok()
        .and_then(|mut found| found.next())
        .is_some_and(|a| {
            std::net::TcpStream::connect_timeout(&a, Duration::from_millis(300)).is_ok()
        })
}

fn launch_spec_with(
    config: &WispConfig,
    backend_cfg: &BackendConfig,
    devices: &[GpuDevice],
    retry: &Retry,
) -> Result<LlamaLaunchSpec, InferenceError> {
    if backend_cfg.exec.cmd.is_none()
        && backend_cfg.llama.model.is_none()
        && let Some(url) = backend_cfg.url.as_deref()
    {
        return Err(InferenceError::Config(format!(
            "this model is served by {url}; wisp only starts models declared with `file = ...`"
        )));
    }

    if let Some(cmd) = backend_cfg.exec.cmd.as_deref() {
        return Ok(LlamaLaunchSpec {
            program: cmd.to_string(),
            args: backend_cfg.exec.args.clone(),
            endpoint: backend_cfg.effective_url(),
            plan: DevicePlan::default(),
            ctx: None,
            ram_warning: None,
            log_path: Some(server_log_path_for(backend_cfg)),
        });
    }

    if backend_cfg.kind != BackendKind::LlamaCpp {
        return Err(InferenceError::Config(format!(
            "backend kind '{}' requires `exec.cmd` in init.lua to launch or manage its server process",
            backend_cfg.kind
        )));
    }

    let mut server_cfg = backend_cfg.llama.clone();
    if retry.no_draft {
        server_cfg.speculative = None;
    }
    let mut claimed = Claims::new();
    if !retry.cpu_only {
        claimed = room_for_main(config, backend_cfg);
        claimed.extend(retry.full.iter().cloned());
    }
    let main = backend_cfg.same_server(&config.backend);
    let plan_for = |cfg: &LlamaServerConfig| {
        if retry.cpu_only {
            return Ok(DevicePlan::default());
        }
        let mut plan = plan_devices(cfg, devices, main, &claimed)?;
        if let Some(gpu) = plan.gpu.as_mut() {
            if retry.count_layers && gpu.whole {
                gpu.layers = Some(ALL_LAYERS);
            }
            gpu.whole &= !retry.split;
        }
        Ok(plan)
    };
    let mut server_cfg = with_context(config, &server_cfg, devices, &plan_for)?;
    let plan = plan_for(&server_cfg)?;
    if plan.uses_gpu() && !load_is_set(&server_cfg) {
        match retry.load {
            Load::Default => {}
            Load::Unmapped => server_cfg.load_mode = Some("none".to_string()),
            Load::UnmappedOldFlag => server_cfg.extra_args.push("--no-mmap".to_string()),
        }
    }
    if retry.bare_flash_attn && server_cfg.flash_attn {
        server_cfg.flash_attn = false;
        server_cfg.extra_args.insert(0, "-fa".to_string());
    }
    let placement = resolve_placement(config, &server_cfg, &plan, !devices.is_empty());
    let host = probe_host_for_config(config);
    let ram_warning = ram_warning(
        &server_name(backend_cfg),
        plan.ram_mib(&server_cfg, devices),
        host.available_ram_mib,
        config.effective_keep_free_ram_mib(host.total_ram_mib),
    );
    let endpoint = backend_cfg
        .url
        .clone()
        .unwrap_or_else(|| server_cfg.endpoint_url());
    let (program, args) = build_llama_server_argv(&server_cfg, &placement)?;
    Ok(LlamaLaunchSpec {
        program,
        args,
        endpoint,
        plan,
        ctx: Some(placement.ctx),
        ram_warning,
        log_path: Some(server_log_path_for(backend_cfg)),
    })
}

/// Says so when a server needs more RAM than is free without what wisp keeps for other programs.
fn ram_warning(name: &str, needed: u64, free: u64, keep_free: u64) -> Option<String> {
    let gib = |mib: u64| format!("{:.1} GiB", mib as f64 / 1024.0);
    (needed > free.saturating_sub(keep_free)).then(|| {
        format!(
            "{name} needs about {} of RAM; {} is free, and wisp keeps {} of that for other \
             programs. It may run very slowly or be stopped by the system: use a smaller model or \
             `ctx`, or close programs",
            gib(needed),
            gib(free),
            gib(keep_free)
        )
    })
}

/// Where `backend`'s model runs in words, and whether it is loaded there; otherwise where it would
/// go now, with a warning if the RAM is too small for that. May ask `llama-server` for its GPUs, so call it off the async threads.
#[must_use]
pub fn describe_placement(
    config: &WispConfig,
    backend: &BackendConfig,
) -> (String, bool, Option<String>) {
    if let Some(on) = runs_on(&backend.effective_url()) {
        return (on.text, true, None);
    }
    if is_up(backend) {
        return ("a server this wisp did not start".to_string(), true, None);
    }
    let devices = devices_of(backend);
    match launch_spec_with(config, backend, &devices, &Retry::default()) {
        Ok(spec) => {
            let text = spec.plan.describe(&backend.llama, &devices);
            (text, false, spec.ram_warning)
        }
        Err(e) => (e.to_string(), false, None),
    }
}

/// More layers than any model has.
const ALL_LAYERS: u32 = 999;

/// What `on_server_start` learns about a server wisp is about to start.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ServerStart {
    /// The model file's name without `.gguf`.
    pub model: String,
    /// Whether it serves `roles.main`.
    pub main: bool,
    /// `"gpu"` (all of it), `"split"` (a GPU and the CPU) or `"cpu"`.
    pub runs_on: &'static str,
    /// Device ids it uses.
    pub devices: Vec<String>,
    /// It uses only GPUs with memory of their own.
    pub dedicated: bool,
    /// Context size in tokens.
    pub ctx: Option<u32>,
}

/// Chooses server settings that depend on where the model runs.
#[async_trait]
pub trait ServerTuner: Send + Sync {
    /// The settings to start `backend` with, or why the choice cannot be used.
    async fn tune(
        &self,
        backend: &BackendConfig,
        start: &ServerStart,
    ) -> Result<LlamaServerConfig, String>;
}

/// One attempt to start a server.
struct Launch {
    spec: LlamaLaunchSpec,
    devices: Vec<GpuDevice>,
    /// The backend with the tuner's settings.
    backend: BackendConfig,
    /// Why the tuner's settings were left out.
    problem: Option<String>,
}

/// Plan a launch, let `tuner` adjust it for the hardware it lands on, and plan it again.
async fn tuned_launch(
    config: &WispConfig,
    backend: &BackendConfig,
    retry: &Retry,
    tuner: Option<&dyn ServerTuner>,
) -> Result<Launch, InferenceError> {
    let plan = |backend: &BackendConfig, devices: Option<Vec<GpuDevice>>| {
        let (config, backend, retry) = (config.clone(), backend.clone(), retry.clone());
        async move {
            tokio::task::spawn_blocking(move || {
                let devices = devices.unwrap_or_else(|| devices_of(&backend));
                launch_spec_with(&config, &backend, &devices, &retry).map(|spec| (spec, devices))
            })
            .await
            .map_err(|e| InferenceError::Backend(format!("GPU device probe failed: {e}")))?
        }
    };
    let (spec, devices) = plan(backend, None).await?;
    let mut launch = Launch {
        spec,
        devices,
        backend: backend.clone(),
        problem: None,
    };
    let Some(tuner) = tuner.filter(|_| backend.exec.cmd.is_none()) else {
        return Ok(launch);
    };
    let gpu = launch.spec.plan.gpu.as_ref();
    let start = ServerStart {
        model: server_name(backend),
        main: backend.same_server(&config.backend),
        runs_on: match gpu {
            Some(g) if g.whole => "gpu",
            Some(_) => "split",
            None => "cpu",
        },
        devices: gpu.map(|g| g.devices.clone()).unwrap_or_default(),
        dedicated: launch.spec.plan.on_dedicated(&launch.devices),
        ctx: launch.spec.ctx,
    };
    let mut tuned = backend.clone();
    let planned = match tuner.tune(backend, &start).await {
        Ok(llama) if llama == backend.llama => return Ok(launch),
        Ok(llama) => {
            tuned.llama = llama;
            match check_model_files(&tuned.llama) {
                Ok(()) => plan(&tuned, Some(launch.devices.clone())).await,
                Err(e) => Err(e),
            }
            .map_err(|e| e.to_string())
        }
        Err(e) => Err(e),
    };
    match planned {
        // The answer was given for this placement; it may be wrong for another one.
        Ok((spec, _)) if spec.plan.gpu != launch.spec.plan.gpu => {
            launch.problem = Some(format!(
                "on_server_start: its flags would move {} to other hardware; ignored",
                start.model
            ));
        }
        Ok((spec, _)) => (launch.spec, launch.backend) = (spec, tuned),
        Err(e) => {
            launch.problem = Some(format!("on_server_start for {}: {e}; ignored", start.model));
        }
    }
    Ok(launch)
}

/// The launch `start_managed_server` would try first, and a warning when `tuner`'s settings were
/// left out.
///
/// # Errors
/// Returns [`InferenceError`] when the target cannot be started by wisp.
pub async fn tuned_launch_spec(
    config: &WispConfig,
    target: ServerTarget<'_>,
    tuner: &dyn ServerTuner,
) -> Result<(LlamaLaunchSpec, Option<String>), InferenceError> {
    let backend = target_backend(config, target)?;
    let launch = tuned_launch(config, backend, &Retry::default(), Some(tuner)).await?;
    Ok((launch.spec, launch.problem))
}

/// Get hold of `backend`'s server, starting it unless it is up, and wait until it is healthy (see
/// [`ready_timeout`]).
///
/// There is one server per endpoint: one this wisp runs already is shared, and one that another
/// program runs, or is loading, is used ([`ManagedServer::is_external`]).
///
/// A start that hangs with a GPU is tried again without memory-mapping the weights, which some
/// drivers cannot copy from. One that fails is tried with less: without the draft model on its
/// GPU, then on the CPU. [`runs_on`] then tells where the model ended up, and
/// [`super::take_start_notices`] what went differently from the config.
///
/// # Errors
/// Returns [`InferenceError`] if the launch spec is invalid, the process exits early, or it never
/// becomes healthy in time.
pub async fn start_managed_server(
    config: &WispConfig,
    backend: &BackendConfig,
    tuner: Option<&dyn ServerTuner>,
) -> Result<ManagedServer, InferenceError> {
    let endpoint = backend.effective_url();
    let turn = turn(&endpoint);
    let _turn = turn.lock().await;
    if let Some(server) = ManagedServer::shared(&endpoint) {
        return Ok(server);
    }
    let limit = ready_timeout(backend, true);
    if backend_healthy(backend).await {
        return Ok(ManagedServer::external());
    }
    let _lock = StartLock::acquire(&endpoint, limit).await?;
    // Another wisp may have started it meanwhile, or somebody else without a lock.
    if ready_after_loading(backend, limit).await? {
        return Ok(ManagedServer::external());
    }
    let (mut server, registration) = start_new_server(config, backend, tuner).await?;
    server.share(&endpoint, registration);
    Ok(server)
}

/// Start `backend`'s server, whose address must be free.
async fn start_new_server(
    config: &WispConfig,
    backend: &BackendConfig,
    tuner: Option<&dyn ServerTuner>,
) -> Result<(ManagedServer, Option<Registration>), InferenceError> {
    /// One start at a time: each sees the GPU memory the one before it took.
    static STARTING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    if let Some(warning) = parallel_slot_warning(config, backend) {
        tracing::warn!("{warning}");
    }
    if let Some(warning) = mlock_limit_warning(backend, probe_memlock_soft_bytes()) {
        tracing::warn!("{warning}");
    }
    if backend.exec.cmd.is_some() {
        let spec = launch_spec_with(config, backend, &[], &Retry::default())?;
        return spawn_until_healthy(backend, &spec)
            .await
            .map(|server| (server, None))
            .map_err(|failed| failed.error);
    }
    let configured = backend;
    check_model_files(&configured.llama)?;
    let _starting = STARTING.lock().await;
    let name = server_name(backend);
    let mut retry = Retry {
        load: learned_load(&backend.llama),
        ..Retry::default()
    };
    // Told only if a later try works; otherwise the last error says it all.
    let mut fallbacks = Vec::new();
    loop {
        let asked = tuner.filter(|_| !retry.no_tuning);
        let Launch {
            spec,
            devices,
            backend: tuned,
            problem,
        } = tuned_launch(config, configured, &retry, asked).await?;
        if let Some(problem) = problem.filter(|p| !fallbacks.contains(p)) {
            fallbacks.push(problem);
        }
        let backend = &tuned;
        match spawn_until_healthy(backend, &spec).await {
            Ok(server) => {
                let report = offload_report(&spec, !retry.no_draft && has_draft(&backend.llama));
                let expected_whole = spec.plan.gpu.as_ref().is_some_and(|g| g.whole);
                if expected_whole && report.is_some_and(|r| !r.whole) && !retry.split {
                    // It got the one thread a GPU model needs; the layers left on the CPU need
                    // more, or a device that holds all of them.
                    tracing::info!("{name} does not fit on its GPU; starting it again");
                    server.stop().await;
                    let main = backend.same_server(&config.backend);
                    match spec.plan.gpu.as_ref() {
                        Some(g) if is_auto(&backend.llama) && !main => {
                            let keys = g.devices.iter().map(|id| hardware_key(id, &devices));
                            retry.full.extend(keys.map(|key| (key, u64::MAX)));
                        }
                        _ => retry.split = true,
                    }
                    continue;
                }
                let on = where_it_runs(backend, &spec.plan, report, &devices, &retry);
                tracing::info!("{name} runs on {}", on.text);
                if backend.llama.device.is_some()
                    && !is_auto(&backend.llama)
                    && backend.llama.gpu_layers.is_none()
                    && let Some(r) = report.filter(|r| !r.whole)
                {
                    notice(format!(
                        "{name} does not fit on its device: {} of {} layers are on the GPU and the \
                         rest runs on the CPU, which is slower",
                        r.on_gpu, r.total
                    ));
                }
                let registration = register(backend.effective_url(), on);
                if retry.load != Load::Default
                    && spec.plan.uses_gpu()
                    && let Some(model) = backend.llama.model.clone()
                {
                    let mut loads = LOADS.lock().unwrap_or_else(PoisonError::into_inner);
                    if loads.insert(model, retry.load).is_none() {
                        fallbacks.push(format!(
                            "{name} loaded on the GPU that way. Set `llama = {{ load_mode = \
                             \"none\" }}` on the model in init.lua to skip the attempt that hangs"
                        ));
                    }
                }
                fallbacks.extend(spec.ram_warning);
                fallbacks.into_iter().for_each(notice);
                return Ok((server, Some(registration)));
            }
            Err(StartFailure { error: e, hung }) => {
                let auto_layers = spec.plan.gpu.as_ref().is_some_and(|g| g.layers.is_none());
                if auto_layers && !retry.count_layers && refuses_auto_layers(&e.to_string()) {
                    retry.count_layers = true;
                } else if retry.load == Load::Unmapped && refuses_load_mode(&e.to_string()) {
                    retry.load = Load::UnmappedOldFlag;
                } else if backend.llama.flash_attn
                    && !retry.bare_flash_attn
                    && refuses_flash_attn_value(&e.to_string())
                {
                    retry.bare_flash_attn = true;
                } else if hung
                    && retry.load == Load::Default
                    && spec.plan.uses_gpu()
                    && !load_is_set(&backend.llama)
                {
                    fallbacks.push(format!(
                        "{name} hung while it was loaded onto the GPU; trying without memory \
                         mapping"
                    ));
                    retry.load = Load::Unmapped;
                } else if backend.llama != configured.llama && !retry.no_tuning {
                    fallbacks.push(format!(
                        "{name} did not start with the flags from on_server_start; trying without \
                         them ({e})"
                    ));
                    retry.no_tuning = true;
                } else if spec.plan.draft_device.is_some() {
                    fallbacks.push(format!(
                        "{name} did not start with its draft model on a GPU; trying without the \
                         draft model ({e})"
                    ));
                    retry.no_draft = true;
                } else if spec.plan.gpu.is_some() {
                    fallbacks.push(format!(
                        "{name} did not start on the GPU; using the CPU ({e})"
                    ));
                    retry.cpu_only = true;
                } else {
                    return Err(e);
                }
            }
        }
    }
}

/// Whether a start failed because an older `llama-server` wants a number after `-ngl`.
fn refuses_auto_layers(error: &str) -> bool {
    error.contains("argument \"-ngl\"") || error.contains("argument: -ngl")
}

/// Whether a start failed because an older `llama-server` has no `-lm`.
fn refuses_load_mode(error: &str) -> bool {
    error.contains("argument: -lm") || error.contains("argument \"-lm\"")
}

/// Whether a start failed because an older `llama-server` takes `-fa` alone and then stumbles over
/// the `on` after it.
fn refuses_flash_attn_value(error: &str) -> bool {
    error
        .lines()
        .any(|l| l.trim_end().ends_with("invalid argument: on"))
}

fn has_draft(cfg: &LlamaServerConfig) -> bool {
    cfg.speculative.as_ref().is_some_and(|s| s.draft.is_some())
}

/// Name of `backend`'s model for messages.
fn server_name(backend: &BackendConfig) -> String {
    let file = backend.llama.model.as_deref();
    file.and_then(|m| model_stem(Path::new(m)))
        .or_else(|| backend.model.clone())
        .unwrap_or_else(|| "the model".to_string())
}

/// What the log of the running server says about its layers.
fn offload_report(spec: &LlamaLaunchSpec, has_draft: bool) -> Option<OffloadReport> {
    const LOG_BYTES: u64 = 512 * 1024;
    spec.plan.gpu.as_ref()?;
    let file = std::fs::File::open(spec.log_path.as_deref()?).ok()?;
    let mut raw = Vec::new();
    file.take(LOG_BYTES).read_to_end(&mut raw).ok()?;
    parse_offload_report(&String::from_utf8_lossy(&raw), has_draft)
}

/// Where a started server runs: the plan, corrected by what its log reports.
fn where_it_runs(
    backend: &BackendConfig,
    plan: &DevicePlan,
    report: Option<OffloadReport>,
    devices: &[GpuDevice],
    retry: &Retry,
) -> RunsOn {
    let mut cfg = backend.llama.clone();
    if retry.no_draft {
        cfg.speculative = None;
    }
    let mut plan = plan.clone();
    let mut layers = String::new();
    if let (Some(gpu), Some(r)) = (plan.gpu.as_mut(), report) {
        gpu.whole = r.whole && !moves_layers(&cfg);
        if r.on_gpu < r.total {
            layers = format!(" ({} of {} layers on the GPU)", r.on_gpu, r.total);
        }
    }
    let mut text = format!("{}{layers}", plan.describe(&cfg, devices));
    if retry.cpu_only {
        text = "CPU (it did not start on the GPU)".to_string();
    }
    RunsOn {
        hardware: plan.hardware(&cfg, devices),
        text,
    }
}

/// Why a server did not become ready.
struct StartFailure {
    error: InferenceError,
    /// It was still running, but did not get ready.
    hung: bool,
}

impl From<InferenceError> for StartFailure {
    fn from(error: InferenceError) -> Self {
        Self { error, hung: false }
    }
}

/// Notices a server that stopped making progress while it loads the weights. Later stages may be
/// silent for long: a driver compiles its shaders then.
struct LoadWatch<'a> {
    log: Option<&'a Path>,
    limit: Duration,
    size: u64,
    since: Instant,
}

impl LoadWatch<'_> {
    fn is_stuck(&mut self) -> bool {
        let Some(log) = self.log else { return false };
        let size = std::fs::metadata(log).map_or(0, |m| m.len());
        if size != self.size {
            (self.size, self.since) = (size, Instant::now());
        }
        if self.since.elapsed() < self.limit {
            return false;
        }
        // Do not read the log again on every poll.
        self.since = Instant::now();
        let tail = log_tail(log).unwrap_or_default();
        let mut lines = tail.lines().rev().map(str::trim);
        // Progress is a line of dots.
        lines
            .find(|l| !l.trim_matches('.').is_empty())
            .is_some_and(|l| l.contains("load_tensors:"))
    }
}

/// Spawn `spec` and wait until `backend` answers its health check.
async fn spawn_until_healthy(
    backend: &BackendConfig,
    spec: &LlamaLaunchSpec,
) -> Result<ManagedServer, StartFailure> {
    remove_dead_socket(backend).await;
    let (stdout, stderr) = server_log_stdio(spec.log_path.as_deref());
    let mut cmd = tokio::process::Command::new(&spec.program);
    cmd.args(&spec.args)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    if let Some(ref cwd) = backend.exec.cwd {
        cmd.current_dir(cwd);
    }
    if !backend.exec.env.is_empty() {
        cmd.envs(&backend.exec.env);
    }
    let mut server = ManagedServer::spawn(cmd)
        .map_err(|e| InferenceError::Backend(format!("cannot start `{}`: {e}", spec.program)))?;

    let on_gpu = spec.plan.uses_gpu();
    let (started, timeout) = (Instant::now(), ready_timeout(backend, on_gpu));
    let mut watch = LoadWatch {
        log: spec.log_path.as_deref().filter(|_| on_gpu),
        limit: load_time(backend),
        size: 0,
        since: Instant::now(),
    };
    while started.elapsed() < timeout {
        if let Some(status) = server.exit_status() {
            return Err(InferenceError::Backend(format!(
                "`{}` exited early with {status}{}",
                shown_program(spec),
                log_context(spec)
            ))
            .into());
        }
        if backend_healthy(backend).await {
            return Ok(server);
        }
        if watch.is_stuck() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    server.stop().await;
    Err(StartFailure {
        error: InferenceError::Backend(format!(
            "timed out waiting for `{}` at {}{}",
            shown_program(spec),
            spec.endpoint,
            log_context(spec)
        )),
        hung: true,
    })
}

/// Warning for a wisp-run llama-server with `parallel` (`-np`) above 1: llama-server splits
/// `-c` between its slots, so each conversation only gets `ctx / parallel` tokens. Main runs
/// one conversation on one slot, so extra slots there only take memory and context.
#[must_use]
pub fn parallel_slot_warning(config: &WispConfig, backend: &BackendConfig) -> Option<String> {
    let n = backend.llama.parallel;
    if n <= 1 || backend.exec.cmd.is_some() || backend.kind != BackendKind::LlamaCpp {
        return None;
    }
    let ctx = resolve_placement(config, &backend.llama, &DevicePlan::default(), false)
        .ctx
        .max(256);
    let per_slot = ctx / n;
    Some(if backend.same_server(&config.backend) {
        format!(
            "main's llama-server runs with parallel = {n}: wisp uses one slot for main, so each slot \
             gets only {per_slot} of {ctx} context tokens and the rest is unused; set parallel = 1 on main's model"
        )
    } else {
        format!(
            "llama-server at {} runs with parallel = {n}: the {ctx}-token context is split, so each \
             slot gets only {per_slot} tokens; raise ctx to give each slot more",
            backend.effective_url()
        )
    })
}

/// Warning for `load_mode = "mlock"` when the inherited `RLIMIT_MEMLOCK` (`memlock_bytes`,
/// `None` = unlimited) is smaller than the GGUF: llama.cpp then loads without locking, and the
/// weights can be paged out under pressure.
#[must_use]
pub fn mlock_limit_warning(backend: &BackendConfig, memlock_bytes: Option<u64>) -> Option<String> {
    if backend.llama.load_mode.as_deref() != Some("mlock") || backend.exec.cmd.is_some() {
        return None;
    }
    let limit = memlock_bytes?;
    let size = model_bytes(Path::new(backend.llama.model.as_deref()?))?;
    (limit < size).then(|| {
        format!(
            "load_mode = \"mlock\" cannot lock {:.1} GiB: RLIMIT_MEMLOCK is {} MiB, so the weights stay \
             pageable; raise it (systemd: LimitMEMLOCK=infinity, NixOS user units: \
             systemd.user.extraConfig = \"DefaultLimitMEMLOCK=infinity\")",
            size as f64 / f64::from(1u32 << 30),
            limit / (1024 * 1024)
        )
    })
}

/// A server killed without cleanup (e.g. by a daemon restart) leaves its unix socket file
/// behind, and `llama-server` refuses to bind an existing path. Remove it when it is a socket
/// that nobody listens on. A server that is busy or still loads its model keeps its socket.
pub async fn remove_dead_socket(backend: &BackendConfig) {
    use std::os::unix::fs::FileTypeExt;
    let host = backend.llama.host.trim();
    let host = host.strip_prefix("http+").unwrap_or(host);
    let host = host.strip_prefix("unix://").unwrap_or(host);
    if !host.starts_with('/') {
        return;
    }
    let is_socket = std::fs::symlink_metadata(host).is_ok_and(|m| m.file_type().is_socket());
    if !is_socket {
        return;
    }
    let refused = tokio::net::UnixStream::connect(host)
        .await
        .is_err_and(|e| e.kind() == std::io::ErrorKind::ConnectionRefused);
    if refused {
        tracing::info!(socket = %host, "removing stale model server socket");
        if let Err(e) = std::fs::remove_file(host) {
            tracing::warn!(socket = %host, "cannot remove the stale socket: {e}");
        }
    }
}

/// How long a starting server may take: `exec.ready_timeout_secs`, but at least what loading
/// its GGUF needs (about 15 s plus 6 s per GiB, e.g. ~2 min for a 20 GiB model with `mlock`).
/// Only a longer `exec.ready_timeout_secs` makes that more than 5 minutes. A GPU gets two minutes more: the driver compiles its shaders at the first
/// start (20 s measured on a laptop, 1 s once they are cached), and giving up would leave the
/// model on the CPU. A server that crashes is noticed at once either way.
fn ready_timeout(backend: &BackendConfig, on_gpu: bool) -> Duration {
    const SHADERS_SECS: u64 = 120;
    let shaders = if on_gpu { SHADERS_SECS } else { 0 };
    start_limit(backend, shaders)
}

/// How long a server may load weights without any sign of progress.
fn load_time(backend: &BackendConfig) -> Duration {
    if cfg!(test) {
        return Duration::from_millis(1500);
    }
    start_limit(backend, 0)
}

/// The expected load time plus `extra_secs`, at most 5 minutes unless the config allows more.
fn start_limit(backend: &BackendConfig, extra_secs: u64) -> Duration {
    const MAX_ESTIMATE_SECS: u64 = 300;
    let secs = expected_load_secs(backend).saturating_add(extra_secs);
    Duration::from_secs(
        secs.min(MAX_ESTIMATE_SECS)
            .max(backend.exec.ready_timeout_secs),
    )
}

fn expected_load_secs(backend: &BackendConfig) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    let file_gib = backend
        .llama
        .model
        .as_deref()
        .and_then(|p| model_bytes(Path::new(p)))
        .map_or(0, |bytes| bytes.div_ceil(GIB));
    backend.exec.ready_timeout_secs.max(15 + 6 * file_gib)
}

/// What wisp knows about a GGUF before its server runs: name, file size, and the parameter
/// count read from the name (else estimated from the size). `None` without a readable file.
fn gguf_model_profile(server_cfg: &LlamaServerConfig) -> Option<ModelProfile> {
    let path = Path::new(server_cfg.model.as_deref()?);
    let size = model_bytes(path)?;
    let name = model_stem(path)?;
    let header = read_numbers(path);
    let trained = header
        .as_ref()
        .and_then(|h| h.get("context_length")?.first().copied())
        .and_then(|n| u32::try_from(n).ok());
    let (ctk, ctv) = (
        server_cfg.cache_type_k.as_deref(),
        server_cfg.cache_type_v.as_deref(),
    );
    let params = estimate_params_billions(&name, size);
    Some(ModelProfile {
        name,
        backend: BackendKind::LlamaCpp,
        param_billions: params.unwrap_or_default(),
        quantization: None,
        size_mib: size / (1024 * 1024),
        max_ctx_trained: trained,
        served_ctx: None,
        ctx_mib_per_1k: header.and_then(|h| context_mib_per_1k(&h, ctk, ctv)),
        fits_ctx: None,
        class: class_of(params),
        supports_tools: true,
    })
}

/// Cores, threads and context for a managed server that runs where `plan` says
/// (`server_cfg.side` = the reserved side cores). `gpus_listed`: its build can use a GPU.
#[must_use]
pub fn resolve_placement(
    config: &WispConfig,
    server_cfg: &LlamaServerConfig,
    plan: &DevicePlan,
    gpus_listed: bool,
) -> ServerPlacement {
    let mut place = cpu_placement(config, server_cfg);
    place.gpu.clone_from(&plan.gpu);
    place.draft_device.clone_from(&plan.draft_device);
    place.hide_gpus = gpus_listed && plan.gpu.is_none() && !moves_layers(server_cfg);
    let cpu_draft = has_draft(server_cfg) && plan.draft_device.is_none();
    if plan.gpu.as_ref().is_some_and(|g| g.whole) && !cpu_draft && server_cfg.threads.is_none() {
        // The CPU only hands work to the GPU. More threads would spin on the cores that a model
        // on the CPU computes with (docs/BENCHMARKS.md).
        place.cpus = driver_cpus(&probe_host_for_config(config));
        place.batch_cpus.clone_from(&place.cpus);
        place.threads = 1;
        place.threads_batch = server_cfg.threads_batch;
    }
    place
}

/// Cores for a server that only drives a GPU: away from the compute cores where there are others.
fn driver_cpus(host: &wisp_proto::HostCapabilities) -> Vec<usize> {
    let spare = |ids: &[usize]| -> Vec<usize> {
        let taken =
            |id: &usize| host.compute_cpu_ids.contains(id) || host.side_cpu_ids.contains(id);
        ids.iter().copied().filter(|id| !taken(id)).collect()
    };
    let mut others = host.harness_cpu_ids.clone();
    others.extend(&host.os_cpu_ids);
    others.sort_unstable();
    [spare(&host.efficiency_cpu_ids), spare(&others)]
        .into_iter()
        .find(|ids| !ids.is_empty())
        .unwrap_or_else(|| host.compute_cpu_ids.clone())
}

fn cpu_placement(config: &WispConfig, server_cfg: &LlamaServerConfig) -> ServerPlacement {
    let host = probe_host_for_config(config);
    // Size the server for the GGUF it loads: without it the profile falls back to the
    // smallest model class and its context cap.
    let gguf = gguf_model_profile(server_cfg);
    // The profile is about `config.backend`: this server, on this machine, not main's.
    let placed = WispConfig {
        backend: BackendConfig {
            kind: BackendKind::LlamaCpp,
            llama: server_cfg.clone(),
            remote: Some(false),
            ..BackendConfig::primary_default()
        },
        ..config.clone()
    };
    let profile = compute_adaptive_profile(
        &host,
        gguf.as_slice(),
        &placed,
        gguf.as_ref().map(|m| m.name.as_str()),
    );

    if server_cfg.side {
        let cpus = if host.side_cpu_ids.is_empty() {
            host.compute_cpu_ids.clone()
        } else {
            host.side_cpu_ids.clone()
        };
        ServerPlacement {
            batch_cpus: cpus.clone(),
            cpus,
            threads: server_cfg.threads.unwrap_or(profile.side_threads).max(1),
            threads_batch: server_cfg.threads_batch,
            ctx: server_cfg.ctx_size.unwrap_or(2048),
            gpu: None,
            hide_gpus: false,
            draft_device: None,
        }
    } else {
        // Decode is bandwidth-bound and waits on the slowest thread: P-cores only.
        // Prefill is compute-bound: add E-cores when the mode allows it (`prefill_e_cores`).
        let cpus = host.compute_cpu_ids.clone();
        let use_e_cores = !host.efficiency_cpu_ids.is_empty()
            && (server_cfg.threads_batch.is_some() || config.prefill_e_cores());
        let mut batch_cpus = cpus.clone();
        if use_e_cores {
            batch_cpus.extend(host.efficiency_cpu_ids.iter().copied());
            batch_cpus.sort_unstable();
            batch_cpus.dedup();
        }
        let threads_batch = server_cfg
            .threads_batch
            .or_else(|| use_e_cores.then_some(batch_cpus.len()));
        ServerPlacement {
            cpus,
            batch_cpus,
            threads: server_cfg
                .threads
                .unwrap_or(profile.inference_threads)
                .max(1),
            threads_batch,
            ctx: server_cfg.ctx_size.unwrap_or(profile.max_num_ctx),
            gpu: None,
            hide_gpus: false,
            draft_device: None,
        }
    }
}

/// `--spec-type` values accepted by the supported `llama-server` builds.
pub const SPEC_TYPES: &[&str] = &[
    "none",
    "draft-simple",
    "draft-eagle3",
    "draft-mtp",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "ngram-mod",
    "ngram-cache",
];

/// CPU placement and sizing for one managed `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerPlacement {
    /// Decode CPUs (`-t` threads pinned here).
    pub cpus: Vec<usize>,
    /// Prompt-processing CPUs (`-tb` threads); equal to `cpus` unless E-cores are added.
    pub batch_cpus: Vec<usize>,
    /// Decode threads (`-t`).
    pub threads: usize,
    /// Prompt-processing threads (`-tb`), when different from `threads`.
    pub threads_batch: Option<usize>,
    /// Context size (`-c`).
    pub ctx: u32,
    /// GPU offload of the model (`-ngl`, `-dev`; `None` = the CPU).
    pub gpu: Option<GpuOffload>,
    /// Keep a model that runs on the CPU off the GPUs (`-dev none`): with `-ngl 0` alone,
    /// llama-server still reads prompts on one.
    pub hide_gpus: bool,
    /// Device for the speculative draft model (`-devd`; `None` = the CPU).
    pub draft_device: Option<String>,
}

/// Hex CPU mask (`0x...`) for `llama-server -C` / `-Cb`.
#[must_use]
pub fn cpu_mask_hex(cpus: &[usize]) -> String {
    let Some(&max) = cpus.iter().max() else {
        return "0x0".to_string();
    };
    let mut nibbles = vec![0u8; max / 4 + 1];
    for &c in cpus {
        nibbles[c / 4] |= 1 << (c % 4);
    }
    let digits: String = nibbles
        .iter()
        .rev()
        .map(|n| char::from_digit(u32::from(*n), 16).unwrap_or('0'))
        .collect();
    let trimmed = digits.trim_start_matches('0');
    format!("0x{}", if trimmed.is_empty() { "0" } else { trimmed })
}

/// Build a `llama-server` `(program, args)` launch specification, pinned with `taskset` where that
/// works and by llama-server itself elsewhere.
pub fn build_llama_server_argv(
    cfg: &LlamaServerConfig,
    place: &ServerPlacement,
) -> Result<(String, Vec<String>), InferenceError> {
    let model = cfg.model.as_deref().ok_or_else(|| {
        InferenceError::Config(
            "no GGUF to load: set `file = \"/path/model.gguf\"` on the model in init.lua"
                .to_string(),
        )
    })?;

    // More threads than pinned CPUs only wait for each other.
    let threads = match place.cpus.len() {
        0 => place.threads.max(1),
        n => place.threads.clamp(1, n),
    };
    let ctx_size = place.ctx.max(256);

    let raw_host = cfg.host.trim();
    let unix_sock = raw_host
        .strip_prefix("unix://")
        .or_else(|| raw_host.strip_prefix("http+unix://"))
        .or_else(|| raw_host.starts_with('/').then_some(raw_host));

    let mut a = vec![
        "-m".to_string(),
        model.to_string(),
        "--host".to_string(),
        unix_sock.unwrap_or(raw_host).to_string(),
    ];
    let mut push = |flag: &str, val: String| {
        a.push(flag.to_string());
        a.push(val);
    };
    if unix_sock.is_none() {
        push("--port", cfg.port.to_string());
    }
    push("-t", threads.to_string());
    // More prefill threads than pinned prefill CPUs only oversubscribes them: measured on a
    // 5-CPU pin, `-tb 8` prefilled ~25% slower than `-tb 5` (docs/BENCHMARKS.md).
    let threads_batch = place.threads_batch.map(|tb| match place.batch_cpus.len() {
        0 => tb.max(1),
        n => tb.clamp(1, n),
    });
    if let Some(tb) = threads_batch.filter(|tb| *tb != threads) {
        push("-tb", tb.to_string());
    }
    let mut pin: Vec<usize> = place
        .cpus
        .iter()
        .chain(&place.batch_cpus)
        .copied()
        .collect();
    pin.sort_unstable();
    pin.dedup();
    let by_taskset = can_pin(&pin);
    let split_batch = !place.cpus.is_empty() && place.batch_cpus != place.cpus;
    if split_batch || (!by_taskset && !place.cpus.is_empty()) {
        push("-C", cpu_mask_hex(&place.cpus));
        push("-Cb", cpu_mask_hex(&place.batch_cpus));
    }
    push("-c", ctx_size.to_string());
    // Always explicit, since a GPU build defaults to `-ngl auto`. (`extra_args` come last, so a
    // user can still override this.)
    match place.gpu.as_ref() {
        Some(offload) => {
            if !offload.devices.is_empty() {
                push("-dev", offload.devices.join(","));
            }
            // The log then tells how many layers fit (nothing extra per token).
            push("-lv", "4".to_string());
            // `auto` fits as many layers as the free GPU memory holds.
            let layers = offload.layers.map_or("auto".to_string(), |n| n.to_string());
            push("-ngl", layers);
        }
        None => {
            if place.hide_gpus {
                push("-dev", "none".to_string());
            }
            push("-ngl", "0".to_string());
        }
    }
    push("-np", cfg.parallel.max(1).to_string());
    if cfg.flash_attn {
        push("-fa", "on".to_string());
    }
    if let Some(ctk) = cfg.cache_type_k.as_deref() {
        push("-ctk", ctk.to_string());
    }
    if let Some(ctv) = cfg.cache_type_v.as_deref() {
        push("-ctv", ctv.to_string());
    }
    if let Some(b) = cfg.batch_size {
        push("-b", b.to_string());
    }
    if let Some(ub) = cfg.ubatch_size {
        push("-ub", ub.to_string());
    }
    if cfg.cache_reuse > 0 {
        push("--cache-reuse", cfg.cache_reuse.to_string());
    }
    if let Some(lm) = cfg.load_mode.as_deref() {
        push("-lm", lm.to_string());
    }
    if let Some(poll) = cfg.poll {
        push("--poll", poll.min(100).to_string());
    }
    if cfg.lazy_mode {
        push("--lazy-mode", "on".to_string());
    }
    if let Some(sp) = cfg.speculative.as_ref() {
        let kind = match (sp.kind.as_deref(), sp.draft.is_some()) {
            (Some(k), _) => k.to_string(),
            (None, true) => "draft-simple".to_string(),
            (None, false) => "none".to_string(),
        };
        for k in kind.split(',') {
            if !SPEC_TYPES.contains(&k.trim()) {
                return Err(InferenceError::Config(format!(
                    "speculative.type = \"{k}\": expected one of {}",
                    SPEC_TYPES.join(", ")
                )));
            }
        }
        let uses_draft = kind.split(',').any(|k| k.trim().starts_with("draft"));
        if uses_draft && sp.draft.is_none() && kind.contains("draft-simple") {
            return Err(InferenceError::Config(
                "speculative.type = \"draft-simple\" needs `draft = \"/path/draft.gguf\"`"
                    .to_string(),
            ));
        }
        push("--spec-type", kind.clone());
        if let Some(draft) = sp.draft.as_deref() {
            push("-md", draft.to_string());
            push("-td", sp.threads.unwrap_or(threads).max(1).to_string());
            match place.draft_device.as_deref() {
                Some(dev) => {
                    push("-devd", dev.to_string());
                    push("-ngld", "all".to_string());
                }
                None => push("-ngld", "0".to_string()),
            }
        }
        let (max_flag, min_flag) = if uses_draft {
            ("--spec-draft-n-max", "--spec-draft-n-min")
        } else {
            ("--spec-ngram-mod-n-max", "--spec-ngram-mod-n-min")
        };
        let tunable = uses_draft || kind.split(',').any(|k| k.trim() == "ngram-mod");
        if tunable {
            if let Some(max) = sp.max {
                push(max_flag, max.to_string());
            }
            if let Some(min) = sp.min {
                push(min_flag, min.to_string());
            }
        }
        if uses_draft && let Some(p) = sp.p_min {
            push("--spec-draft-p-min", format!("{p}"));
        }
    }
    a.extend(cfg.extra_args.iter().cloned());

    if by_taskset {
        let mut args = vec!["-c".to_string(), format_cpu_list(&pin), cfg.bin.clone()];
        args.extend(a);
        return Ok(("taskset".to_string(), args));
    }

    Ok((cfg.bin.clone(), a))
}

/// Format `(program, args)` into a copy-pasteable shell string.
#[must_use]
pub fn format_launch_command(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(shell_quote(program));
    for a in args {
        parts.push(shell_quote(a));
    }
    parts.join(" ")
}

fn shell_quote(s: &str) -> String {
    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | ',' | '='))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}

#[cfg(test)]
mod tests {
    use super::super::ownership::tests::install_script;
    use super::*;
    use wisp_config::SpeculativeConfig;
    use wisp_proto::ModelClass;

    fn base_cfg() -> LlamaServerConfig {
        let mut cfg = LlamaServerConfig::primary_default();
        cfg.model = Some("/m/3b.gguf".to_string());
        cfg.host = "/run/wisp-small.sock".to_string();
        cfg.cache_reuse = 256;
        cfg
    }

    #[tokio::test]
    async fn a_server_that_exits_early_says_why() -> Result<(), Box<dyn std::error::Error>> {
        let mut backend = BackendConfig::primary_default();
        // Names its log, which no other test may write to.
        backend.model = Some("wisp-test-exits-early".to_string());
        backend.exec.cmd = Some("sh".to_string());
        backend.exec.args = vec![
            "-c".to_string(),
            "echo 'error loading model: bad magic' >&2; exit 3".to_string(),
        ];
        backend.url = Some("http://127.0.0.1:1".to_string());
        let err = match start_managed_server(&WispConfig::baseline(), &backend, None).await {
            Ok(_) => return Err("it cannot start".into()),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("bad magic"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn a_dead_socket_is_removed_but_other_files_are_not()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let sock = dir.path().join("wisp-x.sock");
        // Bind then drop the listener: the socket file stays, nothing answers.
        drop(std::os::unix::net::UnixListener::bind(&sock)?);
        let mut backend = BackendConfig::primary_default();
        backend.llama.host = sock.display().to_string();
        // Programs that other tests start hold a copy of the listener for a moment.
        for _ in 0..100 {
            remove_dead_socket(&backend).await;
            if !sock.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!sock.exists(), "stale socket removed");

        let plain = dir.path().join("not-a-socket");
        std::fs::write(&plain, "keep me")?;
        backend.llama.host = plain.display().to_string();
        remove_dead_socket(&backend).await;
        assert!(plain.exists(), "regular files are never removed");

        // Listening but not answering, as while a model loads.
        let busy = dir.path().join("busy.sock");
        let _listener = std::os::unix::net::UnixListener::bind(&busy)?;
        backend.llama.host = busy.display().to_string();
        remove_dead_socket(&backend).await;
        assert!(busy.exists(), "the socket of a live server stays");
        Ok(())
    }

    #[test]
    fn big_models_get_more_time_to_load() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let gguf = dir.path().join("big.gguf");
        // Sparse: 20 GiB on paper, nothing on disk.
        std::fs::File::create(&gguf)?.set_len(20 * 1024 * 1024 * 1024)?;
        let mut backend = BackendConfig::primary_default();
        backend.llama.model = Some(gguf.display().to_string());
        assert_eq!(
            ready_timeout(&backend, false),
            Duration::from_secs(15 + 6 * 20)
        );
        assert_eq!(
            ready_timeout(&backend, true),
            Duration::from_secs(15 + 6 * 20 + 120)
        );

        // A small model keeps the configured timeout; an unreadable path falls back to it.
        backend.llama.model = Some("/nonexistent/x.gguf".to_string());
        assert_eq!(
            ready_timeout(&backend, false),
            Duration::from_secs(backend.exec.ready_timeout_secs.max(15))
        );

        // The estimate has a limit, the user's own number has none.
        std::fs::File::create(&gguf)?.set_len(200 * 1024 * 1024 * 1024)?;
        backend.llama.model = Some(gguf.display().to_string());
        assert_eq!(ready_timeout(&backend, true), Duration::from_secs(300));
        for secs in [900, u64::MAX] {
            backend.exec.ready_timeout_secs = secs;
            assert_eq!(ready_timeout(&backend, true), Duration::from_secs(secs));
        }
        Ok(())
    }

    // 155H-like: P-core primaries 0,2,4,6 + 8..15 (one id per core), E-cores 16..23.
    fn hybrid_placement() -> ServerPlacement {
        let cpus = vec![0, 2, 4, 6];
        let mut batch = cpus.clone();
        batch.extend(16..24);
        ServerPlacement {
            cpus,
            batch_cpus: batch,
            threads: 4,
            threads_batch: Some(12),
            ctx: 8192,
            gpu: None,
            hide_gpus: false,
            draft_device: None,
        }
    }

    fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    }

    #[test]
    fn defaults_pass_tuned_flags_and_overrides_drop_them() -> Result<(), InferenceError> {
        let mut cfg = LlamaServerConfig::primary_default();
        cfg.model = Some("/m/3b.gguf".to_string());
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert_eq!(flag(&args, "-fa"), Some("on"));
        assert_eq!(flag(&args, "-ctk"), Some("q8_0"));
        assert_eq!(flag(&args, "-ctv"), Some("q8_0"));
        assert_eq!(flag(&args, "-b"), Some("512"));
        assert_eq!(flag(&args, "-ub"), Some("256"));
        assert_eq!(flag(&args, "--cache-reuse"), Some("256"));

        cfg.flash_attn = false;
        cfg.cache_reuse = 0;
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert!(flag(&args, "-fa").is_none());
        assert!(flag(&args, "--cache-reuse").is_none());
        Ok(())
    }

    #[test]
    fn cpu_masks_are_hex_bitsets() {
        assert_eq!(cpu_mask_hex(&[0, 2, 4, 6]), "0x55");
        assert_eq!(cpu_mask_hex(&[16, 17]), "0x30000");
        assert_eq!(cpu_mask_hex(&[]), "0x0");
    }

    #[test]
    fn hybrid_placement_splits_decode_and_prefill_cores() -> Result<(), InferenceError> {
        let (prog, args) = build_llama_server_argv(&base_cfg(), &hybrid_placement())?;
        if can_pin(&[0]) {
            assert_eq!(prog, "taskset");
            assert_eq!(
                args.get(1).map(String::as_str),
                Some("0,2,4,6,16,17,18,19,20,21,22,23")
            );
        }
        assert_eq!(flag(&args, "-t"), Some("4"));
        assert_eq!(flag(&args, "-tb"), Some("12"));
        assert_eq!(flag(&args, "-C"), Some("0x55"));
        assert_eq!(flag(&args, "-Cb"), Some("0xff0055"));
        assert_eq!(flag(&args, "--cache-reuse"), Some("256"));
        assert!(flag(&args, "--spec-type").is_none());

        let same = ServerPlacement {
            batch_cpus: vec![0, 2, 4, 6],
            threads_batch: None,
            ..hybrid_placement()
        };
        let (_, args) = build_llama_server_argv(&base_cfg(), &same)?;
        assert!(flag(&args, "-tb").is_none());
        assert!(flag(&args, "-C").is_none());
        Ok(())
    }

    #[test]
    fn the_context_is_the_largest_that_fits() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("m.gguf");
        // 4000 MiB of weights; 128 MiB for 1024 tokens of context, so 4096 MiB for 32768.
        let shape = |trained: u32| {
            [
                ("block_count", 32),
                ("embedding_length", 4096),
                ("attention.head_count", 32),
                ("attention.head_count_kv", 8),
                ("context_length", trained),
            ]
        };
        let host = |free: u64| HostCapabilities {
            total_ram_mib: 64_000,
            available_ram_mib: free,
            physical_cores: 8,
            ..probe_host_for_config(&WispConfig::default())
        };
        let config = |min: Option<u32>, max: Option<u32>| {
            let mode = wisp_config::ModeSpec {
                keep_free_ram_mib: Some(1000),
                max_ram_pct: Some(95),
                min_ctx: min,
                max_ctx: max,
                ..Default::default()
            };
            let mut cfg = WispConfig {
                mode: Some("t".to_string()),
                ..WispConfig::default()
            };
            cfg.modes.insert("t".to_string(), mode);
            cfg
        };
        let gpu = |free: u32| format!("  CUDA0: Card (24000 MiB, {free} MiB free)");
        let shared = "ggml_vulkan: 0 = iGPU | uma: 1 | int dot: 1 |\n  Vulkan0: iGPU (60000 MiB, 60000 MiB free)";
        let long = 262_144;
        for (list, free, trained, limits, ctx) in [
            // The CPU: 32768 needs 8256 MiB, 16384 needs 6192.
            (String::new(), 60_000, long, (None, None), 32_768),
            (String::new(), 8000, long, (None, None), 16_384),
            (String::new(), 2000, long, (None, None), 4096),
            (shared.to_string(), 8000, long, (None, None), 16_384),
            // Whole on the GPU goes before a larger one with a part on the CPU.
            (gpu(24_000), 2000, long, (None, None), 32_768),
            (gpu(7000), 60_000, long, (None, None), 12_288),
            // Less than 8192 there is not worth it.
            (gpu(5600), 60_000, long, (None, None), 32_768),
            // Limits of the model and of the user.
            (String::new(), 60_000, 10_000, (None, None), 10_000),
            (String::new(), 60_000, long, (None, Some(131_072)), 131_072),
            (gpu(24_000), 60_000, long, (None, Some(6000)), 6000),
            (String::new(), 2000, long, (Some(12_288), None), 12_288),
        ] {
            super::super::gguf::tests::write_model(&path, &shape(trained), 4000 * 1024 * 1024)?;
            let cfg = LlamaServerConfig {
                model: Some(path.display().to_string()),
                speculative: None,
                cache_type_k: None,
                cache_type_v: None,
                ..base_cfg()
            };
            let model = gguf_model_profile(&cfg).ok_or("no profile")?;
            assert_eq!(model.max_ctx_trained, Some(trained));
            assert_eq!(model.ctx_mib_per_1k, Some(128.0));
            let devices = super::super::devices::parse_list_devices(&list);
            let picked = fitting_context(
                &config(limits.0, limits.1),
                &host(free),
                model.max_ctx_trained,
                &devices,
                &|ctx| LlamaServerConfig {
                    ctx_size: Some(ctx),
                    ..cfg.clone()
                },
                &|c| plan_devices(c, &devices, true, &[]),
            )?;
            assert_eq!(picked, ctx, "{list:?}, {free} free, {limits:?}");
        }
        Ok(())
    }

    #[test]
    fn a_remote_main_does_not_size_a_local_model() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let gguf = dir.path().join("3b.gguf");
        // No header to read the cost of the context from.
        std::fs::write(&gguf, "GGUF")?;
        let mut cfg = base_cfg();
        cfg.model = Some(gguf.display().to_string());
        let mut config = WispConfig::baseline();
        config.models.num_ctx = None;
        let mode = wisp_config::ModeSpec {
            max_ctx: Some(6000),
            ..Default::default()
        };
        config.mode = Some("t".to_string());
        config.modes.insert("t".to_string(), mode);
        let local_main = cpu_placement(&config, &cfg).ctx;
        config.backend.kind = BackendKind::LlamaCpp;
        config.backend.url = Some("http://192.0.2.1:8080".to_string());
        assert!(config.backend.is_remote());
        assert_eq!(cpu_placement(&config, &cfg).ctx, local_main);
        // The limits of this machine do not hold for a server elsewhere.
        assert!(local_main <= 6000, "{local_main}");
        Ok(())
    }

    #[test]
    fn launch_profile_classes_the_gguf_it_loads() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let gguf = dir.path().join("Qwen3.5-35B-A3B-Q4_K_M.gguf");
        // Sparse: 20 GiB on paper, nothing on disk.
        std::fs::File::create(&gguf)?.set_len(20 * 1024 * 1024 * 1024)?;
        let mut cfg = BackendConfig::primary_default().llama;
        cfg.model = Some(gguf.display().to_string());
        let m = gguf_model_profile(&cfg).ok_or("no profile")?;
        assert_eq!(m.name, "qwen3.5-35b-a3b-q4_k_m");
        assert_eq!(m.class, ModelClass::Large);
        assert_eq!(m.size_mib, 20 * 1024);

        cfg.model = Some(dir.path().join("missing.gguf").display().to_string());
        assert!(gguf_model_profile(&cfg).is_none());
        Ok(())
    }

    #[tokio::test]
    async fn early_exit_error_carries_the_server_log() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let mut backend = BackendConfig::primary_default();
        backend.llama.host = dir.path().join("llama.sock").display().to_string();
        let log = dir.path().join("logs").join("fake.log");
        let spec = LlamaLaunchSpec {
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                "echo 'warning: failed to mlock 21 GiB' >&2; exit 3".to_string(),
            ],
            endpoint: backend.effective_url(),
            plan: DevicePlan::default(),
            ctx: None,
            ram_warning: None,
            log_path: Some(log.clone()),
        };
        let err = match spawn_until_healthy(&backend, &spec).await {
            Ok(_) => return Err("fake server came up".into()),
            Err(e) => e.error.to_string(),
        };
        assert!(err.contains("exited early"), "{err}");
        assert!(err.contains("failed to mlock 21 GiB"), "{err}");
        assert!(err.contains(&log.display().to_string()), "{err}");
        Ok(())
    }

    #[test]
    fn mlock_warning_only_when_the_limit_is_below_the_gguf()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let gguf = dir.path().join("m.gguf");
        std::fs::File::create(&gguf)?.set_len(64 * 1024 * 1024)?;
        let mut backend = BackendConfig::primary_default();
        backend.llama.model = Some(gguf.display().to_string());
        backend.llama.load_mode = Some("mlock".to_string());

        let msg = mlock_limit_warning(&backend, Some(8 * 1024 * 1024)).ok_or("no warning")?;
        assert!(msg.contains("RLIMIT_MEMLOCK is 8 MiB"), "{msg}");
        // Unlimited, large enough, or no mlock requested: nothing to say.
        assert!(mlock_limit_warning(&backend, None).is_none());
        assert!(mlock_limit_warning(&backend, Some(1 << 30)).is_none());
        backend.llama.load_mode = None;
        assert!(mlock_limit_warning(&backend, Some(8 * 1024 * 1024)).is_none());
        Ok(())
    }

    #[test]
    fn log_tail_keeps_the_last_lines() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("s.log");
        let text: String = (1..=50).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&path, text)?;
        let tail = log_tail(&path).ok_or("no tail")?;
        assert!(tail.starts_with("line 31"), "{tail}");
        assert!(tail.ends_with("line 50"), "{tail}");
        assert!(log_tail(&dir.path().join("missing.log")).is_none());
        Ok(())
    }

    #[test]
    fn threads_batch_is_capped_at_pinned_prefill_cpus() -> Result<(), InferenceError> {
        // 6C/12T laptop: main pinned to 0-4, user asked for `threads_batch = 8`.
        let pinned = ServerPlacement {
            cpus: vec![0, 1, 2, 3, 4],
            batch_cpus: vec![0, 1, 2, 3, 4],
            threads: 4,
            threads_batch: Some(8),
            ..hybrid_placement()
        };
        let (_, args) = build_llama_server_argv(&base_cfg(), &pinned)?;
        assert_eq!(flag(&args, "-tb"), Some("5"));

        // Capped down to `-t`: no separate `-tb` at all.
        let same = ServerPlacement {
            threads: 5,
            ..pinned.clone()
        };
        let (_, args) = build_llama_server_argv(&base_cfg(), &same)?;
        assert!(flag(&args, "-tb").is_none());

        // Unpinned (no CPU list): the request goes through as given.
        let unpinned = ServerPlacement {
            cpus: Vec::new(),
            batch_cpus: Vec::new(),
            ..pinned
        };
        let (_, args) = build_llama_server_argv(&base_cfg(), &unpinned)?;
        assert_eq!(flag(&args, "-tb"), Some("8"));
        Ok(())
    }

    #[test]
    fn threads_are_capped_at_pinned_cpus() -> Result<(), InferenceError> {
        for (cpus, threads, expected) in
            [(vec![0, 2], 8, "2"), (vec![0, 2], 1, "1"), (vec![], 8, "8")]
        {
            let place = ServerPlacement {
                batch_cpus: cpus.clone(),
                cpus,
                threads,
                threads_batch: None,
                ..hybrid_placement()
            };
            let (_, args) = build_llama_server_argv(&base_cfg(), &place)?;
            assert_eq!(flag(&args, "-t"), Some(expected));
        }
        Ok(())
    }

    #[test]
    fn speculative_flags_follow_type() -> Result<(), InferenceError> {
        let mut cfg = base_cfg();
        cfg.load_mode = Some("mlock".to_string());
        cfg.poll = Some(0);
        cfg.speculative = Some(SpeculativeConfig {
            kind: Some("ngram-mod".to_string()),
            max: Some(32),
            ..Default::default()
        });
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert_eq!(flag(&args, "--spec-type"), Some("ngram-mod"));
        assert_eq!(flag(&args, "--spec-ngram-mod-n-max"), Some("32"));
        assert!(flag(&args, "-md").is_none());
        assert_eq!(flag(&args, "-lm"), Some("mlock"));
        assert_eq!(flag(&args, "--poll"), Some("0"));

        cfg.speculative = Some(SpeculativeConfig {
            draft: Some("/m/0.5b.gguf".to_string()),
            max: Some(8),
            min: Some(1),
            p_min: Some(0.6),
            ..Default::default()
        });
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert_eq!(flag(&args, "--spec-type"), Some("draft-simple"));
        assert_eq!(flag(&args, "-md"), Some("/m/0.5b.gguf"));
        assert_eq!(flag(&args, "-td"), Some("4"));
        assert_eq!(flag(&args, "--spec-draft-n-max"), Some("8"));
        assert_eq!(flag(&args, "--spec-draft-n-min"), Some("1"));
        assert_eq!(flag(&args, "--spec-draft-p-min"), Some("0.6"));

        cfg.speculative = Some(SpeculativeConfig {
            kind: Some("ngram-magic".to_string()),
            ..Default::default()
        });
        assert!(build_llama_server_argv(&cfg, &hybrid_placement()).is_err());
        cfg.speculative = Some(SpeculativeConfig {
            kind: Some("draft-simple".to_string()),
            ..Default::default()
        });
        assert!(build_llama_server_argv(&cfg, &hybrid_placement()).is_err());
        Ok(())
    }

    #[test]
    fn model_and_draft_are_offloaded_separately() -> Result<(), InferenceError> {
        // No draft: main is pinned to the CPU, nothing about a draft device.
        let (_, args) = build_llama_server_argv(&base_cfg(), &hybrid_placement())?;
        assert_eq!(flag(&args, "-ngl"), Some("0"));
        assert!(flag(&args, "-ngld").is_none());
        assert!(flag(&args, "-devd").is_none());

        let mut cfg = base_cfg();
        cfg.speculative = Some(SpeculativeConfig {
            draft: Some("/m/0.5b.gguf".to_string()),
            ..Default::default()
        });
        // Draft on the CPU (no device chosen).
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert_eq!(flag(&args, "-ngl"), Some("0"));
        assert_eq!(flag(&args, "-ngld"), Some("0"));
        assert!(flag(&args, "-devd").is_none());

        // The model on a GPU: layers that fit on whatever llama-server picks, or as configured.
        let mut place = hybrid_placement();
        place.gpu = Some(GpuOffload {
            devices: vec!["CUDA0".to_string(), "CUDA1".to_string()],
            layers: None,
            whole: false,
        });
        let (_, args) = build_llama_server_argv(&base_cfg(), &place)?;
        assert_eq!(flag(&args, "-ngl"), Some("auto"));
        assert_eq!(flag(&args, "-dev"), Some("CUDA0,CUDA1"));
        place.gpu = Some(GpuOffload {
            devices: vec!["CUDA0".to_string()],
            layers: Some(12),
            whole: false,
        });
        let (_, args) = build_llama_server_argv(&base_cfg(), &place)?;
        assert_eq!(flag(&args, "-ngl"), Some("12"));
        assert_eq!(flag(&args, "-dev"), Some("CUDA0"));

        // A build that lists GPUs must be told to leave them alone.
        let hidden = ServerPlacement {
            hide_gpus: true,
            ..hybrid_placement()
        };
        let (_, args) = build_llama_server_argv(&base_cfg(), &hidden)?;
        assert_eq!(flag(&args, "-dev"), Some("none"));

        // Draft on a detected device.
        let on_gpu = ServerPlacement {
            draft_device: Some("Vulkan0".to_string()),
            ..hybrid_placement()
        };
        let (_, args) = build_llama_server_argv(&cfg, &on_gpu)?;
        assert_eq!(flag(&args, "-ngl"), Some("0"));
        assert_eq!(flag(&args, "-devd"), Some("Vulkan0"));
        assert_eq!(flag(&args, "-ngld"), Some("all"));
        Ok(())
    }

    /// A stand-in `llama-server` that lists a GPU but cannot start with one.
    #[tokio::test]
    async fn a_failed_gpu_start_falls_back_to_the_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let (bin, tried) = (dir.path().join("llama-server"), dir.path().join("tried"));
        install_script(
            &bin,
            &format!(
                "#!/bin/sh\ncase \"$*\" in *--list-devices*) echo '  CUDA0: Big GPU (9000 MiB, 8000 MiB free)'; exit ;; esac\n\
                 echo \"$*\" >> {}\necho 'out of memory' >&2\nexit 1\n",
                tried.display()
            ),
        )?;
        let mut backend = BackendConfig::primary_default();
        backend.kind = BackendKind::LlamaCpp;
        backend.llama = base_cfg();
        let model = dir.path().join("3b.gguf");
        std::fs::write(&model, "GGUF")?;
        backend.llama.model = Some(model.display().to_string());
        backend.llama.host = dir.path().join("s.sock").display().to_string();
        backend.llama.bin = bin.display().to_string();
        let started = start_managed_server(&WispConfig::baseline(), &backend, None).await;
        assert!(started.is_err());
        let tried = std::fs::read_to_string(tried)?;
        let ngl: Vec<&str> = tried
            .lines()
            .filter_map(|l| l.split(" -ngl ").nth(1)?.split(' ').next())
            .collect();
        assert_eq!(ngl, ["auto", "0"]);
        Ok(())
    }

    #[test]
    fn launch_spec_keeps_the_draft_on_cpu_when_its_device_is_cpu() -> Result<(), InferenceError> {
        let mut backend = BackendConfig::primary_default();
        backend.kind = BackendKind::LlamaCpp;
        backend.llama = base_cfg();
        // A binary that does not exist lists no GPU.
        backend.llama.bin = "/nonexistent/llama-server".to_string();
        backend.llama.speculative = Some(SpeculativeConfig {
            draft: Some("/m/0.5b.gguf".to_string()),
            device: Some("cpu".to_string()),
            ..Default::default()
        });
        let spec = launch_spec_for(&WispConfig::default(), &backend)?;
        assert!(spec.plan.draft_device.is_none());
        assert_eq!(flag(&spec.args, "-ngld"), Some("0"));

        // Auto with a binary that lists nothing: CPU as well. An explicit device it does not
        // list is a config error.
        if let Some(sp) = backend.llama.speculative.as_mut() {
            sp.device = None;
        }
        assert!(
            launch_spec_for(&WispConfig::default(), &backend)?
                .plan
                .draft_device
                .is_none()
        );
        if let Some(sp) = backend.llama.speculative.as_mut() {
            sp.device = Some("Vulkan0".to_string());
        }
        assert!(launch_spec_for(&WispConfig::default(), &backend).is_err());
        Ok(())
    }

    /// Answers one health check per start of the fake server below, which leaves a file when it
    /// has written its log.
    async fn answer_when_ready(listener: tokio::net::TcpListener, ready: PathBuf) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        while let Ok((mut conn, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            // A client that goes away is simply not answered.
            let _ = conn.read(&mut buf).await;
            // Nothing before: the address must look free.
            if std::fs::remove_file(&ready).is_err() {
                continue;
            }
            let reply = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            let _ = conn.write_all(reply.as_bytes()).await;
        }
    }

    /// Start a model on a stand-in `llama-server` that lists `gpus` and runs `body` (shell; its
    /// arguments are in `$*`). Returns the arguments of every start, where it ended up and notices.
    async fn start_fake(
        name: &str,
        gpus: &str,
        body: &str,
        edit: impl FnOnce(&mut BackendConfig),
    ) -> Result<(Vec<String>, RunsOn, Vec<String>), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let at = |f: &str| dir.path().join(f);
        install_script(
            &at("llama-server"),
            &format!(
                "#!/bin/sh\ncase \"$*\" in *--list-devices*) echo '{gpus}'; exit ;; esac\n\
                 echo \"$*\" >> {tried}\n{body}\ntouch {ready}\nexec sleep 30\n",
                tried = at("tried").display(),
                ready = at("ready").display(),
            ),
        )?;
        std::fs::write(at(name), "GGUF")?;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let mut backend = BackendConfig::primary_default();
        backend.kind = BackendKind::LlamaCpp;
        backend.url = None;
        backend.llama = base_cfg();
        backend.llama.model = Some(at(name).display().to_string());
        backend.llama.host = "127.0.0.1".to_string();
        backend.llama.port = listener.local_addr()?.port();
        backend.llama.bin = at("llama-server").display().to_string();
        edit(&mut backend);
        let answers = tokio::spawn(answer_when_ready(listener, at("ready")));
        let started = start_managed_server(&WispConfig::baseline(), &backend, None).await;
        answers.abort();
        let server = started?;
        let on = runs_on(&backend.effective_url()).ok_or("not registered")?;
        server.stop().await;
        assert_eq!(runs_on(&backend.effective_url()), None);
        // Other tests may add theirs at the same time.
        let stem = name.trim_end_matches(".gguf");
        let mut notices = super::super::running::take_start_notices();
        notices.retain(|n| n.starts_with(stem));
        let tried = std::fs::read_to_string(at("tried"))?;
        Ok((tried.lines().map(str::to_string).collect(), on, notices))
    }

    const TWO_GPUS: &str =
        "  CUDA0: Big (9000 MiB, 8000 MiB free)\n  CUDA1: Small (9000 MiB, 7000 MiB free)";

    #[tokio::test]
    async fn a_model_that_does_not_fit_moves_on() -> Result<(), Box<dyn std::error::Error>> {
        let body = "case \"$*\" in *CUDA0*) echo 'offloaded 20/25 layers to GPU' ;; \
                    *) echo 'offloaded 25/25 layers to GPU' ;; esac";
        let (tried, on, _) = start_fake("moves-on.gguf", TWO_GPUS, body, |_| {}).await?;
        assert_eq!(tried.len(), 2, "{tried:?}");
        assert!(tried[1].contains("-dev CUDA1"), "{tried:?}");
        assert_eq!(
            (on.hardware.cpu, on.text.as_str()),
            (false, "Small (CUDA1)")
        );

        // Named in Lua: it stays there, with the cores for the rest, and the user is told.
        let (tried, on, notices) = start_fake("stays.gguf", TWO_GPUS, body, |b| {
            b.llama.device = Some("CUDA0".to_string());
        })
        .await?;
        assert!(tried.iter().all(|t| t.contains("-dev CUDA0")), "{tried:?}");
        assert!(on.hardware.cpu && on.text.contains("20 of 25"), "{on:?}");
        assert!(
            notices.iter().any(|n| n.contains("20 of 25")),
            "{notices:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn failed_gpu_starts_end_on_the_cpu_and_are_recorded()
    -> Result<(), Box<dyn std::error::Error>> {
        let body = "case \"$*\" in *'-dev none'*) ;; *) echo 'out of memory' >&2; exit 1 ;; esac";
        let (tried, on, notices) = start_fake("no-room.gguf", TWO_GPUS, body, |_| {}).await?;
        assert_eq!(tried.len(), 2, "{tried:?}");
        assert_eq!((on.hardware.cpu, on.hardware.devices.len()), (true, 0));
        assert!(
            notices.iter().any(|n| n.contains("out of memory")),
            "{notices:?}"
        );

        // A draft that cannot start on its GPU is left out; the model stays where it is.
        let body = "case \"$*\" in *-devd*) exit 1 ;; esac";
        let (tried, on, notices) = start_fake("drafted.gguf", TWO_GPUS, body, |b| {
            b.llama.device = Some("cpu".to_string());
            b.llama.speculative = Some(SpeculativeConfig {
                draft: b.llama.model.clone(),
                device: Some("CUDA1".to_string()),
                ..Default::default()
            });
        })
        .await?;
        assert!(!tried[1].contains("-md"), "{tried:?}");
        assert_eq!(on.text, "CPU");
        assert!(notices.iter().any(|n| n.contains("draft")), "{notices:?}");
        Ok(())
    }

    #[tokio::test]
    async fn a_load_that_hangs_is_tried_without_mapping() -> Result<(), Box<dyn std::error::Error>>
    {
        let hang =
            "echo 'load_tensors: CUDA0 model buffer size = 9 MiB'; printf ...; exec sleep 30";
        let body = format!("case \"$*\" in *'-lm none'*) ;; *) {hang} ;; esac");
        let (tried, on, notices) = start_fake("hangs.gguf", TWO_GPUS, &body, |_| {}).await?;
        assert_eq!(tried.len(), 2, "{tried:?}");
        assert!(tried[1].contains("-dev CUDA0"), "{tried:?}");
        assert!(!on.hardware.cpu, "{on:?}");
        assert!(
            notices.iter().any(|n| n.contains("load_mode")),
            "{notices:?}"
        );

        // A build without `-lm`.
        let body = format!(
            "case \"$*\" in *'-lm none'*) echo 'error: invalid argument: -lm' >&2; exit 1 ;; \
             *--no-mmap*) ;; *) {hang} ;; esac"
        );
        let (tried, on, _) = start_fake("hangs-old.gguf", TWO_GPUS, &body, |_| {}).await?;
        assert_eq!(tried.len(), 3, "{tried:?}");
        assert!(!on.hardware.cpu, "{on:?}");

        // It hangs either way: the CPU, with the default there.
        let body = format!("case \"$*\" in *'-dev none'*) ;; *) {hang} ;; esac");
        let (tried, on, notices) = start_fake("hangs-both.gguf", TWO_GPUS, &body, |_| {}).await?;
        assert_eq!(tried.len(), 3, "{tried:?}");
        assert!(on.hardware.cpu && !tried[2].contains("-lm"), "{tried:?}");
        assert!(
            notices.iter().any(|n| n.contains("using the CPU")),
            "{notices:?}"
        );

        // The user's own choice stays.
        let (tried, _, _) = start_fake("hangs-set.gguf", TWO_GPUS, &body, |b| {
            b.llama.load_mode = Some("mmap".to_string());
        })
        .await?;
        assert_eq!(tried.len(), 2, "{tried:?}");

        // Silence after the weights are loaded is no hang.
        let body = "echo 'load_tensors: done'; echo 'warming up the model'; sleep 3";
        let (tried, on, _) = start_fake("shaders.gguf", TWO_GPUS, body, |_| {}).await?;
        assert_eq!(tried.len(), 1, "{tried:?}");
        assert!(!on.hardware.cpu);
        Ok(())
    }

    #[tokio::test]
    async fn builds_without_gpus_or_auto_layers_still_start()
    -> Result<(), Box<dyn std::error::Error>> {
        let (tried, on, _) = start_fake("cpu-build.gguf", "", "", |_| {}).await?;
        assert!(!tried[0].contains("-dev"), "{tried:?}");
        assert!(on.hardware.cpu);

        let body = "case \"$*\" in *'-ngl auto'*) \
                    echo 'error while handling argument \"-ngl\": stoi' >&2; exit 1 ;; esac";
        let (tried, on, notices) = start_fake("old-build.gguf", TWO_GPUS, body, |_| {}).await?;
        assert!(tried[1].contains("-ngl 999"), "{tried:?}");
        assert!(!on.hardware.cpu && notices.is_empty(), "{on:?} {notices:?}");

        // Even older: `-fa` takes no value.
        let body = "case \"$*\" in \
                    *'-ngl auto'*) echo 'error while handling argument \"-ngl\": stoi' >&2; exit 1 ;; \
                    *'-fa on'*) echo 'error: invalid argument: on' >&2; exit 1 ;; esac";
        let (tried, on, notices) = start_fake("older-build.gguf", TWO_GPUS, body, |_| {}).await?;
        assert_eq!(tried.len(), 3, "{tried:?}");
        assert!(tried[2].contains(" -fa"), "{tried:?}");
        assert!(!on.hardware.cpu && notices.is_empty(), "{on:?} {notices:?}");
        Ok(())
    }

    #[test]
    fn a_model_on_a_gpu_leaves_the_compute_cores_alone() {
        let config = WispConfig::baseline();
        let host = probe_host_for_config(&config);
        let whole = DevicePlan {
            gpu: Some(GpuOffload {
                devices: vec!["CUDA0".to_string()],
                layers: None,
                whole: true,
            }),
            draft_device: None,
        };
        let place = resolve_placement(&config, &base_cfg(), &whole, true);
        assert_eq!((place.threads, place.threads_batch), (1, None));
        assert!(!place.cpus.is_empty());
        let mut host = host;
        host.efficiency_cpu_ids = vec![8, 9];
        host.compute_cpu_ids = vec![0, 2];
        assert_eq!(driver_cpus(&host), [8, 9]);
        // Uniform cores: the hardware threads next to the compute ones, or the OS core.
        host.efficiency_cpu_ids.clear();
        host.harness_cpu_ids = vec![1, 3];
        host.os_cpu_ids = Vec::new();
        assert_eq!(driver_cpus(&host), [1, 3]);
        // One core has to do everything.
        host.compute_cpu_ids = vec![0];
        host.harness_cpu_ids = vec![0];
        assert_eq!(driver_cpus(&host), [0]);

        // Chosen threads stay, and a draft model on the CPU needs its cores.
        let mut cfg = base_cfg();
        cfg.threads = Some(3);
        assert_eq!(resolve_placement(&config, &cfg, &whole, true).threads, 3);
    }

    #[tokio::test]
    async fn bad_model_files_are_named_without_a_start() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let mut backend = BackendConfig::primary_default();
        backend.kind = BackendKind::LlamaCpp;
        backend.llama = base_cfg();
        // Would fail differently if it were reached.
        backend.llama.bin = "/nonexistent/llama-server".to_string();
        std::fs::write(dir.path().join("html.gguf"), "<html>")?;
        std::fs::write(dir.path().join("big-00001-of-00002.gguf"), "GGUF")?;
        for (file, why) in [
            ("none.gguf", "none.gguf: No such file"),
            ("html.gguf", "not a GGUF file"),
            (
                "big-00001-of-00002.gguf",
                "big-00002-of-00002.gguf: No such file",
            ),
        ] {
            backend.llama.model = Some(dir.path().join(file).display().to_string());
            let err = start_managed_server(&WispConfig::baseline(), &backend, None).await;
            let err = err.err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains(why), "{err}");
        }
        Ok(())
    }

    #[test]
    fn a_failed_start_shows_the_errors_not_the_whole_log() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("s.log");
        std::fs::write(
            &path,
            "0.00.1 I srv start\n0.00.2 E load: bad tensor\n0.00.3 I srv bye\n",
        )?;
        assert_eq!(
            log_errors(&path).as_deref(),
            Some("0.00.2 E load: bad tensor")
        );
        std::fs::write(&path, "plain text\n")?;
        assert_eq!(log_errors(&path), None);
        let spec = LlamaLaunchSpec {
            program: "taskset".to_string(),
            args: ["-c", "0", "llama-server", "-m"].map(String::from).to_vec(),
            endpoint: String::new(),
            plan: DevicePlan::default(),
            ctx: None,
            ram_warning: None,
            log_path: None,
        };
        assert_eq!(shown_program(&spec), "llama-server");
        Ok(())
    }

    #[test]
    fn too_little_ram_is_said_with_numbers() {
        assert_eq!(ram_warning("m", 4000, 8000, 2000), None);
        assert_eq!(ram_warning("m", 0, 1000, 2000), None);
        let text = ram_warning("m", 7168, 8192, 2048).unwrap_or_default();
        assert!(
            text.starts_with("m needs about 7.0 GiB of RAM; 8.0 GiB is free"),
            "{text}"
        );
    }
}
