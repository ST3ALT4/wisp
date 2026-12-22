//! Hardware-pinned `llama-server` and custom `backend.exec` command builders shared by `wispd` and `wisp server`.

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::process::Child;
use wisp_proto::{BackendKind, ModelClass, ModelProfile};

use super::devices::{draft_device_for, needs_device_probe, probe_devices};
use crate::local_http::LocalHttpClient;
use crate::{InferenceError, estimate_params_billions};
use wisp_config::paths::model_stem;
use wisp_config::{BackendConfig, LlamaServerConfig, WispConfig, format_cpu_list, server_log_path};
use wisp_sysprobe::{compute_adaptive_profile, probe_host_for_config, probe_memlock_soft_bytes};

/// Resolved launch specification (`program`, `args`, `endpoint`) for a managed backend process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaLaunchSpec {
    /// Executable program name or path (e.g., `"taskset"`, `"llama-server"`, `"vllm"`).
    pub program: String,
    /// Arguments passed to `program`.
    pub args: Vec<String>,
    /// Target HTTP, HTTPS, or Unix domain socket endpoint URL.
    pub endpoint: String,
    /// Device the speculative draft model is offloaded to (`None` = CPU or no draft).
    pub draft_device: Option<String>,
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
    server_log_path(&name)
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
    match log_tail(path) {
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
    let backend_cfg = match target {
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
    };
    launch_spec_for(config, backend_cfg)
}

/// Launch spec for one model endpoint (`exec.cmd`, or a pinned `llama-server` for `file = ...`).
/// A draft model goes to a detected GPU it fits on (see [`draft_device_for`]); this may run
/// `llama-server --list-devices` once per binary.
pub fn launch_spec_for(
    config: &WispConfig,
    backend_cfg: &BackendConfig,
) -> Result<LlamaLaunchSpec, InferenceError> {
    launch_spec_with(config, backend_cfg, DraftOn::Detected)
}

/// Where [`launch_spec_with`] puts a speculative draft model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DraftOn {
    /// A detected GPU when `speculative.gpu` allows it and the draft fits, else the CPU.
    Detected,
    /// The CPU (fallback after a GPU draft failed to start).
    Cpu,
}

fn launch_spec_with(
    config: &WispConfig,
    backend_cfg: &BackendConfig,
    draft_on: DraftOn,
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
            draft_device: None,
            log_path: Some(server_log_path_for(backend_cfg)),
        });
    }

    if backend_cfg.kind != BackendKind::LlamaCpp {
        return Err(InferenceError::Config(format!(
            "backend kind '{}' requires `exec.cmd` in init.lua to launch or manage its server process",
            backend_cfg.kind
        )));
    }

    let mut placement = resolve_placement(config, &backend_cfg.llama);
    if draft_on == DraftOn::Detected {
        placement.draft_device = draft_device_for(&backend_cfg.llama)?;
    }
    let server_cfg = backend_cfg.llama.clone();

    let endpoint = backend_cfg
        .url
        .clone()
        .unwrap_or_else(|| server_cfg.endpoint_url());
    let (program, args) = build_llama_server_argv(&server_cfg, &placement)?;
    Ok(LlamaLaunchSpec {
        program,
        args,
        endpoint,
        draft_device: placement.draft_device,
        log_path: Some(server_log_path_for(backend_cfg)),
    })
}

/// A model server process wisp started; killed when dropped.
pub struct ManagedServer {
    child: Child,
    /// OS process ID.
    pub pid: Option<u32>,
}

impl ManagedServer {
    /// Track an already spawned process (tests of the daemon's server lifecycle).
    #[doc(hidden)]
    #[must_use]
    pub fn from_child(child: Child) -> Self {
        let pid = child.id();
        Self { child, pid }
    }

    /// Whether the process is still running.
    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Kill the process and wait for it to exit.
    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Whether `backend` answers its health probe within 2 s.
pub async fn backend_healthy(backend: &BackendConfig) -> bool {
    let headers = backend.resolved_headers().unwrap_or_default();
    let Ok(http) =
        LocalHttpClient::with_headers(&backend.effective_url(), Duration::from_secs(2), &headers)
    else {
        return false;
    };
    http.get_bytes(&backend.effective_health_path(), Duration::from_secs(2))
        .await
        .is_ok()
}

/// Start `backend`'s server and wait until it is healthy (see [`ready_timeout`]).
///
/// # Errors
/// Returns [`InferenceError`] if the launch spec is invalid, the process exits early, or it never
/// becomes healthy in time.
pub async fn start_managed_server(
    config: &WispConfig,
    backend: &BackendConfig,
) -> Result<ManagedServer, InferenceError> {
    // Ask the binary for its GPUs off the async threads; `launch_spec_for` then hits the cache.
    if backend.exec.cmd.is_none() && needs_device_probe(&backend.llama) {
        let bin = backend.llama.bin.clone();
        tokio::task::spawn_blocking(move || probe_devices(&bin))
            .await
            .map_err(|e| InferenceError::Backend(format!("GPU device probe failed: {e}")))?;
    }
    let spec = launch_spec_for(config, backend)?;
    if let Some(warning) = parallel_slot_warning(config, backend) {
        tracing::warn!("{warning}");
    }
    if let Some(warning) = mlock_limit_warning(backend, probe_memlock_soft_bytes()) {
        tracing::warn!("{warning}");
    }
    match spawn_until_healthy(backend, &spec).await {
        Err(e) if spec.draft_device.is_some() => {
            // Degrade instead of failing: the same server with the draft on the CPU.
            tracing::warn!(
                "llama-server with the draft model on {} did not start ({e}); retrying with the draft on the CPU",
                spec.draft_device.as_deref().unwrap_or_default()
            );
            let cpu = launch_spec_with(config, backend, DraftOn::Cpu)?;
            spawn_until_healthy(backend, &cpu).await
        }
        res => res,
    }
}

/// Spawn `spec` and wait until `backend` answers its health check.
async fn spawn_until_healthy(
    backend: &BackendConfig,
    spec: &LlamaLaunchSpec,
) -> Result<ManagedServer, InferenceError> {
    remove_dead_socket(backend).await;
    let (stdout, stderr) = server_log_stdio(spec.log_path.as_deref());
    let mut cmd = tokio::process::Command::new(&spec.program);
    cmd.args(&spec.args)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .kill_on_drop(true);
    if let Some(ref cwd) = backend.exec.cwd {
        cmd.current_dir(cwd);
    }
    if !backend.exec.env.is_empty() {
        cmd.envs(&backend.exec.env);
    }
    let child = cmd
        .spawn()
        .map_err(|e| InferenceError::Backend(format!("cannot start `{}`: {e}", spec.program)))?;
    let pid = child.id();
    let mut server = ManagedServer { child, pid };

    let deadline = Instant::now() + ready_timeout(backend);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = server.child.try_wait() {
            return Err(InferenceError::Backend(format!(
                "`{}` exited early with {status}{}",
                spec.program,
                log_context(spec)
            )));
        }
        if backend_healthy(backend).await {
            return Ok(server);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    server.stop().await;
    Err(InferenceError::Backend(format!(
        "timed out waiting for `{}` at {}{}",
        spec.program,
        spec.endpoint,
        log_context(spec)
    )))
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
    let ctx = resolve_placement(config, &backend.llama).ctx.max(256);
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
    let size = std::fs::metadata(backend.llama.model.as_deref()?)
        .ok()?
        .len();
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
/// that nothing answers on.
async fn remove_dead_socket(backend: &BackendConfig) {
    use std::os::unix::fs::FileTypeExt;
    let host = backend.llama.host.trim_start_matches("unix://");
    if !host.starts_with('/') {
        return;
    }
    let is_socket = std::fs::symlink_metadata(host).is_ok_and(|m| m.file_type().is_socket());
    if is_socket && !backend_healthy(backend).await {
        tracing::info!(socket = %host, "removing stale model server socket");
        let _ = std::fs::remove_file(host);
    }
}

/// How long a starting server may take: `exec.ready_timeout_secs`, but at least what loading
/// its GGUF needs (about 15 s plus 6 s per GiB, e.g. ~2 min for a 20 GiB model with `mlock`),
/// at most 5 minutes.
fn ready_timeout(backend: &BackendConfig) -> Duration {
    const GIB: u64 = 1024 * 1024 * 1024;
    let file_gib = backend
        .llama
        .model
        .as_deref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len().div_ceil(GIB));
    let by_size = 15 + 6 * file_gib;
    Duration::from_secs(backend.exec.ready_timeout_secs.max(by_size).clamp(1, 300))
}

/// What wisp knows about a GGUF before its server runs: name, file size, and the parameter
/// count read from the name (else estimated from the size). `None` without a readable file.
fn gguf_model_profile(server_cfg: &LlamaServerConfig) -> Option<ModelProfile> {
    let path = Path::new(server_cfg.model.as_deref()?);
    let size = std::fs::metadata(path).ok()?.len();
    let name = model_stem(path)?;
    let params = estimate_params_billions(&name, size);
    Some(ModelProfile {
        name,
        backend: BackendKind::LlamaCpp,
        param_billions: params,
        quantization: None,
        size_mib: size / (1024 * 1024),
        max_ctx_trained: None,
        served_ctx: None,
        class: ModelClass::from_params_billions(params),
        supports_tools: true,
    })
}

/// CPU placement for a managed server (`server_cfg.side` = the reserved side cores).
#[must_use]
pub fn resolve_placement(config: &WispConfig, server_cfg: &LlamaServerConfig) -> ServerPlacement {
    let host = probe_host_for_config(config);
    // Size the server for the GGUF it loads: without it the profile falls back to the
    // smallest model class and its context cap.
    let gguf = gguf_model_profile(server_cfg);
    let profile = compute_adaptive_profile(
        &host,
        gguf.as_slice(),
        config,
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
    /// Device for the speculative draft model (`-devd`; `None` = the CPU). Main always stays
    /// on the CPU (`-ngl 0`).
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

/// Build a `taskset`-pinned `llama-server` `(program, args)` launch specification.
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

    let threads = place.threads.max(1);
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
    let split_batch = !place.cpus.is_empty() && place.batch_cpus != place.cpus;
    if split_batch {
        push("-C", cpu_mask_hex(&place.cpus));
        push("-Cb", cpu_mask_hex(&place.batch_cpus));
    }
    push("-c", ctx_size.to_string());
    // Main stays on the pinned CPU cores: never let a GPU build's `-ngl auto` default move
    // it. (`extra_args` come last, so a user can still override this.)
    push("-ngl", "0".to_string());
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

    let mut pin: Vec<usize> = place
        .cpus
        .iter()
        .chain(&place.batch_cpus)
        .copied()
        .collect();
    pin.sort_unstable();
    pin.dedup();
    if !pin.is_empty() && cfg!(target_os = "linux") {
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
    use super::*;
    use wisp_config::SpeculativeConfig;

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
        backend.exec.cmd = Some("sh".to_string());
        backend.exec.args = vec![
            "-c".to_string(),
            "echo 'error loading model: bad magic' >&2; exit 3".to_string(),
        ];
        backend.url = Some("http://127.0.0.1:1".to_string());
        let err = match start_managed_server(&WispConfig::baseline(), &backend).await {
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
        remove_dead_socket(&backend).await;
        assert!(!sock.exists(), "stale socket removed");

        let plain = dir.path().join("not-a-socket");
        std::fs::write(&plain, "keep me")?;
        backend.llama.host = plain.display().to_string();
        remove_dead_socket(&backend).await;
        assert!(plain.exists(), "regular files are never removed");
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
        assert_eq!(ready_timeout(&backend), Duration::from_secs(15 + 6 * 20));

        // A small model keeps the configured timeout; an unreadable path falls back to it.
        backend.llama.model = Some("/nonexistent/x.gguf".to_string());
        assert_eq!(
            ready_timeout(&backend),
            Duration::from_secs(backend.exec.ready_timeout_secs.max(15))
        );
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
        if cfg!(target_os = "linux") {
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
            draft_device: None,
            log_path: Some(log.clone()),
        };
        let err = match spawn_until_healthy(&backend, &spec).await {
            Ok(_) => return Err("fake server came up".into()),
            Err(e) => e.to_string(),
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
    fn main_stays_on_cpu_and_only_the_draft_is_offloaded() -> Result<(), InferenceError> {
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

    #[test]
    fn launch_spec_keeps_the_draft_on_cpu_when_gpu_is_off() -> Result<(), InferenceError> {
        let mut backend = BackendConfig::primary_default();
        backend.kind = BackendKind::LlamaCpp;
        backend.llama = base_cfg();
        // A binary that does not exist: the probe must not even be needed with `gpu = "off"`.
        backend.llama.bin = "/nonexistent/llama-server".to_string();
        backend.llama.speculative = Some(SpeculativeConfig {
            draft: Some("/m/0.5b.gguf".to_string()),
            gpu: Some("off".to_string()),
            ..Default::default()
        });
        let spec = launch_spec_for(&WispConfig::default(), &backend)?;
        assert!(spec.draft_device.is_none());
        assert_eq!(flag(&spec.args, "-ngld"), Some("0"));

        // Auto with a binary that lists nothing: CPU as well. An explicit device it does not
        // list is a config error.
        if let Some(sp) = backend.llama.speculative.as_mut() {
            sp.gpu = None;
        }
        assert!(
            launch_spec_for(&WispConfig::default(), &backend)?
                .draft_device
                .is_none()
        );
        if let Some(sp) = backend.llama.speculative.as_mut() {
            sp.gpu = Some("Vulkan0".to_string());
        }
        assert!(launch_spec_for(&WispConfig::default(), &backend).is_err());
        Ok(())
    }
}
