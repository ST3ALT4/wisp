//! Unix Domain Socket NDJSON-RPC daemon server, cached discovery/Lua workers, watchdog, and sync/async clients.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use futures_util::{SinkExt, StreamExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex, RwLock, Semaphore, watch};
use tokio_util::codec::{Framed, LinesCodec};
use uuid::Uuid;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    AgentEvent, AskRequest, DaemonStatus, DoctorReport, MAX_RPC_LINE_BYTES, ModelProfile,
    ModelTier, PROTOCOL_VERSION, ReasoningEffort, ResidencyPolicy, RpcMethod, RpcPayload,
    RpcRequest, RpcResponse, RunRequest, SamplingParams, SessionSummary, WarmupMode,
};

use crate::agent::{AgentLoopContext, run_agent_loop};
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::prefix::DEFAULT_AGENT_SYSTEM_PROMPT;
use crate::error::CoreError;
use crate::inference::llamacpp::build_llama_server_argv;
use crate::inference::local_http::LocalHttpClient;
use crate::inference::{
    ChatMessage, ChatRequest, InferenceProvider, collect_stream_events, pre_serialize_tools,
};
use crate::lua_bridge::{apply_lua_state, build_lua_runtime_config};
use crate::router::TurnRouter;
use crate::store::{EventStore, unix_epoch_secs};
use crate::sysprobe::{
    compute_adaptive_profile, probe_host_for_config, probe_memory_snapshot, resolve_harness_cpus,
};
use crate::tools::tool_schemas;
use crate::{build_fast_provider, build_provider};

/// Maximum concurrent client socket connections accepted by `wispd`.
const MAX_CONCURRENT_CONNECTIONS: usize = 32;

/// TTL for cached backend model metadata before re-querying `/v1/models` + `/props`.
const MODEL_CACHE_TTL: Duration = Duration::from_secs(30);

#[derive(Debug, Default)]
struct ModelCache {
    fetched_at: Option<Instant>,
    models: Vec<ModelProfile>,
    fast_model: Option<String>,
}

type WorkspaceWorkerCache = HashMap<PathBuf, (Option<SystemTime>, Arc<LuaWorker>)>;

/// Shared daemon state handling RPC connections, warm-up, watchdog, and cached workers.
pub struct DaemonRuntime {
    config: RwLock<WispConfig>,
    provider: RwLock<Arc<dyn InferenceProvider>>,
    fast_provider: RwLock<Option<Arc<dyn InferenceProvider>>>,
    child_manager: Arc<ChildLifecycleManager>,
    lua_worker: Option<Arc<LuaWorker>>,
    workspace_workers: Mutex<WorkspaceWorkerCache>,
    model_cache: Mutex<ModelCache>,
    store: EventStore,
    started_at: Instant,
    socket_path: PathBuf,
    conn_semaphore: Arc<Semaphore>,
    inference_semaphore: Arc<Semaphore>,
    fast_semaphore: Arc<Semaphore>,
    active_model: Mutex<Option<String>>,
    managed_primary: Mutex<Option<ManagedPrimaryServer>>,
}

struct ManagedPrimaryServer {
    child: tokio::process::Child,
}

impl Drop for ManagedPrimaryServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

impl DaemonRuntime {
    /// Construct a new daemon runtime around a configured primary provider and plain-text store.
    #[must_use]
    pub fn new(
        config: WispConfig,
        provider: Arc<dyn InferenceProvider>,
        store: EventStore,
        socket_path: PathBuf,
    ) -> Self {
        Self::with_fast_provider(config, provider, None, store, socket_path)
    }

    /// Construct a daemon runtime with an optional co-resident `Fast` (`0.5B-1B`) sidecar provider.
    #[must_use]
    pub fn with_fast_provider(
        config: WispConfig,
        provider: Arc<dyn InferenceProvider>,
        fast_provider: Option<Arc<dyn InferenceProvider>>,
        store: EventStore,
        socket_path: PathBuf,
    ) -> Self {
        let lua_worker = if config.lua_enabled {
            let host = probe_host_for_config(&config);
            let harness_cpus = resolve_harness_cpus(&host, &config);
            let lua_cfg = build_lua_runtime_config(&config, None, &harness_cpus, true);
            Some(Arc::new(LuaWorker::new(lua_cfg)))
        } else {
            None
        };
        Self {
            config: RwLock::new(config),
            provider: RwLock::new(provider),
            fast_provider: RwLock::new(fast_provider),
            child_manager: Arc::new(ChildLifecycleManager::new()),
            lua_worker,
            workspace_workers: Mutex::new(HashMap::new()),
            model_cache: Mutex::new(ModelCache::default()),
            store,
            started_at: Instant::now(),
            socket_path,
            conn_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNECTIONS)),
            inference_semaphore: Arc::new(Semaphore::new(1)),
            fast_semaphore: Arc::new(Semaphore::new(1)),
            active_model: Mutex::new(None),
            managed_primary: Mutex::new(None),
        }
    }

    /// Snapshot the currently active primary inference provider.
    pub async fn primary_provider(&self) -> Arc<dyn InferenceProvider> {
        Arc::clone(&*self.provider.read().await)
    }

    /// Snapshot the currently configured fast sidecar inference provider, if any.
    pub async fn sidecar_provider(&self) -> Option<Arc<dyn InferenceProvider>> {
        self.fast_provider.read().await.clone()
    }

    /// Rebuild active primary/sidecar providers when backend kind or endpoint URLs change.
    pub async fn rebuild_providers_if_changed(
        &self,
        prev: &WispConfig,
        next: &WispConfig,
    ) -> Result<(), CoreError> {
        let primary_changed = prev.backend != next.backend
            || prev.ollama_url != next.ollama_url
            || prev.llamacpp_url != next.llamacpp_url;
        if primary_changed {
            let fresh = build_provider(next)?;
            *self.provider.write().await = fresh;
        }
        if prev.fast_llamacpp_url != next.fast_llamacpp_url {
            let fresh_fast = build_fast_provider(next)?;
            *self.fast_provider.write().await = fresh_fast;
        }
        Ok(())
    }

    /// Access the orchestrator child lifecycle manager.
    #[must_use]
    pub fn child_manager(&self) -> &Arc<ChildLifecycleManager> {
        &self.child_manager
    }

    /// Load or hot-reload `wisp.conf` and configured Lua scripts, clearing caches and updating providers.
    pub async fn reload_lua_and_conf(&self) -> Result<(usize, usize, Vec<String>), CoreError> {
        let prev = self.config.read().await.clone();
        let mut next = WispConfig::load().unwrap_or_else(|_| prev.clone());
        let defaults = WispConfig::default();
        if prev.lua_init_path.is_some() && next.lua_init_path.is_none() {
            next.lua_init_path = prev.lua_init_path.clone();
        }
        if next.socket_path == defaults.socket_path && prev.socket_path != defaults.socket_path {
            next.socket_path = prev.socket_path.clone();
        }
        if next.db_path == defaults.db_path && prev.db_path != defaults.db_path {
            next.db_path = prev.db_path.clone();
        }

        *self.model_cache.lock().await = ModelCache::default();
        self.workspace_workers.lock().await.clear();

        let (hooks, tools, harnesses) = if let Some(worker) = &self.lua_worker {
            let state = worker
                .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                .await?;
            apply_lua_state(&mut next, &state);
            let harnesses = state.harnesses.into_iter().map(|h| h.name).collect();
            (state.hook_count, state.tools.len(), harnesses)
        } else {
            (0, 0, Vec::new())
        };

        self.rebuild_providers_if_changed(&prev, &next).await?;
        let backend_launch_changed =
            prev.llama != next.llama || prev.backend_exec != next.backend_exec;
        *self.config.write().await = next;
        if backend_launch_changed {
            self.stop_managed_primary().await;
            self.ensure_primary_backend_started().await;
        }
        Ok((hooks, tools, harnesses))
    }

    async fn stop_managed_primary(&self) {
        let mut guard = self.managed_primary.lock().await;
        if let Some(mut existing) = guard.take() {
            let _ = existing.child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(3), existing.child.wait()).await;
        }
    }

    async fn discover_models_cached(
        &self,
        force_refresh: bool,
    ) -> Result<(Vec<ModelProfile>, Option<String>), CoreError> {
        if !force_refresh {
            let guard = self.model_cache.lock().await;
            if let Some(ts) = guard.fetched_at
                && ts.elapsed() < MODEL_CACHE_TTL
                && !guard.models.is_empty()
            {
                return Ok((guard.models.clone(), guard.fast_model.clone()));
            }
        }

        let provider = self.primary_provider().await;
        let mut models = provider.discover_models().await?;
        let mut fast_discovered_model = None;
        if let Some(fast) = self.sidecar_provider().await
            && let Ok(fast_list) = fast.discover_models().await
        {
            fast_discovered_model = fast_list.first().map(|m| m.name.clone());
            for fm in fast_list {
                if !models.iter().any(|m| m.name == fm.name) {
                    models.push(fm);
                }
            }
        }

        let mut guard = self.model_cache.lock().await;
        guard.fetched_at = Some(Instant::now());
        guard.models = models.clone();
        guard.fast_model = fast_discovered_model.clone();
        Ok((models, fast_discovered_model))
    }

    async fn resolve_lua_worker_for_cwd(
        &self,
        cwd: &Path,
        cfg: &mut WispConfig,
        harness_cpus: &[usize],
    ) -> Result<Option<Arc<LuaWorker>>, CoreError> {
        if !cfg.lua_enabled {
            return Ok(None);
        }
        let ws_init = cwd.join(".wisp").join("init.lua");
        if !ws_init.is_file() {
            if let Some(worker) = &self.lua_worker {
                let (state, _) = worker
                    .reload_if_changed_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                    .await?;
                apply_lua_state(cfg, &state);
                return Ok(Some(Arc::clone(worker)));
            }
            return Ok(None);
        }

        let mtime = fs::metadata(&ws_init).ok().and_then(|m| m.modified().ok());
        {
            let cache = self.workspace_workers.lock().await;
            if let Some((saved_mtime, cached)) = cache.get(cwd)
                && *saved_mtime == mtime
            {
                let (state, _) = cached
                    .reload_if_changed_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                    .await?;
                apply_lua_state(cfg, &state);
                return Ok(Some(Arc::clone(cached)));
            }
        }

        let lua_cfg = build_lua_runtime_config(cfg, Some(cwd), harness_cpus, true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        apply_lua_state(cfg, &state);

        let mut cache = self.workspace_workers.lock().await;
        cache.insert(cwd.to_path_buf(), (mtime, Arc::clone(&worker)));
        Ok(Some(worker))
    }

    /// Gather live hardware capabilities, backend models, and computed adaptive profile.
    pub async fn build_doctor_report(&self) -> DoctorReport {
        let cfg = self.config.read().await.clone();
        let host = probe_host_for_config(&cfg);
        let (backend_reachable, backend_error, models) =
            match self.discover_models_cached(true).await {
                Ok((list, _)) => (true, None, list),
                Err(err) => (false, Some(err.to_string()), Vec::new()),
            };
        let profile = compute_adaptive_profile(&host, &models, &cfg, None);
        let provider = self.primary_provider().await;
        DoctorReport {
            host,
            backend: provider.kind(),
            backend_url: provider.base_url().to_string(),
            backend_reachable,
            backend_error,
            models,
            profile,
        }
    }

    /// Build a live status snapshot for `wisp ping`.
    pub async fn build_status(&self) -> DaemonStatus {
        let cfg = self.config.read().await.clone();
        let host = probe_host_for_config(&cfg);
        let models = self
            .discover_models_cached(false)
            .await
            .map(|(m, _)| m)
            .unwrap_or_default();
        let profile = compute_adaptive_profile(&host, &models, &cfg, None);
        DaemonStatus {
            pid: std::process::id(),
            rss_mib: current_process_rss_mib(),
            socket_path: self.socket_path.display().to_string(),
            protocol_version: PROTOCOL_VERSION,
            uptime_secs: self.started_at.elapsed().as_secs(),
            host,
            profile,
        }
    }

    /// Run startup warm-up asynchronously so SSD-mmap'd pages and Slot 0 KV prefix are hot.
    pub async fn run_startup_warmup(&self) {
        let cfg = self.config.read().await.clone();
        if cfg.warmup_mode == WarmupMode::Off {
            return;
        }
        let Ok((models, _)) = self.discover_models_cached(true).await else {
            return;
        };
        let host = probe_host_for_config(&cfg);
        let profile = compute_adaptive_profile(&host, &models, &cfg, None);
        let Some(model) = profile
            .selected_think_model
            .clone()
            .or(profile.selected_fast_model.clone())
        else {
            return;
        };

        let (messages, tools_vec) = match cfg.warmup_mode {
            WarmupMode::Prefix => (
                vec![
                    ChatMessage::system(DEFAULT_AGENT_SYSTEM_PROMPT),
                    ChatMessage::user("ready"),
                ],
                tool_schemas(profile.max_tools_exposed),
            ),
            WarmupMode::Ping => (vec![ChatMessage::user("hi")], Vec::new()),
            WarmupMode::Off => return,
        };
        let tools_raw_json = pre_serialize_tools(&tools_vec);

        let Ok(_permit) = self.inference_semaphore.acquire().await else {
            return;
        };
        let req = ChatRequest {
            model,
            messages: Arc::from(messages),
            num_ctx: profile.max_num_ctx,
            num_thread: profile.inference_threads,
            keep_alive: None,
            id_slot: Some(cfg.primary_slot),
            cache_prompt: true,
            reasoning_effort: Some(ReasoningEffort::Off),
            preserve_thinking: false,
            sampling: SamplingParams {
                max_tokens: Some(1),
                ..SamplingParams::default()
            },
            tools: Arc::new(tools_vec),
            tools_raw_json,
            tool_choice: None,
            response_format: None,
            grammar: None,
            stop: cfg.prompt.stop.clone(),
            chat_template_kwargs: cfg.prompt.chat_template_kwargs.clone(),
        };
        let provider = self.primary_provider().await;
        if let Err(err) = provider.warmup(req).await {
            tracing::debug!(error = %err, "background warm-up skipped or failed");
        } else {
            tracing::info!(mode = %cfg.warmup_mode, slot = cfg.primary_slot, "background warm-up completed");
        }
    }

    /// Spawn the primary backend process when `llama.auto_start` or `backend_exec.auto_start` is enabled and unreachable.
    pub async fn ensure_primary_backend_started(&self) {
        let cfg = self.config.read().await.clone();
        if !(cfg.backend_exec.auto_start || cfg.llama.auto_start) {
            return;
        }
        let endpoint = cfg.active_backend_url().to_string();
        let health_path = if cfg.backend == wisp_proto::BackendKind::Ollama
            && cfg.backend_exec.health_path == "/health"
        {
            "/api/tags".to_string()
        } else {
            cfg.backend_exec.health_path.clone()
        };
        if let Ok(http) = LocalHttpClient::new(&endpoint, Duration::from_secs(2))
            && http
                .get_bytes(&health_path, Duration::from_secs(2))
                .await
                .is_ok()
        {
            return;
        }

        let mut guard = self.managed_primary.lock().await;
        if let Some(existing) = guard.as_mut()
            && existing.child.try_wait().ok().flatten().is_none()
        {
            return;
        }

        let host = probe_host_for_config(&cfg);
        let profile = compute_adaptive_profile(&host, &[], &cfg, None);
        let launch = if let Some(cmd) = cfg.backend_exec.cmd.as_deref() {
            Ok((cmd.to_string(), cfg.backend_exec.args.clone()))
        } else if cfg.backend == wisp_proto::BackendKind::LlamaCpp && cfg.llama.model.is_some() {
            build_llama_server_argv(
                &cfg.llama,
                &host.compute_cpu_ids,
                profile.inference_threads.max(1),
                profile.max_num_ctx,
            )
        } else {
            return;
        };

        let (prog, args) = match launch {
            Ok(spec) => spec,
            Err(err) => {
                tracing::warn!(error = %err, "cannot auto-start primary backend");
                return;
            }
        };

        let mut cmd = tokio::process::Command::new(&prog);
        cmd.args(&args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        if let Some(ref cwd) = cfg.backend_exec.cwd {
            cmd.current_dir(cwd);
        }
        if !cfg.backend_exec.env.is_empty() {
            cmd.envs(&cfg.backend_exec.env);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                tracing::warn!(program = %prog, error = %err, "failed spawning primary backend");
                return;
            }
        };

        let deadline =
            Instant::now() + Duration::from_secs(cfg.backend_exec.ready_timeout_secs.clamp(1, 120));
        if let Ok(http) = LocalHttpClient::new(&endpoint, Duration::from_secs(2)) {
            while Instant::now() < deadline {
                if let Ok(Some(status)) = child.try_wait() {
                    tracing::warn!(program = %prog, %status, "auto-started backend exited early");
                    return;
                }
                if http
                    .get_bytes(&health_path, Duration::from_secs(2))
                    .await
                    .is_ok()
                {
                    tracing::info!(program = %prog, %endpoint, "auto-started primary backend ready");
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
        *guard = Some(ManagedPrimaryServer { child });
    }
}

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
    if let Some(worker) = &runtime.lua_worker
        && let Ok(state) = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await
    {
        let prev = runtime.config.read().await.clone();
        let mut next = prev.clone();
        apply_lua_state(&mut next, &state);
        if let Err(err) = runtime.rebuild_providers_if_changed(&prev, &next).await {
            tracing::warn!(error = %err, "failed updating providers from Lua startup config");
        }
        *runtime.config.write().await = next;
    }

    runtime.ensure_primary_backend_started().await;

    if runtime.config.read().await.warmup_mode != WarmupMode::Off {
        let rt_warm = Arc::clone(&runtime);
        tokio::spawn(async move {
            rt_warm.run_startup_warmup().await;
        });
    }

    // Background memory & swap watchdog protecting OS responsiveness, page cache, and child TTLs.
    let rt_watch = Arc::clone(&runtime);
    let mut watch_shutdown = shutdown_rx.clone();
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
                    let swap_crit = cfg.max_swap_used_mib > 0 && mem.swap_used_mib > cfg.max_swap_used_mib * 2;
                    let slot = cfg.primary_slot;
                    drop(cfg);

                    for (cid, model, reason) in rt_watch
                        .child_manager
                        .reap_idle_and_pressure(critical_ram || swap_crit)
                        .await
                    {
                        tracing::info!(child = %cid, model = %model, reason = %reason, "reaped child worker");
                    }

                    if (critical_ram || swap_crit)
                        && let Ok(_permit) = rt_watch.inference_semaphore.try_acquire()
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

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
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

/// Send one RPC request over a synchronous `std::os::unix::net::UnixStream` (zero Tokio threads).
pub fn call_unix_stream_sync<F>(
    mut stream: StdUnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let raw = serde_json::to_string(request)?;
    stream
        .write_all(raw.as_bytes())
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
    stream
        .write_all(b"\n")
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
    stream
        .flush()
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_RPC_LINE_BYTES {
            return Err(CoreError::Inference(format!(
                "RPC response exceeded {MAX_RPC_LINE_BYTES} bytes"
            )));
        }
        if line.trim().is_empty() {
            continue;
        }
        let resp: RpcResponse = serde_json::from_str(&line)?;
        match resp {
            RpcResponse::Event { event, .. } => on_event(event)?,
            RpcResponse::Result { payload, .. } => return Ok(payload),
            RpcResponse::Error { code, message, .. } => {
                return Err(CoreError::Inference(format!("{code}: {message}")));
            }
        }
    }

    Err(CoreError::DaemonUnavailable(
        "daemon closed connection before sending terminal result".to_string(),
    ))
}

/// Send one RPC request over an existing async `UnixStream`, forwarding streaming events to `on_event`.
pub async fn call_unix_stream<F>(
    stream: UnixStream,
    request: &RpcRequest,
    mut on_event: F,
) -> Result<RpcPayload, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let mut framed = Framed::new(stream, LinesCodec::new_with_max_length(MAX_RPC_LINE_BYTES));
    let raw = serde_json::to_string(request)?;
    framed
        .send(raw)
        .await
        .map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;

    while let Some(line_res) = framed.next().await {
        let line = line_res.map_err(|e| CoreError::DaemonUnavailable(e.to_string()))?;
        let resp: RpcResponse = serde_json::from_str(&line)?;
        match resp {
            RpcResponse::Event { event, .. } => on_event(event)?,
            RpcResponse::Result { payload, .. } => return Ok(payload),
            RpcResponse::Error { code, message, .. } => {
                return Err(CoreError::Inference(format!("{code}: {message}")));
            }
        }
    }

    Err(CoreError::DaemonUnavailable(
        "daemon closed connection before sending terminal result".to_string(),
    ))
}

async fn handle_connection(stream: UnixStream, rt: Arc<DaemonRuntime>) -> Result<(), CoreError> {
    let mut framed = Framed::new(stream, LinesCodec::new_with_max_length(MAX_RPC_LINE_BYTES));

    while let Some(line_res) = framed.next().await {
        let line = match line_res {
            Ok(l) => l,
            Err(err) => {
                let err_frame = RpcResponse::Error {
                    id: String::new(),
                    code: "framing_error".to_string(),
                    message: err.to_string(),
                };
                let _ = send_frame(&mut framed, &err_frame).await;
                break;
            }
        };

        if line.trim().is_empty() {
            continue;
        }

        let req: RpcRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(err) => {
                let err_frame = RpcResponse::Error {
                    id: String::new(),
                    code: "invalid_request".to_string(),
                    message: err.to_string(),
                };
                send_frame(&mut framed, &err_frame).await?;
                continue;
            }
        };

        if req.version != PROTOCOL_VERSION {
            let err_frame = RpcResponse::Error {
                id: req.id,
                code: "version_mismatch".to_string(),
                message: format!(
                    "expected protocol version {PROTOCOL_VERSION}, got {}",
                    req.version
                ),
            };
            send_frame(&mut framed, &err_frame).await?;
            continue;
        }

        let req_id = req.id.clone();
        match req.call {
            RpcMethod::Ping => {
                let status = rt.build_status().await;
                send_frame(
                    &mut framed,
                    &RpcResponse::Result {
                        id: req_id,
                        payload: RpcPayload::Pong(Box::new(status)),
                    },
                )
                .await?;
            }
            RpcMethod::Doctor => {
                let report = rt.build_doctor_report().await;
                send_frame(
                    &mut framed,
                    &RpcResponse::Result {
                        id: req_id,
                        payload: RpcPayload::Doctor(Box::new(report)),
                    },
                )
                .await?;
            }
            RpcMethod::ListSessions { query, limit } => {
                match rt.store.list_sessions(query.as_deref(), limit) {
                    Ok(sessions) => {
                        send_frame(
                            &mut framed,
                            &RpcResponse::Result {
                                id: req_id,
                                payload: RpcPayload::Sessions(sessions),
                            },
                        )
                        .await?;
                    }
                    Err(err) => {
                        send_error(&mut framed, &req_id, &err).await?;
                    }
                }
            }
            RpcMethod::Ask(ask_req) => {
                if let Err(err) = handle_ask(&rt, &req_id, ask_req, &mut framed).await {
                    send_error(&mut framed, &req_id, &err).await?;
                }
            }
            RpcMethod::Run(run_req) => {
                if let Err(err) = handle_run(&rt, &req_id, run_req, &mut framed).await {
                    send_error(&mut framed, &req_id, &err).await?;
                }
            }
            RpcMethod::ReloadLua => match rt.reload_lua_and_conf().await {
                Ok((hooks, tools, harnesses)) => {
                    send_frame(
                        &mut framed,
                        &RpcResponse::Result {
                            id: req_id,
                            payload: RpcPayload::Reloaded {
                                hooks,
                                tools,
                                harnesses,
                            },
                        },
                    )
                    .await?;
                }
                Err(err) => {
                    send_error(&mut framed, &req_id, &err).await?;
                }
            },
            RpcMethod::ListChildren => {
                let list = rt.child_manager.list_children().await;
                send_frame(
                    &mut framed,
                    &RpcResponse::Result {
                        id: req_id,
                        payload: RpcPayload::Children(list),
                    },
                )
                .await?;
            }
            RpcMethod::ReleaseChild { child_id } => {
                let _ = rt
                    .child_manager
                    .release_child(child_id.as_deref(), "user_released")
                    .await;
                let remaining = rt.child_manager.list_children().await;
                send_frame(
                    &mut framed,
                    &RpcResponse::Result {
                        id: req_id,
                        payload: RpcPayload::Children(remaining),
                    },
                )
                .await?;
            }
        }
    }

    Ok(())
}

async fn handle_ask(
    rt: &Arc<DaemonRuntime>,
    req_id: &str,
    ask: AskRequest,
    framed: &mut Framed<UnixStream, LinesCodec>,
) -> Result<(), CoreError> {
    let _infer_permit = rt
        .inference_semaphore
        .acquire()
        .await
        .map_err(|_| CoreError::Internal("inference semaphore closed".to_string()))?;

    let cfg = rt.config.read().await.clone();
    let host = probe_host_for_config(&cfg);
    let (models, _) = rt.discover_models_cached(false).await?;
    if models.is_empty() && ask.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }

    let profile = compute_adaptive_profile(&host, &models, &cfg, ask.model_override.as_deref());
    let model = ask
        .model_override
        .clone()
        .or_else(|| match ask.tier {
            ModelTier::Fast => profile.selected_fast_model.clone(),
            ModelTier::Think => profile.selected_think_model.clone(),
        })
        .ok_or(CoreError::NoModelsAvailable)?;

    let primary_provider = rt.primary_provider().await;
    if profile.residency_policy != ResidencyPolicy::CoResident {
        let mut active = rt.active_model.lock().await;
        if let Some(prev) = active.as_deref()
            && prev != model
        {
            let _ = primary_provider.unload_model(prev).await;
        }
        *active = Some(model.clone());
    }

    let session_id = Uuid::new_v4().to_string();
    let full_prompt = compose_prompt(&ask);
    let summary = SessionSummary {
        id: session_id.clone(),
        cwd: ask.cwd.clone(),
        tier: ask.tier,
        model: model.clone(),
        title: derive_title(&ask.prompt),
        created_at: unix_epoch_secs(),
    };
    let mut log_events =
        begin_rpc_session(rt, framed, req_id, &summary, &full_prompt, &profile).await?;

    let route = TurnRouter::route(
        &ask.prompt,
        ask.stdin_context.as_deref(),
        false,
        0,
        if ask.tier == ModelTier::Fast {
            Some(ReasoningEffort::Off)
        } else {
            None
        },
    );

    let keep_alive = Some(match profile.residency_policy {
        ResidencyPolicy::CoResident => "5m".to_string(),
        ResidencyPolicy::SwapOnTierChange | ResidencyPolicy::SingleModelOnly => "2m".to_string(),
    });

    let sys_prompt = cfg.system_prompt_override.clone().unwrap_or_else(|| {
        "You are wisp, a concise, accurate coding assistant. Answer directly without fluff."
            .to_string()
    });
    let formatted_user = cfg.prompt.format_user_prompt(&full_prompt);
    let chat_req = ChatRequest {
        model,
        messages: Arc::from([
            ChatMessage::system(sys_prompt),
            ChatMessage::user(formatted_user),
        ]),
        num_ctx: profile.max_num_ctx,
        num_thread: profile.inference_threads,
        keep_alive,
        id_slot: Some(cfg.primary_slot),
        cache_prompt: true,
        reasoning_effort: Some(route.effort),
        preserve_thinking: false,
        sampling: cfg.sampling.apply(route.effort, route.sampling),
        tools: Arc::new(Vec::new()),
        tools_raw_json: None,
        tool_choice: None,
        response_format: None,
        grammar: None,
        stop: cfg.prompt.stop.clone(),
        chat_template_kwargs: cfg.prompt.chat_template_kwargs.clone(),
    };

    let rx = primary_provider.stream_chat(chat_req).await?;
    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel::<AgentEvent>(64);
    let sid = session_id.clone();
    let collect_fut = collect_stream_events(rx, move |delta| {
        let ev = match delta {
            crate::inference::CollectedDelta::Reasoning(r) => AgentEvent::ReasoningDelta {
                session_id: sid.clone(),
                text: r,
            },
            crate::inference::CollectedDelta::Token(t) => AgentEvent::TokenDelta {
                session_id: sid.clone(),
                text: t,
            },
        };
        let _ = ev_tx.try_send(ev);
        Ok(())
    });

    let collected = stream_rpc_events(collect_fut, ev_rx, framed, req_id).await?;

    if !collected.text.is_empty() {
        log_events.push(AgentEvent::TokenDelta {
            session_id: session_id.clone(),
            text: collected.text,
        });
    }
    if let Some(ref stats) = collected.stats {
        let ev_stats = AgentEvent::InferenceCompleted {
            session_id: session_id.clone(),
            stats: stats.clone(),
        };
        send_event(framed, req_id, &ev_stats).await?;
        log_events.push(ev_stats);
    }

    finish_rpc_session(
        rt,
        framed,
        req_id,
        &session_id,
        log_events,
        RpcPayload::AskDone {
            session_id: session_id.clone(),
            stats: collected.stats,
        },
    )
    .await
}

async fn handle_run(
    rt: &Arc<DaemonRuntime>,
    req_id: &str,
    run_req: RunRequest,
    framed: &mut Framed<UnixStream, LinesCodec>,
) -> Result<(), CoreError> {
    let mut cfg = rt.config.read().await.clone();
    let host = probe_host_for_config(&cfg);
    let harness_cpus = resolve_harness_cpus(&host, &cfg);
    let lua_worker = rt
        .resolve_lua_worker_for_cwd(Path::new(&run_req.cwd), &mut cfg, &harness_cpus)
        .await?;

    let (models, fast_discovered_model) = rt.discover_models_cached(false).await?;
    if models.is_empty() && run_req.model_override.is_none() {
        return Err(CoreError::NoModelsAvailable);
    }

    let profile = compute_adaptive_profile(&host, &models, &cfg, run_req.model_override.as_deref());
    let think_model = run_req
        .model_override
        .clone()
        .or_else(|| profile.selected_think_model.clone())
        .or_else(|| profile.selected_fast_model.clone())
        .ok_or(CoreError::NoModelsAvailable)?;

    let fast_model = cfg
        .fast_model_override
        .clone()
        .or(fast_discovered_model)
        .or_else(|| profile.selected_fast_model.clone());

    let session_id = Uuid::new_v4().to_string();
    let tier = run_req.tier.unwrap_or(ModelTier::Think);
    let summary = SessionSummary {
        id: session_id.clone(),
        cwd: run_req.cwd.clone(),
        tier,
        model: think_model.clone(),
        title: derive_title(&run_req.prompt),
        created_at: unix_epoch_secs(),
    };
    let mut log_events =
        begin_rpc_session(rt, framed, req_id, &summary, &run_req.prompt, &profile).await?;

    let (tx, rx) = tokio::sync::mpsc::channel::<AgentEvent>(64);
    let primary_provider = rt.primary_provider().await;
    let fast_provider = rt.sidecar_provider().await;

    let run_future = run_agent_loop(
        AgentLoopContext {
            session_id: &session_id,
            req: &run_req,
            config: &cfg,
            profile: &profile,
            harness_cpus: &harness_cpus,
            think_provider: primary_provider,
            fast_provider,
            think_model,
            fast_model,
            inference_semaphore: Arc::clone(&rt.inference_semaphore),
            fast_semaphore: Arc::clone(&rt.fast_semaphore),
            lua_worker,
            child_manager: Some(Arc::clone(&rt.child_manager)),
        },
        move |ev| {
            tx.try_send(ev)
                .map_err(|e| CoreError::Internal(format!("event stream buffer full: {e}")))
        },
    );

    let run_res = stream_rpc_events(run_future, rx, framed, req_id).await?;
    log_events.extend(run_res.log_events);

    finish_rpc_session(
        rt,
        framed,
        req_id,
        &session_id,
        log_events,
        RpcPayload::RunDone {
            session_id: session_id.clone(),
            steps: run_res.steps,
            stats: run_res.final_stats,
        },
    )
    .await
}

async fn begin_rpc_session(
    rt: &DaemonRuntime,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    summary: &SessionSummary,
    stored_prompt: &str,
    profile: &wisp_proto::AdaptiveProfile,
) -> Result<Vec<AgentEvent>, CoreError> {
    rt.store.create_session(summary, stored_prompt)?;

    let ev_started = AgentEvent::SessionStarted {
        session_id: summary.id.clone(),
        tier: summary.tier,
        model: summary.model.clone(),
        cwd: summary.cwd.clone(),
    };
    let ev_profile = AgentEvent::ProfileComputed {
        session_id: summary.id.clone(),
        profile: profile.clone(),
    };
    send_event(framed, req_id, &ev_started).await?;
    send_event(framed, req_id, &ev_profile).await?;
    Ok(vec![ev_started, ev_profile])
}

async fn stream_rpc_events<Fut, T>(
    fut: Fut,
    mut rx: tokio::sync::mpsc::Receiver<AgentEvent>,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
) -> Result<T, CoreError>
where
    Fut: std::future::Future<Output = Result<T, CoreError>>,
{
    tokio::pin!(fut);
    loop {
        tokio::select! {
            biased;
            maybe_ev = rx.recv() => {
                if let Some(ev) = maybe_ev {
                    send_event(framed, req_id, &ev).await?;
                }
            }
            res = &mut fut => {
                while let Ok(ev) = rx.try_recv() {
                    send_event(framed, req_id, &ev).await?;
                }
                return res;
            }
        }
    }
}

async fn finish_rpc_session(
    rt: &DaemonRuntime,
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    session_id: &str,
    mut log_events: Vec<AgentEvent>,
    payload: RpcPayload,
) -> Result<(), CoreError> {
    let ev_done = AgentEvent::SessionFinished {
        session_id: session_id.to_string(),
    };
    send_event(framed, req_id, &ev_done).await?;
    log_events.push(ev_done);
    rt.store.append_events(session_id, &log_events)?;

    send_frame(
        framed,
        &RpcResponse::Result {
            id: req_id.to_string(),
            payload,
        },
    )
    .await
}

fn compose_prompt(ask: &AskRequest) -> String {
    match ask.stdin_context.as_deref() {
        Some(ctx) if !ctx.trim().is_empty() => {
            format!("{}\n\n```text\n{}\n```", ask.prompt.trim(), ctx.trim_end())
        }
        _ => ask.prompt.trim().to_string(),
    }
}

fn derive_title(prompt: &str) -> String {
    let first_line = prompt.lines().next().unwrap_or("Untitled session").trim();
    let mut out = String::new();
    for ch in first_line.chars().take(72) {
        out.push(ch);
    }
    if out.is_empty() {
        "Untitled session".to_string()
    } else {
        out
    }
}

async fn send_event(
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    event: &AgentEvent,
) -> Result<(), CoreError> {
    send_frame(
        framed,
        &RpcResponse::Event {
            id: req_id.to_string(),
            event: event.clone(),
        },
    )
    .await
}

async fn send_error(
    framed: &mut Framed<UnixStream, LinesCodec>,
    req_id: &str,
    err: &CoreError,
) -> Result<(), CoreError> {
    send_frame(
        framed,
        &RpcResponse::Error {
            id: req_id.to_string(),
            code: err.code().to_string(),
            message: err.to_string(),
        },
    )
    .await
}

async fn send_frame(
    framed: &mut Framed<UnixStream, LinesCodec>,
    resp: &RpcResponse,
) -> Result<(), CoreError> {
    let line = serde_json::to_string(resp)?;
    framed
        .send(line)
        .await
        .map_err(|e| CoreError::Io(std::io::Error::other(e.to_string())))
}

/// Measure current process resident set size (MiB) portably.
#[must_use]
pub fn current_process_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = fs::read_to_string("/proc/self/statm")
            && let Some(rss_pages_str) = statm.split_whitespace().nth(1)
            && let Ok(rss_pages) = rss_pages_str.parse::<u64>()
        {
            return (rss_pages * 4096) as f64 / (1024.0 * 1024.0);
        }
    }

    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    let Ok(mut sys) = System::new() else {
        return 0.0;
    };
    let pid = Pid::from_u32(std::process::id());
    sys.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        false,
        ProcessRefreshKind::nothing(),
    );
    sys.process(pid)
        .map_or(0.0, |p| p.memory() as f64 / (1024.0 * 1024.0))
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::inference::MockProvider;

    #[tokio::test]
    async fn uds_daemon_handles_ping_doctor_sync_client_and_streaming_ask()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let sock_path = dir.path().join("wisp.sock");
        let sessions_dir = dir.path().join("sessions");

        let cfg = WispConfig {
            socket_path: sock_path.clone(),
            db_path: sessions_dir.clone(),
            warmup_mode: WarmupMode::Off,
            lua_enabled: false,
            ..Default::default()
        };

        let provider = Arc::new(MockProvider::sample(vec![
            "fix: ".to_string(),
            "handle error".to_string(),
        ]));
        let store = EventStore::open(&sessions_dir)?;
        let runtime = Arc::new(DaemonRuntime::new(
            cfg,
            provider.clone(),
            store.clone(),
            sock_path.clone(),
        ));
        let listener = bind_unix_socket(&sock_path).await?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let server_task = tokio::spawn(serve_until_shutdown(listener, runtime, shutdown_rx));

        // 1. Synchronous Ping (zero Tokio client path)
        let sock_for_sync = sock_path.clone();
        let sync_pong = tokio::task::spawn_blocking(move || -> Result<RpcPayload, CoreError> {
            let std_stream = StdUnixStream::connect(&sock_for_sync)?;
            call_unix_stream_sync(std_stream, &RpcRequest::new("1", RpcMethod::Ping), |_| {
                Ok(())
            })
        })
        .await??;
        match sync_pong {
            RpcPayload::Pong(status) => {
                assert_eq!(status.protocol_version, PROTOCOL_VERSION);
                assert!(status.host.physical_cores >= 1);
            }
            other => return Err(format!("unexpected ping payload: {other:?}").into()),
        }

        // 2. Doctor
        let stream = UnixStream::connect(&sock_path).await?;
        let doc =
            call_unix_stream(stream, &RpcRequest::new("2", RpcMethod::Doctor), |_| Ok(())).await?;
        match doc {
            RpcPayload::Doctor(report) => {
                assert!(report.backend_reachable);
                assert_eq!(report.models.len(), 2);
            }
            other => return Err(format!("unexpected doctor payload: {other:?}").into()),
        }

        // 3. Streaming Ask + Plain-Text Transcript Persistence
        let stream = UnixStream::connect(&sock_path).await?;
        let mut streamed_text = String::new();
        let ask_res = call_unix_stream(
            stream,
            &RpcRequest::new(
                "3",
                RpcMethod::Ask(AskRequest {
                    prompt: "summarize diff".to_string(),
                    stdin_context: Some("+let x = 1;".to_string()),
                    tier: ModelTier::Fast,
                    model_override: None,
                    cwd: "/tmp/repo".to_string(),
                }),
            ),
            |ev| {
                if let AgentEvent::TokenDelta { text, .. } = ev {
                    streamed_text.push_str(&text);
                }
                Ok(())
            },
        )
        .await?;

        assert_eq!(streamed_text, "fix: handle error");
        let session_id = match ask_res {
            RpcPayload::AskDone { session_id, stats } => {
                assert!(stats.is_some());
                session_id
            }
            other => return Err(format!("unexpected ask payload: {other:?}").into()),
        };

        let lines = store.load_session_lines(&session_id)?;
        assert!(lines.len() >= 6);
        assert!(lines.iter().any(|l| l.contains("fix: handle error")));

        let _ = shutdown_tx.send(true);
        server_task.await??;
        assert!(!sock_path.exists());
        Ok(())
    }

    #[tokio::test]
    async fn reload_lua_and_conf_updates_provider_urls() -> Result<(), Box<dyn std::error::Error>> {
        let has_lua = std::env::var_os("PATH")
            .map(|p| {
                std::env::split_paths(&p)
                    .any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
            })
            .unwrap_or(false);
        if !has_lua {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(&init_lua, "")?;

        let cfg = WispConfig {
            socket_path: dir.path().join("wisp.sock"),
            db_path: dir.path().join("sessions"),
            warmup_mode: WarmupMode::Off,
            backend: wisp_proto::BackendKind::LlamaCpp,
            llamacpp_url: "http://127.0.0.1:8080".to_string(),
            lua_init_path: Some(init_lua.clone()),
            ..Default::default()
        };
        let initial_provider = build_provider(&cfg)?;
        let store = EventStore::open(&cfg.db_path)?;
        let runtime = Arc::new(DaemonRuntime::new(
            cfg.clone(),
            initial_provider,
            store,
            cfg.socket_path.clone(),
        ));

        assert_eq!(
            runtime.primary_provider().await.kind(),
            wisp_proto::BackendKind::LlamaCpp
        );
        assert_eq!(
            runtime.primary_provider().await.base_url(),
            "http://127.0.0.1:8080"
        );
        assert!(runtime.sidecar_provider().await.is_none());

        fs::write(
            &init_lua,
            r#"
wisp.setup({
  backend = "ollama",
  ollama_url = "http://127.0.0.1:11435",
  fast_llama = { port = 18082 },
})
"#,
        )?;

        let _ = runtime.reload_lua_and_conf().await?;
        assert_eq!(
            runtime.primary_provider().await.kind(),
            wisp_proto::BackendKind::Ollama
        );
        assert_eq!(
            runtime.primary_provider().await.base_url(),
            "http://127.0.0.1:11435"
        );
        let sidecar = runtime
            .sidecar_provider()
            .await
            .ok_or("expected fast sidecar provider after reload")?;
        assert_eq!(sidecar.base_url(), "http://127.0.0.1:18082");
        Ok(())
    }
}
