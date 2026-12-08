//! Shared daemon state (`DaemonRuntime`), caching, warmup, and managed primary backend lifecycle.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use tokio::sync::{Mutex, RwLock, Semaphore};
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    BackendKind, DaemonStatus, DoctorReport, ModelProfile, PROTOCOL_VERSION, ReasoningEffort,
    SamplingParams, WarmupMode,
};

use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::prefix::DEFAULT_AGENT_SYSTEM_PROMPT;
use crate::error::CoreError;
use crate::inference::llamacpp::resolve_llama_launch_spec;
use crate::inference::local_http::LocalHttpClient;
use crate::inference::{ChatMessage, ChatRequest, InferenceProvider, pre_serialize_tools};
use crate::lua_bridge::{apply_lua_state, build_lua_runtime_config};
use crate::store::EventStore;
use crate::sysprobe::{compute_adaptive_profile, probe_host_for_config, resolve_harness_cpus};
use crate::tools::tool_schemas;
use crate::{build_fast_provider, build_provider};

/// Maximum concurrent client socket connections accepted by `wispd`.
pub(super) const MAX_CONCURRENT_CONNECTIONS: usize = 32;

/// TTL for cached backend model metadata before re-querying `/v1/models` + `/props`.
const MODEL_CACHE_TTL: Duration = Duration::from_secs(30);

#[derive(Debug, Default)]
pub(super) struct ModelCache {
    fetched_at: Option<Instant>,
    models: Vec<ModelProfile>,
    fast_model: Option<String>,
}

type WorkspaceWorkerCache = HashMap<PathBuf, (Option<SystemTime>, Arc<LuaWorker>)>;

pub(super) struct ManagedPrimaryServer {
    child: tokio::process::Child,
}

impl Drop for ManagedPrimaryServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Shared daemon state handling RPC connections, warm-up, watchdog, and cached workers.
pub struct DaemonRuntime {
    pub(super) config: RwLock<WispConfig>,
    provider: RwLock<Arc<dyn InferenceProvider>>,
    fast_provider: RwLock<Option<Arc<dyn InferenceProvider>>>,
    pub(super) child_manager: Arc<ChildLifecycleManager>,
    pub(super) lua_worker: Option<Arc<LuaWorker>>,
    workspace_workers: Mutex<WorkspaceWorkerCache>,
    model_cache: Mutex<ModelCache>,
    pub(super) store: EventStore,
    started_at: Instant,
    pub(super) socket_path: PathBuf,
    pub(super) conn_semaphore: Arc<Semaphore>,
    pub(super) inference_semaphore: Arc<Semaphore>,
    pub(super) fast_semaphore: Arc<Semaphore>,
    pub(super) active_model: Mutex<Option<String>>,
    managed_primary: Mutex<Option<ManagedPrimaryServer>>,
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

    pub(super) async fn discover_models_cached(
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

    pub(super) async fn resolve_lua_worker_for_cwd(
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
        let health_path =
            if cfg.backend == BackendKind::Ollama && cfg.backend_exec.health_path == "/health" {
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

        if cfg.backend_exec.cmd.is_none()
            && !(cfg.backend == BackendKind::LlamaCpp && cfg.llama.model.is_some())
        {
            return;
        }

        let spec = match resolve_llama_launch_spec(&cfg, false, None) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(error = %err, "cannot auto-start primary backend");
                return;
            }
        };

        let mut cmd = tokio::process::Command::new(&spec.program);
        cmd.args(&spec.args)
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
                tracing::warn!(program = %spec.program, error = %err, "failed spawning primary backend");
                return;
            }
        };

        let deadline =
            Instant::now() + Duration::from_secs(cfg.backend_exec.ready_timeout_secs.clamp(1, 120));
        if let Ok(http) = LocalHttpClient::new(&endpoint, Duration::from_secs(2)) {
            while Instant::now() < deadline {
                if let Ok(Some(status)) = child.try_wait() {
                    tracing::warn!(program = %spec.program, %status, "auto-started backend exited early");
                    return;
                }
                if http
                    .get_bytes(&health_path, Duration::from_secs(2))
                    .await
                    .is_ok()
                {
                    tracing::info!(program = %spec.program, %endpoint, "auto-started primary backend ready");
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
        *guard = Some(ManagedPrimaryServer { child });
    }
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
