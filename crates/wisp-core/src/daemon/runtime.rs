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

use crate::build_provider;
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::prefix::DEFAULT_AGENT_SYSTEM_PROMPT;
use crate::error::CoreError;
use crate::inference::llamacpp::{ManagedServer, backend_healthy, start_managed_server};
use crate::inference::{ChatMessage, ChatRequest, InferenceProvider, pre_serialize_tools};
use crate::lua_bridge::{apply_lua_state, build_lua_runtime_config};
use crate::routing::InferenceGates;
use crate::store::EventStore;
use crate::sysprobe::{compute_adaptive_profile, probe_host_for_config, resolve_harness_cpus};
use crate::tools::tool_schemas;

/// Maximum concurrent client socket connections accepted by `wispd`.
pub(super) const MAX_CONCURRENT_CONNECTIONS: usize = 32;

/// TTL for cached backend model metadata before re-querying `/v1/models` + `/props`.
const MODEL_CACHE_TTL: Duration = Duration::from_secs(30);

#[derive(Debug, Default)]
pub(super) struct ModelCache {
    fetched_at: Option<Instant>,
    models: Vec<ModelProfile>,
}

type WorkspaceWorkerCache = HashMap<PathBuf, (Option<SystemTime>, Arc<LuaWorker>)>;

/// Shared daemon state handling RPC connections, warm-up, watchdog, and cached workers.
pub struct DaemonRuntime {
    pub(super) config: RwLock<WispConfig>,
    provider: RwLock<Arc<dyn InferenceProvider>>,
    pub(super) child_manager: Arc<ChildLifecycleManager>,
    pub(super) lua_worker: Arc<LuaWorker>,
    workspace_workers: Mutex<WorkspaceWorkerCache>,
    model_cache: Mutex<ModelCache>,
    pub(super) store: EventStore,
    started_at: Instant,
    pub(super) socket_path: PathBuf,
    pub(super) conn_semaphore: Arc<Semaphore>,
    /// Daemon-wide inference permits (main cores, side core).
    pub(super) gates: InferenceGates,
    pub(super) active_model: Mutex<Option<String>>,
    managed_primary: Mutex<Option<ManagedServer>>,
    managed_advisor: Mutex<Option<ManagedServer>>,
    /// Signalled by the `Shutdown` RPC to stop `serve_until_shutdown`.
    pub(super) shutdown_signal: tokio::sync::Notify,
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
        let host = probe_host_for_config(&config);
        let harness_cpus = resolve_harness_cpus(&host, &config);
        let lua_cfg = build_lua_runtime_config(&config, None, &harness_cpus, true);
        let lua_worker = Arc::new(LuaWorker::new(lua_cfg));
        Self {
            config: RwLock::new(config),
            provider: RwLock::new(provider),
            child_manager: Arc::new(ChildLifecycleManager::new()),
            lua_worker,
            workspace_workers: Mutex::new(HashMap::new()),
            model_cache: Mutex::new(ModelCache::default()),
            store,
            started_at: Instant::now(),
            socket_path,
            conn_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNECTIONS)),
            gates: InferenceGates::default(),
            active_model: Mutex::new(None),
            managed_primary: Mutex::new(None),
            managed_advisor: Mutex::new(None),
            shutdown_signal: tokio::sync::Notify::new(),
        }
    }

    /// Snapshot the currently active primary inference provider.
    pub async fn primary_provider(&self) -> Arc<dyn InferenceProvider> {
        Arc::clone(&*self.provider.read().await)
    }

    /// Rebuild the main provider when its endpoint changes.
    pub async fn rebuild_providers_if_changed(
        &self,
        prev: &WispConfig,
        next: &WispConfig,
    ) -> Result<(), CoreError> {
        if prev.backend != next.backend {
            let fresh = build_provider(next)?;
            *self.provider.write().await = fresh;
        }
        Ok(())
    }

    /// On-demand role servers shared by every run.
    #[must_use]
    pub fn child_manager(&self) -> &Arc<ChildLifecycleManager> {
        &self.child_manager
    }

    /// Load or hot-reload Lua scripts and environment configuration, clearing caches and updating providers.
    pub async fn reload_lua(&self) -> Result<(usize, usize, Vec<String>), CoreError> {
        let prev = self.config.read().await.clone();
        let mut next = WispConfig::from_env();
        let defaults = WispConfig::default();
        if prev.sandbox.init_path.is_some() && next.sandbox.init_path.is_none() {
            next.sandbox.init_path = prev.sandbox.init_path.clone();
        }
        if next.socket_path == defaults.socket_path && prev.socket_path != defaults.socket_path {
            next.socket_path = prev.socket_path.clone();
        }
        if next.db_path == defaults.db_path && prev.db_path != defaults.db_path {
            next.db_path = prev.db_path.clone();
        }

        *self.model_cache.lock().await = ModelCache::default();
        self.workspace_workers.lock().await.clear();

        let state = self
            .lua_worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        apply_lua_state(&mut next, &state)?;
        let hooks = state.hook_count;
        let tools = state.tools.len();
        let harnesses = state.harnesses.into_iter().map(|h| h.name).collect();

        self.rebuild_providers_if_changed(&prev, &next).await?;
        let backend_launch_changed = prev.backend.llama != next.backend.llama
            || prev.backend.exec != next.backend.exec
            || prev
                .advisor
                .as_ref()
                .map(|a| (&a.backend.llama, &a.backend.exec))
                != next
                    .advisor
                    .as_ref()
                    .map(|a| (&a.backend.llama, &a.backend.exec));
        let roles_changed = prev.roles != next.roles;
        *self.config.write().await = next;
        if roles_changed {
            let _ = self
                .child_manager
                .release_child(None, "config_reloaded")
                .await;
        }
        if backend_launch_changed {
            self.stop_managed_primary().await;
            self.ensure_primary_backend_started().await;
        }
        Ok((hooks, tools, harnesses))
    }

    async fn stop_managed_primary(&self) {
        for slot in [&self.managed_primary, &self.managed_advisor] {
            let mut guard = slot.lock().await;
            if let Some(existing) = guard.take() {
                let _ = tokio::time::timeout(Duration::from_secs(3), existing.stop()).await;
            }
        }
    }

    pub(super) async fn discover_models_cached(
        &self,
        force_refresh: bool,
    ) -> Result<Vec<ModelProfile>, CoreError> {
        if !force_refresh {
            let guard = self.model_cache.lock().await;
            if let Some(ts) = guard.fetched_at
                && ts.elapsed() < MODEL_CACHE_TTL
                && !guard.models.is_empty()
            {
                return Ok(guard.models.clone());
            }
        }

        let models = self.primary_provider().await.discover_models().await?;
        let mut guard = self.model_cache.lock().await;
        guard.fetched_at = Some(Instant::now());
        guard.models = models.clone();
        Ok(models)
    }

    pub(super) async fn resolve_lua_worker_for_cwd(
        &self,
        cwd: &Path,
        cfg: &mut WispConfig,
        harness_cpus: &[usize],
    ) -> Result<Arc<LuaWorker>, CoreError> {
        let ws_init = cwd.join(".wisp").join("init.lua");
        if !ws_init.is_file() {
            let (state, _) = self
                .lua_worker
                .reload_if_changed_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                .await?;
            apply_lua_state(cfg, &state)?;
            return Ok(Arc::clone(&self.lua_worker));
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
                apply_lua_state(cfg, &state)?;
                return Ok(Arc::clone(cached));
            }
        }

        let lua_cfg = build_lua_runtime_config(cfg, Some(cwd), harness_cpus, true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        apply_lua_state(cfg, &state)?;

        let mut cache = self.workspace_workers.lock().await;
        cache.insert(cwd.to_path_buf(), (mtime, Arc::clone(&worker)));
        Ok(worker)
    }

    /// Gather live hardware capabilities, backend models, and computed adaptive profile.
    pub async fn build_doctor_report(&self) -> DoctorReport {
        let cfg = self.config.read().await.clone();
        let host = probe_host_for_config(&cfg);
        let (backend_reachable, backend_error, models) =
            match self.discover_models_cached(true).await {
                Ok(list) => (true, None, list),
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

    /// Build a live status snapshot for `wisp status`.
    pub async fn build_status(&self) -> DaemonStatus {
        let cfg = self.config.read().await.clone();
        let host = probe_host_for_config(&cfg);
        let models = self.discover_models_cached(false).await.unwrap_or_default();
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
        if cfg.models.warmup == WarmupMode::Off {
            return;
        }
        let Ok(models) = self.discover_models_cached(true).await else {
            return;
        };
        let host = probe_host_for_config(&cfg);
        let profile = compute_adaptive_profile(&host, &models, &cfg, None);
        let Some(model) = profile.selected_model.clone() else {
            return;
        };

        let (messages, tools_vec) = match cfg.models.warmup {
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

        let Ok(_permit) = self.gates.main.acquire().await else {
            return;
        };
        let req = ChatRequest {
            model,
            messages: Arc::from(messages),
            num_ctx: profile.max_num_ctx,
            num_thread: profile.inference_threads,
            keep_alive: None,
            id_slot: Some(cfg.models.primary_slot),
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
            tracing::info!(mode = %cfg.models.warmup, slot = cfg.models.primary_slot, "background warm-up completed");
        }
    }

    /// Spawn managed model servers (`roles.main`, and a local `roles.advisor`) whose
    /// `preload` / `exec.auto_start` is set and that are not already reachable.
    pub async fn ensure_primary_backend_started(&self) {
        let cfg = self.config.read().await.clone();
        Self::ensure_server_started(&cfg, &cfg.backend, &self.managed_primary).await;
        if let Some(adv) = cfg.advisor.as_ref()
            && cfg.role_keys.main.as_deref() != Some(adv.model_key.as_str())
        {
            Self::ensure_server_started(&cfg, &adv.backend, &self.managed_advisor).await;
        }
    }

    async fn ensure_server_started(
        cfg: &WispConfig,
        backend: &crate::config::BackendConfig,
        slot: &Mutex<Option<ManagedServer>>,
    ) {
        let should_auto = backend.exec.auto_start
            || (backend.kind == BackendKind::LlamaCpp && backend.llama.auto_start);
        if !should_auto || !backend.is_wisp_managed() || backend_healthy(backend).await {
            return;
        }
        let mut guard = slot.lock().await;
        if guard.as_mut().is_some_and(ManagedServer::is_running) {
            return;
        }
        match start_managed_server(cfg, backend).await {
            Ok(server) => {
                tracing::info!(endpoint = %backend.effective_url(), "auto-started model server ready");
                *guard = Some(server);
            }
            Err(err) => tracing::warn!(error = %err, "cannot auto-start model server"),
        }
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
