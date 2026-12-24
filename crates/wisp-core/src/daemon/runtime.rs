//! Shared daemon state (`DaemonRuntime`), caching, warmup, and managed primary backend lifecycle.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use tokio::sync::{Mutex, RwLock, Semaphore};
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{
    BackendKind, DaemonStatus, DoctorReport, ModelPlacement, ModelProfile, PROTOCOL_VERSION,
};

use crate::build_provider;
use crate::child_manager::{ASSISTANT_CHILD_ID, ChildLifecycleManager};
use crate::config::WispConfig;
use crate::error::CoreError;
use crate::gates::InferenceGates;
use crate::inference::InferenceProvider;
use crate::inference::llamacpp::{
    ManagedServer, backend_healthy, describe_placement, mlock_limit_warning, server_log_path_for,
    start_managed_server,
};
use crate::lua_bridge::{LuaServerTuner, apply_lua_state, build_lua_runtime_config};
use crate::store::EventStore;
use crate::sysprobe::{compute_adaptive_profile, probe_host_for_config};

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
    /// `on_server_start` for the servers started here and by `child_manager`.
    server_tuner: Arc<LuaServerTuner>,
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
    managed_assistant: Mutex<Option<ManagedServer>>,
    /// Preloaded servers of models used by custom roles, by `models` key.
    managed_roles: Mutex<HashMap<String, Mutex<Option<ManagedServer>>>>,
    /// `models` key loaded for `main` / `assistant` when a client switched it (absent = config).
    role_models: Mutex<HashMap<String, String>>,
    /// Runs hold it shared; swapping a role's server takes it exclusively, so a swap waits for
    /// in-flight runs instead of stopping a server under them.
    swap_lock: RwLock<()>,
    /// Milliseconds since `started_at` of the last run or ask (and of the last check that found one in flight).
    last_activity_ms: std::sync::atomic::AtomicU64,
    /// Managed servers were stopped for being idle; the next request starts them again.
    idle_unloaded: std::sync::atomic::AtomicBool,
    /// What main's KV slot holds (warm-up and eviction tracking).
    pub(super) warm: super::warm::WarmTracker,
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
        let lua_cfg = build_lua_runtime_config(&config, None, true);
        let lua_worker = Arc::new(LuaWorker::new(lua_cfg));
        let server_tuner = Arc::new(LuaServerTuner::new(&config));
        Self {
            config: RwLock::new(config),
            provider: RwLock::new(provider),
            child_manager: Arc::new(
                ChildLifecycleManager::new().with_tuner(Arc::clone(&server_tuner) as _),
            ),
            server_tuner,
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
            managed_assistant: Mutex::new(None),
            managed_roles: Mutex::new(HashMap::new()),
            role_models: Mutex::new(HashMap::new()),
            swap_lock: RwLock::new(()),
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            idle_unloaded: std::sync::atomic::AtomicBool::new(false),
            shutdown_signal: tokio::sync::Notify::new(),
            warm: super::warm::WarmTracker::default(),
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
            self.warm.lost("main backend changed");
        }
        Ok(())
    }

    /// On-demand role servers shared by every run.
    #[must_use]
    pub fn child_manager(&self) -> &Arc<ChildLifecycleManager> {
        &self.child_manager
    }

    /// Reload everything when `init.lua` (or a module next to it) changed on disk, so a run never
    /// mixes new settings with connections built from the old ones.
    ///
    /// # Errors
    /// Returns [`CoreError`] when the changed config is broken.
    pub(super) async fn reload_if_config_changed(&self) -> Result<(), CoreError> {
        let changed = self
            .lua_worker
            .reload_if_changed_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?
            .1;
        if changed {
            tracing::info!("init.lua changed; reloading");
            self.reload_lua().await?;
        }
        Ok(())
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
                .assistant
                .as_ref()
                .map(|a| (&a.backend.llama, &a.backend.exec))
                != next
                    .assistant
                    .as_ref()
                    .map(|a| (&a.backend.llama, &a.backend.exec))
            || prev.model_endpoints != next.model_endpoints;
        let roles_changed = prev.roles != next.roles;
        *self.config.write().await = next;
        if roles_changed {
            let _ = self
                .child_manager
                .release_child(None, "config_reloaded")
                .await;
        }
        if backend_launch_changed {
            // Wait for in-flight runs instead of stopping a server under them.
            let _exclusive = self.swap_lock.write().await;
            self.stop_managed_primary().await;
            self.warm.lost("config reload restarted the servers");
            self.ensure_primary_backend_started().await;
        }
        Ok((hooks, tools, harnesses))
    }

    /// Make sure each switchable role (`main`, `assistant`) runs on the wanted `models` key.
    ///
    /// When a role's model differs, its previous server is stopped first (unless another role
    /// still uses that model) and the new one started, so one model per role is loaded. The
    /// returned guard is held for the whole run: a later swap waits until the run finishes.
    ///
    /// # Errors
    /// Returns an error when the new model is unknown or its server cannot start.
    pub(super) async fn ensure_role_models(
        &self,
        cfg: &WispConfig,
        want: &[(&str, String)],
    ) -> Result<(tokio::sync::RwLockReadGuard<'_, ()>, Vec<RoleSwitch>), CoreError> {
        self.touch();
        self.resume_after_idle(cfg).await?;
        if self.pending_switches(cfg, want).await.is_empty() {
            let read = self.swap_lock.read().await;
            self.start_main_on_demand(cfg).await?;
            return Ok((read, Vec::new()));
        }
        let write = self.swap_lock.write().await;
        // Recheck: another client may have swapped while this one waited.
        let mut done = Vec::new();
        for switch in self.pending_switches(cfg, want).await {
            self.swap_role_server(cfg, want, &switch).await?;
            let mut current = self.role_models.lock().await;
            if cfg.role_model_key(&switch.role) == Some(switch.to.as_str()) {
                current.remove(&switch.role);
            } else {
                current.insert(switch.role.clone(), switch.to.clone());
            }
            done.push(switch);
        }
        Ok((write.downgrade(), done))
    }

    /// Start main's wisp-run server on first use when it is not preloaded (or has exited).
    /// Uses the model a client switched main to, if any, else the config's `roles.main`.
    async fn start_main_on_demand(&self, cfg: &WispConfig) -> Result<(), CoreError> {
        let mut guard = self.managed_primary.lock().await;
        if guard.as_mut().is_some_and(ManagedServer::is_running) {
            return Ok(());
        }
        let switched = self.role_models.lock().await.get("main").cloned();
        let backend = switched
            .as_deref()
            .and_then(|key| cfg.model_endpoints.get(key))
            .unwrap_or(&cfg.backend);
        if !backend.is_wisp_managed() || backend_healthy(backend).await {
            return Ok(());
        }
        tracing::info!(endpoint = %backend.effective_url(), "starting main model on demand");
        *guard = Some(start_managed_server(cfg, backend, Some(&*self.server_tuner)).await?);
        Ok(())
    }

    pub(super) async fn pending_switches(
        &self,
        cfg: &WispConfig,
        want: &[(&str, String)],
    ) -> Vec<RoleSwitch> {
        let current = self.role_models.lock().await;
        want.iter()
            .filter_map(|(role, key)| {
                let now = current
                    .get(*role)
                    .map(String::as_str)
                    .or_else(|| cfg.role_model_key(role))
                    .unwrap_or_default();
                (now != key).then(|| RoleSwitch {
                    role: (*role).to_string(),
                    from: now.to_string(),
                    to: key.clone(),
                })
            })
            .collect()
    }

    async fn swap_role_server(
        &self,
        cfg: &WispConfig,
        want: &[(&str, String)],
        switch: &RoleSwitch,
    ) -> Result<(), CoreError> {
        let slot = if switch.role == "main" {
            &self.managed_primary
        } else {
            // Runs are excluded here, so a server kept from earlier calls is free to go.
            self.child_manager
                .release_child(Some(ASSISTANT_CHILD_ID), "model_switched")
                .await;
            &self.managed_assistant
        };
        let from = switch.from.as_str();
        let still_used = cfg
            .roles
            .custom
            .values()
            .any(|r| r.model_key.as_deref() == Some(from))
            || want.iter().any(|(r, k)| *r != switch.role && k == from);
        let previous = slot.lock().await.take();
        if let Some(server) = previous {
            if still_used {
                // Keep it running for the other role; it just leaves this role's slot.
                self.managed_roles
                    .lock()
                    .await
                    .insert(from.to_string(), Mutex::new(Some(server)));
            } else {
                tracing::info!(role = %switch.role, model = %from, "unloading previous model");
                let _ = tokio::time::timeout(Duration::from_secs(5), server.stop()).await;
            }
        }
        let ep = cfg
            .model_endpoints
            .get(&switch.to)
            .ok_or_else(|| CoreError::Config(format!("unknown model `{}`", switch.to)))?;
        if ep.is_wisp_managed() && !backend_healthy(ep).await {
            tracing::info!(role = %switch.role, model = %switch.to, "loading model");
            let server = start_managed_server(cfg, ep, Some(&*self.server_tuner)).await?;
            *slot.lock().await = Some(server);
        }
        Ok(())
    }

    async fn stop_managed_primary(&self) {
        self.role_models.lock().await.clear();
        self.stop_managed_servers().await;
    }

    /// Stop every managed model server, keeping which model each switchable role was set to.
    async fn stop_managed_servers(&self) {
        let roles: Vec<Mutex<Option<ManagedServer>>> = self
            .managed_roles
            .lock()
            .await
            .drain()
            .map(|(_, s)| s)
            .collect();
        for slot in roles
            .iter()
            .chain([&self.managed_primary, &self.managed_assistant])
        {
            let mut guard = slot.lock().await;
            if let Some(existing) = guard.take() {
                let _ = tokio::time::timeout(Duration::from_secs(3), existing.stop()).await;
            }
        }
    }

    fn touch(&self) {
        let ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_activity_ms
            .store(ms, std::sync::atomic::Ordering::Relaxed);
    }

    /// Stop the managed model servers once nothing has run for `machine.idle_unload_secs`.
    ///
    /// Called by the watchdog. A run holds `swap_lock` shared for its whole length, so a held
    /// lock means work is in flight: that refreshes the idle clock instead of unloading.
    pub(super) async fn unload_if_idle(&self) {
        use std::sync::atomic::Ordering;
        let secs = self.config.read().await.resources.idle_unload_secs;
        if secs == 0 || self.idle_unloaded.load(Ordering::Acquire) {
            return;
        }
        let Ok(_exclusive) = self.swap_lock.try_write() else {
            self.touch();
            return;
        };
        let last = Duration::from_millis(self.last_activity_ms.load(Ordering::Relaxed));
        if self.started_at.elapsed().saturating_sub(last) < Duration::from_secs(secs) {
            return;
        }
        tracing::info!(idle_secs = secs, "idle: stopping model servers to free RAM");
        self.child_manager.release_child(None, "idle_unload").await;
        self.stop_managed_servers().await;
        self.idle_unloaded.store(true, Ordering::Release);
        self.warm.lost("idle unload");
    }

    /// Start the servers again after an idle unload, honouring models a client switched to.
    async fn resume_after_idle(&self, cfg: &WispConfig) -> Result<(), CoreError> {
        use std::sync::atomic::Ordering;
        if !self.idle_unloaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let _exclusive = self.swap_lock.write().await;
        if !self.idle_unloaded.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        tracing::info!("loading model servers after idle unload");
        let switched = self.role_models.lock().await.clone();
        let assistant_wanted = cfg.assistant.as_ref().is_some_and(|a| a.after.is_none());
        for (role, slot) in [
            ("main", &self.managed_primary),
            ("assistant", &self.managed_assistant),
        ] {
            if let Some(key) = switched.get(role) {
                let ep = cfg
                    .model_endpoints
                    .get(key)
                    .ok_or_else(|| CoreError::Config(format!("unknown model `{key}`")))?;
                if ep.is_wisp_managed() && !backend_healthy(ep).await {
                    *slot.lock().await =
                        Some(start_managed_server(cfg, ep, Some(&*self.server_tuner)).await?);
                }
            } else if role == "main" {
                self.ensure_server_started(cfg, &cfg.backend, slot).await;
            } else if let (true, Some(adv)) = (assistant_wanted, cfg.assistant.as_ref()) {
                self.ensure_server_started(cfg, &adv.backend, slot).await;
            }
        }
        Ok(())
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

        let lua_cfg = build_lua_runtime_config(cfg, Some(cwd), true);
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
        // This runs `llama-server --list-devices`.
        let asked = cfg.clone();
        let (placements, ram_warnings) = tokio::task::spawn_blocking(move || placements(&asked))
            .await
            .unwrap_or_else(|e| {
                tracing::warn!("cannot tell where the models run: {e}");
                Default::default()
            });
        DoctorReport {
            placements,
            host,
            backend: provider.kind(),
            backend_url: provider.base_url().to_string(),
            backend_reachable,
            backend_error,
            models,
            profile,
            kv_prefix: Some(self.warm.status()),
            server_log: wisp_managed(&cfg.backend)
                .then(|| server_log_path_for(&cfg.backend).display().to_string()),
            warnings: mlock_limit_warning(
                &cfg.backend,
                crate::sysprobe::probe_memlock_soft_bytes(),
            )
            .into_iter()
            .chain(ram_warnings)
            .chain(crate::tools::sandbox_warning(&cfg.tools.shell))
            .collect(),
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
            kv_prefix: Some(self.warm.status()),
        }
    }

    /// Spawn managed model servers whose `preload` / `exec.auto_start` is set and that are not
    /// already reachable: `roles.main`, a local `roles.assistant` without `after`, and the models
    /// of custom roles (e.g. a side model another machine uses). Models no role uses never start.
    pub async fn ensure_primary_backend_started(&self) {
        let cfg = self.config.read().await.clone();
        self.ensure_server_started(&cfg, &cfg.backend, &self.managed_primary)
            .await;
        let assistant_key = cfg.assistant.as_ref().map(|a| a.model_key.as_str());
        if let Some(adv) = cfg.assistant.as_ref()
            && cfg.role_keys.main.as_deref() != assistant_key
            // With `after` set, the assistant's server starts per consultation instead.
            && adv.after.is_none()
        {
            self.ensure_server_started(&cfg, &adv.backend, &self.managed_assistant)
                .await;
        }

        let mut started = std::collections::BTreeSet::new();
        let mut slots = self.managed_roles.lock().await;
        for role in cfg.roles.custom.values() {
            let (Some(key), Some(backend)) = (role.model_key.as_deref(), role.backend.as_ref())
            else {
                continue; // shares main's server
            };
            if Some(key) == assistant_key || !started.insert(key.to_string()) {
                continue;
            }
            let slot = slots.entry(key.to_string()).or_default();
            self.ensure_server_started(&cfg, backend, slot).await;
        }
    }

    async fn ensure_server_started(
        &self,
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
        match start_managed_server(cfg, backend, Some(&*self.server_tuner)).await {
            Ok(server) => {
                tracing::info!(endpoint = %backend.effective_url(), "auto-started model server ready");
                *guard = Some(server);
            }
            Err(err) => tracing::warn!(error = %err, "cannot auto-start model server"),
        }
    }
}

/// Where each model a role uses runs, main's first, and which need more RAM than there is. Only
/// for servers wisp starts.
fn placements(cfg: &WispConfig) -> (Vec<ModelPlacement>, Vec<String>) {
    let mut warnings = Vec::new();
    let main = (cfg.role_keys.main.as_deref(), &cfg.backend);
    let assistant = cfg
        .assistant
        .iter()
        .map(|a| (Some(a.model_key.as_str()), &a.backend));
    let roles = cfg.roles.custom.values();
    let roles = roles.filter_map(|r| Some((r.model_key.as_deref(), r.backend.as_ref()?)));
    let mut seen = std::collections::BTreeSet::new();
    let placements = std::iter::once(main)
        .chain(assistant)
        .chain(roles)
        .filter(|(_, ep)| wisp_managed(ep) && seen.insert(ep.effective_url()))
        .map(|(key, ep)| {
            let (runs_on, running, warning) = describe_placement(cfg, ep);
            warnings.extend(warning);
            ModelPlacement {
                model: key.unwrap_or("main").to_string(),
                runs_on,
                running,
            }
        })
        .collect();
    (placements, warnings)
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
    let mut sys = System::new();
    let pid = Pid::from_u32(std::process::id());
    sys.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        false,
        ProcessRefreshKind::nothing(),
    );
    sys.process(pid)
        .map_or(0.0, |p| p.memory() as f64 / (1024.0 * 1024.0))
}

/// A switchable role whose model changed for a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RoleSwitch {
    /// `main` or `assistant`.
    pub(super) role: String,
    /// `models` key it ran before (empty when none).
    pub(super) from: String,
    /// `models` key it runs now.
    pub(super) to: String,
}

/// Whether wisp itself starts `backend`'s llama-server (a `file = ...` model, no `exec.cmd`).
fn wisp_managed(backend: &crate::config::BackendConfig) -> bool {
    backend.kind == BackendKind::LlamaCpp
        && backend.exec.cmd.is_none()
        && backend.llama.model.is_some()
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;
    use wisp_proto::BackendKind;

    use super::*;
    use crate::config::BackendConfig;
    use crate::inference::MockProvider;

    fn endpoint(port: u16, name: &str) -> BackendConfig {
        let mut ep = BackendConfig::primary_default();
        ep.kind = BackendKind::Mock;
        ep.url = Some(format!("http://127.0.0.1:{port}"));
        ep.model = Some(name.to_string());
        ep
    }

    fn runtime(dir: &TempDir) -> Result<(DaemonRuntime, WispConfig), CoreError> {
        let mut cfg = WispConfig::default();
        for (port, key) in [(1, "coder-3b"), (2, "coder-14b"), (3, "tiny")] {
            cfg.model_endpoints
                .insert(key.to_string(), endpoint(port, key));
        }
        cfg.role_keys.main = Some("coder-3b".to_string());
        cfg.backend = endpoint(1, "coder-3b");
        let rt = DaemonRuntime::new(
            cfg.clone(),
            Arc::new(MockProvider::new(Vec::new(), Vec::new())),
            EventStore::open(&dir.path().join("sessions"))?,
            dir.path().join("wisp.sock"),
        );
        Ok((rt, cfg))
    }

    #[tokio::test]
    async fn idle_unload_waits_for_inflight_runs_then_flags_a_reload()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;
        let dir = TempDir::new()?;
        let (rt, mut cfg) = runtime(&dir)?;
        cfg.resources.idle_unload_secs = 1;
        *rt.config.write().await = cfg.clone();

        // Not idle long enough yet.
        rt.unload_if_idle().await;
        assert!(!rt.idle_unloaded.load(Ordering::Acquire));

        // A run in flight (shared lock) blocks the unload and restarts the idle clock.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        let (guard, _) = rt
            .ensure_role_models(&cfg, &[("main", "coder-3b".to_string())])
            .await?;
        rt.unload_if_idle().await;
        assert!(!rt.idle_unloaded.load(Ordering::Acquire));
        drop(guard);

        // Idle past the limit with nothing running: unloaded, and the next request resumes.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        rt.unload_if_idle().await;
        assert!(rt.idle_unloaded.load(Ordering::Acquire));
        let (guard, _) = rt
            .ensure_role_models(&cfg, &[("main", "coder-3b".to_string())])
            .await?;
        drop(guard);
        assert!(!rt.idle_unloaded.load(Ordering::Acquire));

        // `0` never unloads.
        cfg.resources.idle_unload_secs = 0;
        *rt.config.write().await = cfg;
        tokio::time::sleep(Duration::from_millis(1100)).await;
        rt.unload_if_idle().await;
        assert!(!rt.idle_unloaded.load(Ordering::Acquire));
        Ok(())
    }

    #[tokio::test]
    async fn switching_a_role_is_remembered_and_switching_back_clears_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, cfg) = runtime(&dir)?;

        let (guard, switches) = rt
            .ensure_role_models(&cfg, &[("main", "coder-14b".to_string())])
            .await?;
        drop(guard);
        assert_eq!(
            switches,
            [RoleSwitch {
                role: "main".to_string(),
                from: "coder-3b".to_string(),
                to: "coder-14b".to_string(),
            }]
        );

        // Same choice again: nothing to do.
        let (guard, switches) = rt
            .ensure_role_models(&cfg, &[("main", "coder-14b".to_string())])
            .await?;
        drop(guard);
        assert!(switches.is_empty());

        // A client on the config default swaps back, and the override is forgotten.
        let (guard, switches) = rt
            .ensure_role_models(&cfg, &[("main", "coder-3b".to_string())])
            .await?;
        drop(guard);
        assert_eq!(switches.len(), 1);
        assert!(rt.role_models.lock().await.is_empty());

        // An assistant that init.lua does not define can still be loaded.
        let (guard, switches) = rt
            .ensure_role_models(&cfg, &[("assistant", "tiny".to_string())])
            .await?;
        drop(guard);
        assert_eq!(switches[0].from, "");
        Ok(())
    }

    #[tokio::test]
    async fn main_is_started_on_demand_without_preload() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, mut cfg) = runtime(&dir)?;
        let mut managed = endpoint(4, "local");
        managed.exec.cmd = Some("/nonexistent/wisp-test-server".to_string());
        assert!(!managed.exec.auto_start && !managed.llama.auto_start);
        cfg.model_endpoints
            .insert("local".to_string(), managed.clone());
        cfg.backend = managed;
        cfg.role_keys.main = Some("local".to_string());

        let main = [("main", "local".to_string())];
        let Err(err) = rt.ensure_role_models(&cfg, &main).await else {
            return Err("the server was never started".into());
        };
        assert!(err.to_string().contains("cannot start"), "{err}");

        // A server that is already running is left alone.
        let child = tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()?;
        *rt.managed_primary.lock().await = Some(ManagedServer::from_child(child));
        assert!(rt.ensure_role_models(&cfg, &main).await?.1.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn a_swap_waits_for_running_sessions() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, cfg) = runtime(&dir)?;
        let rt = Arc::new(rt);
        let (running, _) = rt
            .ensure_role_models(&cfg, &[("main", "coder-3b".to_string())])
            .await?;
        let rt2 = Arc::clone(&rt);
        let cfg2 = cfg.clone();
        let swap = tokio::spawn(async move {
            rt2.ensure_role_models(&cfg2, &[("main", "tiny".to_string())])
                .await
                .map(|(_, s)| s.len())
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !swap.is_finished(),
            "swap must wait for the running session"
        );
        drop(running);
        assert_eq!(swap.await??, 1);
        Ok(())
    }
}
