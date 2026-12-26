//! Shared daemon state (`DaemonRuntime`), caching, warmup, and managed primary backend lifecycle.

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use futures_util::FutureExt;
use tokio::sync::{Mutex, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, Semaphore};
use wisp_lua::runtime::{LuaWorker, has_scripts};
use wisp_proto::{
    BackendKind, DaemonStatus, DoctorReport, ModelPlacement, ModelProfile, PROTOCOL_VERSION,
};

use super::life::Life;
use super::runs::{ActiveRuns, Notes};
use crate::build_provider;
use crate::child_manager::{ASSISTANT_CHILD_ID, ChildLifecycleManager};
use crate::config::WispConfig;
use crate::error::CoreError;
use crate::gates::InferenceGates;
use crate::inference::InferenceProvider;
use crate::inference::llamacpp::{
    ManagedServer, describe_placement, mlock_limit_warning, server_log_path_for,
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

/// Reloaded settings, ready to take effect.
#[derive(Clone)]
struct NextConfig {
    config: WispConfig,
    /// Main's provider, when its endpoint changed.
    provider: Option<Arc<dyn InferenceProvider>>,
    roles_changed: bool,
}

#[derive(Default)]
struct Reload {
    /// The scripts on disk may say something that is not in force: load them again.
    stale: bool,
    /// Loaded, but it restarts model servers that runs still use.
    postponed: Option<NextConfig>,
}

/// The settings of one request.
pub(super) struct Snapshot {
    pub(super) cfg: WispConfig,
    /// Tells whether other settings took their place since.
    pub(super) epoch: u64,
    pub(super) lua_worker: Arc<LuaWorker>,
}

/// Answer to a request for certain models.
pub(super) enum Models {
    /// Loaded, and nobody replaces them while the guard is held.
    Ready(OwnedRwLockReadGuard<()>, Vec<RoleSwitch>),
    /// The settings changed meanwhile: start over with the new ones.
    Outdated,
    /// Needs another model, which the caller did not want loaded.
    NeedsSwitch,
}

type WorkspaceWorkerCache = HashMap<PathBuf, Arc<LuaWorker>>;

/// Shared daemon state handling RPC connections, warm-up, watchdog, and cached workers.
pub struct DaemonRuntime {
    pub(super) config: RwLock<WispConfig>,
    /// Counts the changes of `config`; changed while that is locked.
    config_epoch: AtomicU64,
    /// Held while settings are loaded or looked up, so a request never gets half of a change.
    reload: Mutex<Reload>,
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
    pub(super) swap_lock: Arc<RwLock<()>>,
    /// Sessions that hold `swap_lock`.
    pub(super) runs: ActiveRuns,
    /// Milliseconds since `started_at` of the last run or ask (and of the last check that found one in flight).
    last_activity_ms: AtomicU64,
    /// Managed servers were stopped for being idle; the next request starts them again.
    idle_unloaded: AtomicBool,
    /// What main's KV slot holds (warm-up and eviction tracking).
    pub(super) warm: super::warm::WarmTracker,
    /// Requests in progress, and the end of the daemon.
    pub(super) life: Life,
    /// [`super::build_id`] when it started: the file may be another one by now.
    pub(super) build: String,
    /// Device and inode of the socket this daemon listens on.
    socket_id: OnceLock<(u64, u64)>,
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
        // The worker takes `lua.*` from its scripts at every load, so only the environment counts
        // here: what is removed from init.lua must not stay in force.
        let mut lua_base = config.clone();
        lua_base.sandbox = WispConfig::from_env().sandbox;
        lua_base.sandbox.init_path = config.sandbox.init_path.clone();
        let lua_cfg = build_lua_runtime_config(&lua_base, None);
        let lua_worker = Arc::new(LuaWorker::new(lua_cfg));
        let server_tuner = Arc::new(LuaServerTuner::new(&config));
        Self {
            config: RwLock::new(config),
            config_epoch: AtomicU64::new(0),
            reload: Mutex::new(Reload::default()),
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
            swap_lock: Arc::new(RwLock::new(())),
            runs: ActiveRuns::default(),
            last_activity_ms: AtomicU64::new(0),
            idle_unloaded: AtomicBool::new(false),
            life: Life::default(),
            build: super::build_id(),
            socket_id: OnceLock::new(),
            warm: super::warm::WarmTracker::default(),
        }
    }

    /// Snapshot the currently active primary inference provider.
    pub async fn primary_provider(&self) -> Arc<dyn InferenceProvider> {
        Arc::clone(&*self.provider.read().await)
    }

    /// On-demand role servers shared by every run.
    #[must_use]
    pub fn child_manager(&self) -> &Arc<ChildLifecycleManager> {
        &self.child_manager
    }

    fn epoch(&self) -> u64 {
        self.config_epoch.load(Ordering::Acquire)
    }

    /// The settings a request in `cwd` runs with. What changed on disk is loaded first, and what
    /// an earlier reload postponed takes effect now if nothing uses the models. `notes` tells
    /// the client when that still has to wait.
    ///
    /// # Errors
    /// Returns [`CoreError`] when the config is broken, until it is fixed.
    pub(super) async fn config_for(
        self: &Arc<Self>,
        cwd: &Path,
        notes: Option<&Notes>,
    ) -> Result<Snapshot, CoreError> {
        let mut reload = self.reload.lock().await;
        self.reload_if_changed(&mut reload).await?;
        self.apply_postponed(&mut reload).await;
        let postponed = reload.postponed.is_some();
        if let (true, Some(notes)) = (postponed, notes) {
            notes.say(self.postponed_text());
        }
        let (mut cfg, epoch) = {
            let config = self.config.read().await;
            (config.clone(), self.epoch())
        };
        let lua_worker = self
            .resolve_lua_worker_for_cwd(cwd, &mut cfg, postponed)
            .await?;
        Ok(Snapshot {
            cfg,
            epoch,
            lua_worker,
        })
    }

    /// Reload everything when `init.lua` (or a module next to it) changed on disk, so a run never
    /// mixes new settings with connections built from the old ones.
    async fn reload_if_changed(self: &Arc<Self>, reload: &mut Reload) -> Result<(), CoreError> {
        if !reload.stale {
            // Until it is known to be in force: a request may be given up at any point.
            reload.stale = true;
            let changed = self
                .lua_worker
                .reload_if_changed_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                .await?
                .1;
            if !changed {
                reload.stale = false;
                return Ok(());
            }
        }
        tracing::info!("init.lua changed; reloading");
        self.reload_now(reload).await?;
        Ok(())
    }

    /// Load or hot-reload Lua scripts and environment configuration, clearing caches and updating
    /// providers. Changed models are loaded in the background, once no run uses the old ones
    /// ([`Self::postponed_note`]). Nothing changes when the new config is broken.
    ///
    /// # Errors
    /// Returns [`CoreError`] when the config is broken.
    pub async fn reload_lua(self: &Arc<Self>) -> Result<(usize, usize, Vec<String>), CoreError> {
        let mut reload = self.reload.lock().await;
        self.reload_now(&mut reload).await
    }

    async fn reload_now(
        self: &Arc<Self>,
        reload: &mut Reload,
    ) -> Result<(usize, usize, Vec<String>), CoreError> {
        reload.stale = true;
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

        let state = self
            .lua_worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        apply_lua_state(&mut next, &state)?;
        let hooks = state.hook_count;
        let tools = state.tools.len();
        let harnesses = state.harnesses.into_iter().map(|h| h.name).collect();

        let provider = (prev.backend != next.backend)
            .then(|| build_provider(&next))
            .transpose()?;
        let launch_changed = prev.backend.llama != next.backend.llama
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
        let next = NextConfig {
            roles_changed: prev.roles != next.roles,
            config: next,
            provider,
        };
        if !launch_changed {
            self.publish(reload, next, None).await;
        } else if let Ok(exclusive) = Arc::clone(&self.swap_lock).try_write_owned() {
            self.publish(reload, next, Some(exclusive)).await;
        } else {
            // Neither stop a server under a run, nor hold up the runs after it.
            tracing::info!("{}", self.postponed_text());
            if prev.sandbox != next.config.sandbox {
                // What Lua may do changes at once, also in projects.
                self.workspace_workers.lock().await.clear();
            }
            reload.postponed = Some(next);
            reload.stale = false;
        }
        Ok((hooks, tools, harnesses))
    }

    /// Put `next` in force. With the models to itself (`exclusive`), it also restarts them.
    async fn publish(
        self: &Arc<Self>,
        reload: &mut Reload,
        next: NextConfig,
        exclusive: Option<OwnedRwLockWriteGuard<()>>,
    ) {
        // All locks first: a request that is given up here must not leave half a change.
        let mut config = self.config.write().await;
        let mut provider = self.provider.write().await;
        let mut models = self.model_cache.lock().await;
        let mut workers = self.workspace_workers.lock().await;
        *config = next.config;
        self.config_epoch.fetch_add(1, Ordering::AcqRel);
        if let Some(fresh) = next.provider {
            *provider = fresh;
            self.warm.lost("main backend changed");
        }
        *models = ModelCache::default();
        workers.clear();
        reload.postponed = None;
        reload.stale = false;
        if let Some(exclusive) = exclusive {
            self.spawn_loading(exclusive, true);
        } else if next.roles_changed {
            let rt = Arc::clone(self);
            tokio::spawn(async move {
                rt.child_manager
                    .release_child(None, "config_reloaded")
                    .await;
            });
        }
    }

    /// Settings loaded before the daemon serves. Without a `provider` the first request reports
    /// what is wrong with it.
    pub(super) async fn start_with(
        &self,
        config: WispConfig,
        provider: Option<Arc<dyn InferenceProvider>>,
    ) {
        match provider {
            Some(fresh) => *self.provider.write().await = fresh,
            None => self.reload.lock().await.stale = true,
        }
        *self.config.write().await = config;
    }

    async fn apply_postponed(self: &Arc<Self>, reload: &mut Reload) {
        // Taken out only once it is in force, in case the request is given up.
        let Some(next) = reload.postponed.clone() else {
            return;
        };
        if let Ok(exclusive) = Arc::clone(&self.swap_lock).try_write_owned() {
            tracing::info!("the models are free: applying the changed init.lua");
            self.publish(reload, next, Some(exclusive)).await;
        }
    }

    /// Restart the models an earlier reload changed, once no run uses them (watchdog).
    pub(super) async fn apply_postponed_reload(self: &Arc<Self>) {
        // A request that has it applies the change itself.
        if let Ok(mut reload) = self.reload.try_lock() {
            self.apply_postponed(&mut reload).await;
        }
    }

    /// For the client of a reload that has to wait for running sessions.
    pub(super) async fn postponed_note(&self) -> Option<String> {
        let waits = self.reload.lock().await.postponed.is_some();
        waits.then(|| self.postponed_text())
    }

    fn postponed_text(&self) -> String {
        format!(
            "init.lua changed the models; that takes effect when {} is done. Until then the \
             loaded ones are used",
            self.users_of_models()
        )
    }

    /// Who holds `swap_lock`, in words.
    fn users_of_models(&self) -> String {
        self.runs
            .names()
            .unwrap_or_else(|| "the loading of the models".to_string())
    }

    /// Take the models over, to load some at the start of the daemon. `None` when a request has
    /// them already.
    pub(super) fn take_models(&self) -> Option<OwnedRwLockWriteGuard<()>> {
        Arc::clone(&self.swap_lock).try_write_owned().ok()
    }

    /// Load the preloaded models in the background; requests that need a model wait for that.
    /// With `restart`, the servers that run are stopped first. Given up when the daemon stops.
    pub(super) fn spawn_loading(
        self: &Arc<Self>,
        exclusive: OwnedRwLockWriteGuard<()>,
        restart: bool,
    ) {
        let rt = Arc::clone(self);
        tokio::spawn(async move {
            let load = async {
                if restart {
                    rt.child_manager
                        .release_child(None, "config_reloaded")
                        .await;
                    rt.stop_managed_primary().await;
                    rt.warm.lost("config reload restarted the servers");
                } else {
                    super::server::stop_leftovers().await;
                }
                rt.idle_unloaded.store(false, Ordering::Release);
                rt.ensure_primary_backend_started().await;
                rt.touch();
            };
            tokio::select! {
                () = load => {}
                () = rt.life.stopping() => return,
            }
            drop(exclusive);
            if !restart && rt.config.read().await.models.warmup {
                // Best guess until a client opens a session and warms its own cwd.
                let cwd = std::env::current_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                // Nobody waits for the outcome here.
                drop(super::warm::spawn_warm(
                    &rt,
                    wisp_proto::WarmRequest {
                        cwd,
                        start: true,
                        ..Default::default()
                    },
                ));
            }
        });
    }

    /// Note which socket file this daemon serves.
    pub(super) fn claim_socket(&self) {
        if let Ok(file) = fs::metadata(&self.socket_path) {
            // Set once: a daemon serves one socket.
            let _ = self.socket_id.set((file.dev(), file.ino()));
        }
    }

    /// Remove the socket file, unless another daemon has put its own there.
    pub(super) fn release_socket(&self) {
        let now = fs::metadata(&self.socket_path)
            .ok()
            .map(|f| (f.dev(), f.ino()));
        if now.is_some()
            && now.as_ref() == self.socket_id.get()
            && let Err(e) = fs::remove_file(&self.socket_path)
        {
            tracing::warn!("cannot remove {}: {e}", self.socket_path.display());
        }
    }

    /// Make sure each switchable role (`main`, `assistant`) runs on the wanted `models` key.
    ///
    /// When a role's model differs, its previous server is stopped first (unless another role
    /// still uses that model) and the new one started, so one model per role is loaded. That
    /// waits for the runs in progress; `notes` tells the client about it. The guard returned is
    /// held for the whole run: a later swap waits until the run finishes.
    ///
    /// `cfg` are the settings of `epoch`. Without `may_switch` no other model is loaded.
    ///
    /// # Errors
    /// Returns an error when the new model is unknown or its server cannot start, and
    /// [`CoreError::Busy`] when a run that waits for its user keeps the old model.
    pub(super) async fn ensure_role_models(
        &self,
        cfg: &WispConfig,
        epoch: u64,
        want: &[(&str, String)],
        may_switch: bool,
        notes: Option<&Notes>,
    ) -> Result<Models, CoreError> {
        loop {
            self.touch();
            self.resume_after_idle(cfg, epoch).await?;
            if self.pending_switches(cfg, want).await.is_empty() {
                let shared = self.share_models(notes).await;
                if self.epoch() != epoch {
                    return Ok(Models::Outdated);
                }
                // Another request may have switched, or idle models were stopped, while this one
                // waited.
                if self.idle_unloaded.load(Ordering::Acquire)
                    || !self.pending_switches(cfg, want).await.is_empty()
                {
                    continue;
                }
                self.start_main_on_demand(cfg).await?;
                return Ok(Models::Ready(shared, Vec::new()));
            }
            if !may_switch {
                return Ok(Models::NeedsSwitch);
            }
            let exclusive = self.take_models_for_switch(notes).await?;
            if self.epoch() != epoch {
                return Ok(Models::Outdated);
            }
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
            return Ok(Models::Ready(exclusive.downgrade(), done));
        }
    }

    /// Use the loaded models together with other runs.
    async fn share_models(&self, notes: Option<&Notes>) -> OwnedRwLockReadGuard<()> {
        if let Ok(shared) = Arc::clone(&self.swap_lock).try_read_owned() {
            return shared;
        }
        if let Some(notes) = notes {
            notes.say("waiting: the models are being loaded or switched".to_string());
        }
        Arc::clone(&self.swap_lock).read_owned().await
    }

    /// Wait until no run uses the models.
    ///
    /// # Errors
    /// Returns [`CoreError::Busy`] as soon as one of them waits for its user: that has no end,
    /// and every later request would wait behind this one.
    async fn take_models_for_switch(
        &self,
        notes: Option<&Notes>,
    ) -> Result<OwnedRwLockWriteGuard<()>, CoreError> {
        let mut runs = self.runs.watch();
        let exclusive = Arc::clone(&self.swap_lock).write_owned();
        tokio::pin!(exclusive);
        let mut told = false;
        loop {
            if let Some(run) = self.runs.awaiting_approval() {
                return Err(CoreError::Busy(format!(
                    "cannot switch models: {run} uses the loaded ones and waits for your \
                     approval. Answer or stop it, or run without switching"
                )));
            }
            if let Some(free) = exclusive.as_mut().now_or_never() {
                return Ok(free);
            }
            if let (false, Some(notes)) = (told, notes) {
                notes.say(format!(
                    "waiting for {} to finish before switching models",
                    self.users_of_models()
                ));
                told = true;
            }
            tokio::select! {
                free = &mut exclusive => return Ok(free),
                // Fails only when `runs` is gone, and `self` holds it.
                _ = runs.changed() => {}
            }
        }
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
        if !backend.is_wisp_managed() {
            return Ok(());
        }
        let server = start_managed_server(cfg, backend, Some(&*self.server_tuner)).await?;
        if server.newly_started() {
            tracing::info!(endpoint = %backend.effective_url(), "started main model on demand");
        }
        *guard = Some(server);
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
        // Both locks first: a request that is given up here must not lose a server.
        let mut kept = self.managed_roles.lock().await;
        let previous = slot.lock().await.take();
        if still_used {
            // Keep it running for the other role; it just leaves this role's slot.
            if let Some(server) = previous {
                kept.insert(from.to_string(), Mutex::new(Some(server)));
            }
            drop(kept);
        } else {
            // Also when it was kept for a role that uses another model by now.
            let kept_before = kept.remove(from).and_then(Mutex::into_inner);
            drop(kept);
            for server in previous.into_iter().chain(kept_before) {
                tracing::info!(role = %switch.role, model = %from, "unloading previous model");
                // Dropped when it takes longer, which kills it.
                let _ = tokio::time::timeout(Duration::from_secs(5), server.stop()).await;
            }
        }
        let ep = cfg
            .model_endpoints
            .get(&switch.to)
            .ok_or_else(|| CoreError::Config(format!("unknown model `{}`", switch.to)))?;
        if ep.is_wisp_managed() {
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
    pub(super) async fn stop_managed_servers(&self) {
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
        self.last_activity_ms.store(ms, Ordering::Relaxed);
    }

    /// Stop the managed model servers once nothing has run for `machine.idle_unload_secs`.
    ///
    /// Called by the watchdog. A run holds `swap_lock` shared for its whole length, so a held
    /// lock means work is in flight: that refreshes the idle clock instead of unloading.
    pub(super) async fn unload_if_idle(&self) {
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
    async fn resume_after_idle(&self, cfg: &WispConfig, epoch: u64) -> Result<(), CoreError> {
        if !self.idle_unloaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let _exclusive = self.swap_lock.write().await;
        if self.epoch() != epoch || !self.idle_unloaded.swap(false, Ordering::AcqRel) {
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
                if ep.is_wisp_managed() {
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

    /// The Lua worker for `cwd`, whose project settings are applied to `cfg`. While a reload is
    /// `postponed`, only a project loaded before that can be used: loading one brings in the new
    /// `init.lua`, which `cfg` does not follow yet.
    async fn resolve_lua_worker_for_cwd(
        &self,
        cwd: &Path,
        cfg: &mut WispConfig,
        postponed: bool,
    ) -> Result<Arc<LuaWorker>, CoreError> {
        let ws_init = cwd.join(".wisp").join("init.lua");
        if !has_scripts(&ws_init) {
            // `cfg` has what its scripts say.
            return Ok(Arc::clone(&self.lua_worker));
        }

        let cached = self.workspace_workers.lock().await.get(cwd).cloned();
        if postponed {
            let Some(cached) = cached else {
                return Err(CoreError::Busy(format!(
                    "this project's .wisp/init.lua cannot be loaded yet: {}",
                    self.postponed_text()
                )));
            };
            apply_lua_state(cfg, &cached.loaded_state().await)?;
            return Ok(cached);
        }
        if let Some(cached) = cached {
            // Notices every file that was added, changed or removed.
            let (state, _) = cached
                .reload_if_changed_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                .await?;
            apply_lua_state(cfg, &state)?;
            return Ok(cached);
        }

        let lua_cfg = build_lua_runtime_config(cfg, Some(cwd));
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        apply_lua_state(cfg, &state)?;

        let mut cache = self.workspace_workers.lock().await;
        cache.insert(cwd.to_path_buf(), Arc::clone(&worker));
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
            build: self.build.clone(),
            active_runs: self.life.active(),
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
        if !should_auto || !backend.is_wisp_managed() {
            return;
        }
        let mut guard = slot.lock().await;
        if guard.as_mut().is_some_and(ManagedServer::is_running) {
            return;
        }
        match start_managed_server(cfg, backend, Some(&*self.server_tuner)).await {
            Ok(server) => {
                if server.newly_started() {
                    tracing::info!(endpoint = %backend.effective_url(), "auto-started model server ready");
                }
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
        // In kB, whatever the page size is.
        if let Ok(status) = fs::read_to_string("/proc/self/status")
            && let Some(rss) = status.lines().find_map(|l| l.strip_prefix("VmRSS:"))
            && let Some(Ok(kib)) = rss.split_whitespace().next().map(str::parse::<u32>)
        {
            return f64::from(kib) / 1024.0;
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

    async fn ready(
        rt: &DaemonRuntime,
        cfg: &WispConfig,
        want: &[(&str, String)],
    ) -> Result<(OwnedRwLockReadGuard<()>, Vec<RoleSwitch>), CoreError> {
        match rt
            .ensure_role_models(cfg, rt.epoch(), want, true, None)
            .await?
        {
            Models::Ready(guard, switches) => Ok((guard, switches)),
            _ => Err(CoreError::Internal("not ready".to_string())),
        }
    }

    #[tokio::test]
    async fn idle_unload_waits_for_inflight_runs_then_flags_a_reload()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, mut cfg) = runtime(&dir)?;
        cfg.resources.idle_unload_secs = 1;
        *rt.config.write().await = cfg.clone();

        // Not idle long enough yet.
        rt.unload_if_idle().await;
        assert!(!rt.idle_unloaded.load(Ordering::Acquire));

        // A run in flight (shared lock) blocks the unload and restarts the idle clock.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        let (guard, _) = ready(&rt, &cfg, &[("main", "coder-3b".to_string())]).await?;
        rt.unload_if_idle().await;
        assert!(!rt.idle_unloaded.load(Ordering::Acquire));
        drop(guard);

        // Idle past the limit with nothing running: unloaded, and the next request resumes.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        rt.unload_if_idle().await;
        assert!(rt.idle_unloaded.load(Ordering::Acquire));
        let (guard, _) = ready(&rt, &cfg, &[("main", "coder-3b".to_string())]).await?;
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

        let (guard, switches) = ready(&rt, &cfg, &[("main", "coder-14b".to_string())]).await?;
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
        let (guard, switches) = ready(&rt, &cfg, &[("main", "coder-14b".to_string())]).await?;
        drop(guard);
        assert!(switches.is_empty());

        // A client on the config default swaps back, and the override is forgotten.
        let (guard, switches) = ready(&rt, &cfg, &[("main", "coder-3b".to_string())]).await?;
        drop(guard);
        assert_eq!(switches.len(), 1);
        assert!(rt.role_models.lock().await.is_empty());

        // An assistant that init.lua does not define can still be loaded.
        let (guard, switches) = ready(&rt, &cfg, &[("assistant", "tiny".to_string())]).await?;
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
        let Err(err) = ready(&rt, &cfg, &main).await else {
            return Err("the server was never started".into());
        };
        assert!(err.to_string().contains("cannot start"), "{err}");

        // A server that is already running is left alone.
        let child = tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()?;
        *rt.managed_primary.lock().await = Some(ManagedServer::from_child(child));
        assert!(ready(&rt, &cfg, &main).await?.1.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn a_run_queued_behind_a_switch_gets_its_own_model()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, cfg) = runtime(&dir)?;
        let rt = Arc::new(rt);
        let start = |key: &str| {
            let (rt, cfg, key) = (Arc::clone(&rt), cfg.clone(), key.to_string());
            tokio::spawn(async move { ready(&rt, &cfg, &[("main", key)]).await })
        };
        let (running, _) = start("coder-3b").await??;
        let switches = start("tiny");
        tokio::time::sleep(Duration::from_millis(50)).await;
        let default = start("coder-3b");
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(running);
        let (switched, done) = switches.await??;
        assert_eq!(done.len(), 1);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!default.is_finished(), "its model is not loaded");
        drop(switched);
        let (_guard, done) = default.await??;
        assert_eq!(done[0].to, "coder-3b");
        Ok(())
    }

    #[tokio::test]
    async fn a_switch_is_refused_while_a_run_waits_for_its_user()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, cfg) = runtime(&dir)?;
        let rt = Arc::new(rt);
        let main = |key: &str| [("main", key.to_string())];
        let _run = rt.runs.start("s1", "fix the parser");
        let (_running, _) = ready(&rt, &cfg, &main("coder-3b")).await?;

        // Queued while the run works, refused as soon as it asks.
        let (rt2, cfg2, tiny) = (Arc::clone(&rt), cfg.clone(), main("tiny"));
        let queued = tokio::spawn(async move { ready(&rt2, &cfg2, &tiny).await.map(drop) });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!queued.is_finished());
        let approval = rt.runs.wait_for_approval("s1");
        let refused = tokio::time::timeout(Duration::from_secs(5), queued).await??;
        let refused = refused.err().ok_or("switched under a run")?;
        assert_eq!(refused.code(), "busy");
        let text = refused.to_string();
        assert!(
            text.contains("s1") && text.contains("fix the parser"),
            "{text}"
        );

        let refused = ready(&rt, &cfg, &main("tiny")).await.err();
        assert!(matches!(refused, Some(CoreError::Busy(_))));
        // Runs that need no switch go on.
        let same = main("coder-3b");
        let shared = ready(&rt, &cfg, &same);
        drop(tokio::time::timeout(Duration::from_secs(5), shared).await??);
        drop(approval);
        assert_eq!(rt.runs.awaiting_approval(), None);
        Ok(())
    }

    #[tokio::test]
    async fn a_client_that_leaves_gives_up_its_switch() -> Result<(), Box<dyn std::error::Error>> {
        use futures_util::StreamExt;
        use tokio_util::codec::{Framed, LinesCodec};
        use wisp_proto::{RpcMethod, RpcRequest, RunRequest};

        let dir = TempDir::new()?;
        let (rt, mut cfg) = runtime(&dir)?;
        let init = dir.path().join("init.lua");
        fs::write(&init, "")?;
        cfg.sandbox.init_path = Some(init);
        let store = EventStore::open(&dir.path().join("sessions"))?;
        let provider = Arc::new(MockProvider::new(Vec::new(), Vec::new()));
        drop(rt);
        let socket = dir.path().join("wisp.sock");
        let rt = Arc::new(DaemonRuntime::new(cfg.clone(), provider, store, socket));
        // Load the scripts, then use the models of this test.
        rt.lua_worker.load_configured_scripts().await?;

        let main = [("main", "coder-3b".to_string())];
        let (_running, _) = ready(&rt, &cfg, &main).await?;
        let (client, server) = tokio::net::UnixStream::pair()?;
        let served = tokio::spawn(super::super::handlers::handle_connection(
            server,
            Arc::clone(&rt),
        ));
        let mut client = Framed::new(client, LinesCodec::new());
        let run = RunRequest {
            prompt: "hi".to_string(),
            cwd: dir.path().display().to_string(),
            roles: [("main".to_string(), "tiny".to_string())].into(),
            ..RunRequest::default()
        };
        let req = serde_json::to_string(&RpcRequest::new("r", RpcMethod::Run(run)))?;
        futures_util::SinkExt::send(&mut client, req).await?;
        let told = tokio::time::timeout(Duration::from_secs(5), client.next()).await?;
        let told = told.ok_or("closed")??;
        assert!(told.contains("before switching models"), "{told}");
        assert_eq!(rt.life.active(), 1);

        drop(client);
        // An error: nobody is left to answer.
        let ended = tokio::time::timeout(Duration::from_secs(5), served).await??;
        assert!(ended.is_err());
        assert_eq!(rt.life.active(), 0);
        let next = ready(&rt, &cfg, &main);
        drop(tokio::time::timeout(Duration::from_secs(5), next).await??);
        Ok(())
    }

    #[tokio::test]
    async fn a_model_kept_for_another_role_is_unloaded_after_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, cfg) = runtime(&dir)?;
        let child = tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()?;
        let pid = child.id().ok_or("no pid")?;
        *rt.managed_primary.lock().await = Some(ManagedServer::from_child(child));
        let want = |main: &str, assistant: &str| {
            [
                ("main", main.to_string()),
                ("assistant", assistant.to_string()),
            ]
        };
        drop(ready(&rt, &cfg, &want("coder-3b", "coder-3b")).await?);
        drop(ready(&rt, &cfg, &want("coder-14b", "coder-3b")).await?);
        let process = PathBuf::from(format!("/proc/{pid}"));
        assert!(process.exists(), "the assistant still uses it");
        drop(ready(&rt, &cfg, &want("coder-14b", "tiny")).await?);
        assert!(rt.managed_roles.lock().await.is_empty());
        assert!(!process.exists());
        Ok(())
    }

    #[tokio::test]
    async fn project_plugins_are_noticed_and_must_be_trusted()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        fs::write(&init, "")?;
        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init);
        let store = EventStore::open(&dir.path().join("sessions"))?;
        let provider = Arc::new(MockProvider::new(Vec::new(), Vec::new()));
        let socket = dir.path().join("wisp.sock");
        let rt = Arc::new(DaemonRuntime::new(cfg.clone(), provider, store, socket));

        // A project with nothing but a plugin.
        let project = dir.path().join("project");
        let plugins = project.join(".wisp/plugin");
        fs::create_dir_all(&plugins)?;
        let first = plugins.join("a.lua");
        fs::write(&first, "wisp.setup({ prompt = { append = 'A' } })")?;
        let refused = rt.config_for(&project, None).await.err();
        let refused = refused.ok_or("the plugin was ignored")?.to_string();
        assert!(refused.contains("trust"), "{refused}");

        // Trusted here only, not in the user's list.
        let trust_path = dir.path().join("trusted");
        let trust = wisp_lua::TrustRegistry::new(trust_path.clone());
        trust.trust_file(&first)?;
        let mut lua_cfg = build_lua_runtime_config(&cfg, Some(&project));
        lua_cfg.trust_path = Some(trust_path);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        rt.workspace_workers
            .lock()
            .await
            .insert(project.clone(), worker);
        let appended = async || {
            let cfg = rt.config_for(&project, None).await?.cfg;
            Ok::<_, CoreError>(cfg.prompt.append)
        };
        assert_eq!(appended().await?.as_deref(), Some("A"));

        let second = plugins.join("b.lua");
        fs::write(&second, "wisp.setup({ prompt = { append = 'B' } })")?;
        assert!(appended().await.is_err(), "added, but nobody trusts it");
        trust.trust_file(&second)?;
        assert_eq!(appended().await?.as_deref(), Some("B"));
        fs::remove_file(&second)?;
        assert_eq!(appended().await?.as_deref(), Some("A"));
        fs::remove_file(&first)?;
        assert_eq!(appended().await?, None);
        Ok(())
    }

    #[tokio::test]
    async fn a_capability_taken_out_of_init_lua_is_gone_after_a_reload()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        let uses_shell = "wisp.register_harness('h', { run = function()
              return wisp.tool('run_command', {}) end })";
        let write =
            |setup: &str| fs::write(&init, format!("wisp.setup({{ {setup} }}) {uses_shell}"));
        let granting = "lua = { capabilities = { 'fs_read', 'shell' } }";
        write(granting)?;
        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init.clone());
        // As the CLI starts it: with the settings of init.lua.
        cfg.sandbox.capabilities = Some(vec!["fs_read".to_string(), "shell".to_string()]);
        let store = EventStore::open(&dir.path().join("sessions"))?;
        let provider = Arc::new(MockProvider::new(Vec::new(), Vec::new()));
        let socket = dir.path().join("wisp.sock");
        let rt = Arc::new(DaemonRuntime::new(cfg, provider, store, socket));
        let project = dir.path().join("project");
        // What the user's worker may do, and what a project loaded now would get.
        let shell = async || {
            let cfg = rt.config_for(&project, None).await?.cfg;
            let project = build_lua_runtime_config(&cfg, Some(&project)).capabilities;
            let sdk = wisp_lua::runtime::NoopSdkHandler;
            let ran = rt
                .lua_worker
                .run_harness("h", serde_json::Value::Null, &sdk);
            let refused = ran
                .await
                .is_err_and(|e| e.to_string().contains("needs the"));
            Ok::<_, CoreError>((!refused, project.allows(wisp_lua::Capability::Shell)))
        };
        let keep_a_project = async || {
            let lua_cfg = build_lua_runtime_config(&WispConfig::default(), None);
            let worker = Arc::new(LuaWorker::new(lua_cfg));
            let mut kept = rt.workspace_workers.lock().await;
            kept.insert(project.clone(), worker);
        };
        assert_eq!(shell().await?, (true, true));
        keep_a_project().await;
        write("")?;
        assert_eq!(shell().await?, (false, false));
        assert!(rt.workspace_workers.lock().await.is_empty());

        // Also when the rest of the change has to wait for a run.
        write(granting)?;
        assert_eq!(shell().await?, (true, true));
        keep_a_project().await;
        let _running = Arc::clone(&rt.swap_lock).read_owned().await;
        write(
            "models = { m = { backend = 'o', name = 'm' } }, roles = { main = 'm' },
             backends = { o = { kind = 'ollama', url = 'http://127.0.0.1:9' } }",
        )?;
        assert!(!shell().await?.0);
        assert!(rt.postponed_note().await.is_some());
        assert!(rt.workspace_workers.lock().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn a_swap_waits_for_running_sessions() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let (rt, cfg) = runtime(&dir)?;
        let rt = Arc::new(rt);
        let (running, _) = ready(&rt, &cfg, &[("main", "coder-3b".to_string())]).await?;
        let rt2 = Arc::clone(&rt);
        let cfg2 = cfg.clone();
        let swap = tokio::spawn(async move {
            ready(&rt2, &cfg2, &[("main", "tiny".to_string())])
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
