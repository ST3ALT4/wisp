//! Orchestrator child model & managed subprocess lifecycle governor.
//!
//! Enforces configured [`ChildLifelinePolicy`] (`free_immediately`, `idle_ttl`, or `wait_for_user`),
//! auto-spawning optional `fast_llama` child servers on demand and cleanly freeing KV slots,
//! Ollama weights, and managed processes when released or under memory pressure.

use std::collections::BTreeMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::process::Child;
use tokio::sync::Mutex;
use tokio::time::sleep;
use wisp_proto::{
    AdaptiveProfile, BackendKind, ChildLifelinePolicy, ChildStatus, HostCapabilities,
};

use crate::build_provider_for_backend;
use crate::config::{BackendConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::InferenceProvider;
use crate::inference::llamacpp::resolve_backend_launch_spec;
use crate::inference::local_http::LocalHttpClient;

/// Outcome of releasing or parking a child model after a completed turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChildFinishOutcome {
    /// Another active caller still holds a lease on this child.
    StillInUse,
    /// Child remains warm (`idle_ttl` or `wait_for_user`).
    Waiting {
        /// Model name retained.
        model: String,
        /// Active retention policy.
        lifeline: ChildLifelinePolicy,
    },
    /// Child resources were immediately freed.
    Released {
        /// Model unloaded/stopped.
        model: String,
        /// Reason string recorded in events.
        reason: String,
    },
}

/// Parameters passed to [`ChildLifecycleManager::acquire_child`].
pub struct ChildAcquireRequest<'a> {
    /// Logical child identifier (e.g., `"fast_sidecar"` or custom role name).
    pub child_id: &'a str,
    /// Role label assigned to this child worker.
    pub role: &'a str,
    /// Target model identifier.
    pub model: &'a str,
    /// KV cache slot ID assigned to child turns.
    pub slot_id: i32,
    /// Retention policy applied after the child finishes a turn.
    pub lifeline: ChildLifelinePolicy,
    /// Effective layered configuration snapshot.
    pub config: &'a WispConfig,
    /// Host CPU/RAM capabilities snapshot.
    pub host: &'a HostCapabilities,
    /// Computed adaptive execution profile.
    pub profile: &'a AdaptiveProfile,
    /// Pre-configured external provider if no child server spawn is needed.
    pub external_provider: Option<Arc<dyn InferenceProvider>>,
}

/// Acquired child provider handle and spawn metadata.
#[derive(Clone)]
pub struct AcquiredChild {
    /// Logical child identifier.
    pub child_id: String,
    /// Role name.
    pub role: String,
    /// Model served by this child.
    pub model: String,
    /// Inference provider for executing child requests.
    pub provider: Arc<dyn InferenceProvider>,
    /// True if this acquisition newly started/registered the child resource.
    pub newly_spawned: bool,
    /// OS PID if `wisp` manages this child `llama-server` process.
    pub managed_pid: Option<u32>,
}

struct ManagedChildServer {
    child: Option<Child>,
    pid: Option<u32>,
}

impl Drop for ManagedChildServer {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.start_kill();
        }
    }
}

struct ChildEntry {
    child_id: String,
    role: String,
    model: String,
    endpoint: String,
    provider: Arc<dyn InferenceProvider>,
    slot_id: i32,
    lifeline: ChildLifelinePolicy,
    last_used: Instant,
    waiting_for_user: bool,
    active_leases: usize,
    managed: Option<ManagedChildServer>,
}

/// Thread-safe governor managing child model lifelines and optional managed child servers.
#[derive(Default)]
pub struct ChildLifecycleManager {
    entries: Mutex<BTreeMap<String, ChildEntry>>,
}

impl ChildLifecycleManager {
    /// Create a new empty child lifecycle manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquire (or auto-spawn) a child worker provider for `req.child_id` and register a lease.
    pub async fn acquire_child(
        &self,
        req: ChildAcquireRequest<'_>,
    ) -> Result<AcquiredChild, CoreError> {
        let child_id = req.child_id;
        let role = req.role;
        let model = req.model;
        let slot_id = req.slot_id;
        let lifeline = req.lifeline;
        let cfg = req.config;
        let host = req.host;
        let profile = req.profile;
        let external_provider = req.external_provider;

        {
            let mut guard = self.entries.lock().await;
            if let Some(existing) = guard.get_mut(child_id) {
                let alive = match existing.managed.as_mut().and_then(|m| m.child.as_mut()) {
                    Some(proc) => matches!(proc.try_wait(), Ok(None)),
                    None => true,
                };
                if alive {
                    existing.active_leases = existing.active_leases.saturating_add(1);
                    existing.waiting_for_user = false;
                    existing.last_used = Instant::now();
                    existing.lifeline = lifeline;
                    if !model.is_empty() {
                        existing.model = model.to_string();
                    }
                    let pid = existing.managed.as_ref().and_then(|m| m.pid);
                    return Ok(AcquiredChild {
                        child_id: existing.child_id.clone(),
                        role: existing.role.clone(),
                        model: existing.model.clone(),
                        provider: Arc::clone(&existing.provider),
                        newly_spawned: false,
                        managed_pid: pid,
                    });
                }
                guard.remove(child_id);
            }
        }

        let _ = (host, profile);
        let fast_cfg = cfg.fast_backend.as_ref();
        let should_spawn = fast_cfg.is_some_and(|fb| {
            fb.exec.auto_start
                || (fb.kind == BackendKind::LlamaCpp
                    && fb.llama.model.is_some()
                    && (cfg.orchestrator.spawn_child_server || fb.llama.auto_start))
        });

        let (provider, endpoint, managed, newly_spawned, managed_pid) = if let Some(fb) = fast_cfg
            && should_spawn
            && !probe_fast_backend_reachable(fb).await
        {
            let (prov, url, server) = spawn_managed_fast_backend(cfg, fb).await?;
            let pid = server.pid;
            (prov, url, Some(server), true, pid)
        } else if let Some(ext) = external_provider {
            let url = ext.base_url().to_string();
            (ext, url, None, false, None)
        } else {
            return Err(CoreError::Config(format!(
                "no child provider available for child '{child_id}'"
            )));
        };

        let entry = ChildEntry {
            child_id: child_id.to_string(),
            role: role.to_string(),
            model: model.to_string(),
            endpoint,
            provider: Arc::clone(&provider),
            slot_id,
            lifeline,
            last_used: Instant::now(),
            waiting_for_user: false,
            active_leases: 1,
            managed,
        };

        let mut guard = self.entries.lock().await;
        guard.insert(child_id.to_string(), entry);
        Ok(AcquiredChild {
            child_id: child_id.to_string(),
            role: role.to_string(),
            model: model.to_string(),
            provider,
            newly_spawned,
            managed_pid,
        })
    }

    /// Complete one lease for `child_id` and apply `effective_lifeline` (`free_immediately`, `idle_ttl`, `wait_for_user`).
    pub async fn finish_child(
        &self,
        child_id: &str,
        effective_lifeline: ChildLifelinePolicy,
    ) -> Option<ChildFinishOutcome> {
        let removed = {
            let mut guard = self.entries.lock().await;
            let entry = guard.get_mut(child_id)?;
            entry.active_leases = entry.active_leases.saturating_sub(1);
            if entry.active_leases > 0 {
                return Some(ChildFinishOutcome::StillInUse);
            }
            entry.lifeline = effective_lifeline;
            entry.last_used = Instant::now();
            match effective_lifeline {
                ChildLifelinePolicy::FreeImmediately => guard.remove(child_id),
                ChildLifelinePolicy::IdleTtl { .. } => {
                    entry.waiting_for_user = false;
                    return Some(ChildFinishOutcome::Waiting {
                        model: entry.model.clone(),
                        lifeline: effective_lifeline,
                    });
                }
                ChildLifelinePolicy::WaitForUser => {
                    entry.waiting_for_user = true;
                    return Some(ChildFinishOutcome::Waiting {
                        model: entry.model.clone(),
                        lifeline: ChildLifelinePolicy::WaitForUser,
                    });
                }
            }
        };

        if let Some(entry) = removed {
            let model = entry.model.clone();
            cleanup_child_entry(entry).await;
            return Some(ChildFinishOutcome::Released {
                model,
                reason: "free_immediately".to_string(),
            });
        }
        None
    }

    /// Reap any idle `IdleTtl` children whose timeout elapsed, or any inactive children when `under_pressure`.
    pub async fn reap_idle_and_pressure(
        &self,
        under_pressure: bool,
    ) -> Vec<(String, String, String)> {
        let to_reap: Vec<(ChildEntry, &'static str)> = {
            let mut guard = self.entries.lock().await;
            let mut doomed: Vec<(String, &'static str)> = Vec::new();
            for (id, entry) in guard.iter() {
                if entry.active_leases > 0 {
                    continue;
                }
                if under_pressure {
                    doomed.push((id.clone(), "memory_pressure"));
                } else if let ChildLifelinePolicy::IdleTtl { secs } = entry.lifeline
                    && entry.last_used.elapsed() >= Duration::from_secs(secs)
                {
                    doomed.push((id.clone(), "idle_ttl"));
                }
            }
            let mut out = Vec::with_capacity(doomed.len());
            for (id, reason) in doomed {
                if let Some(entry) = guard.remove(&id) {
                    out.push((entry, reason));
                }
            }
            out
        };

        let mut released = Vec::with_capacity(to_reap.len());
        for (entry, reason) in to_reap {
            let id = entry.child_id.clone();
            let model = entry.model.clone();
            cleanup_child_entry(entry).await;
            released.push((id, model, reason.to_string()));
        }
        released
    }

    /// Explicitly release one `child_id` (or all inactive children when `target` is `None`).
    pub async fn release_child(
        &self,
        target: Option<&str>,
        reason: &str,
    ) -> Vec<(String, String, String)> {
        let to_release: Vec<ChildEntry> = {
            let mut guard = self.entries.lock().await;
            let keys: Vec<String> = match target {
                Some(id) => guard
                    .get(id)
                    .filter(|e| e.active_leases == 0)
                    .map(|_| vec![id.to_string()])
                    .unwrap_or_default(),
                None => guard
                    .iter()
                    .filter(|(_, e)| e.active_leases == 0)
                    .map(|(k, _)| k.clone())
                    .collect(),
            };
            keys.into_iter().filter_map(|k| guard.remove(&k)).collect()
        };

        let mut released = Vec::with_capacity(to_release.len());
        for entry in to_release {
            let id = entry.child_id.clone();
            let model = entry.model.clone();
            cleanup_child_entry(entry).await;
            released.push((id, model, reason.to_string()));
        }
        released
    }

    /// Snapshot currently tracked or waiting child workers.
    pub async fn list_children(&self) -> Vec<ChildStatus> {
        let guard = self.entries.lock().await;
        guard
            .values()
            .map(|e| ChildStatus {
                child_id: e.child_id.clone(),
                role: e.role.clone(),
                model: e.model.clone(),
                endpoint: e.endpoint.clone(),
                lifeline: e.lifeline,
                managed_pid: e.managed.as_ref().and_then(|m| m.pid),
                waiting_for_user: e.waiting_for_user,
                idle_secs: e.last_used.elapsed().as_secs(),
            })
            .collect()
    }

    /// Release all tracked children cleanly during daemon shutdown.
    pub async fn shutdown_all(&self) {
        let entries: Vec<ChildEntry> = {
            let mut guard = self.entries.lock().await;
            let keys: Vec<String> = guard.keys().cloned().collect();
            keys.into_iter().filter_map(|k| guard.remove(&k)).collect()
        };
        for entry in entries {
            cleanup_child_entry(entry).await;
        }
    }
}

async fn cleanup_child_entry(mut entry: ChildEntry) {
    let _ = entry.provider.erase_slot(entry.slot_id).await;
    let _ = entry.provider.unload_model(&entry.model).await;
    if let Some(mut managed) = entry.managed.take()
        && let Some(mut child) = managed.child.take()
    {
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

async fn probe_fast_backend_reachable(fb: &BackendConfig) -> bool {
    let url = fb.effective_url();
    let headers = fb.resolved_headers().unwrap_or_default();
    let Ok(http) = LocalHttpClient::with_headers(&url, Duration::from_secs(2), &headers) else {
        return false;
    };
    http.get_bytes(&fb.effective_health_path(), Duration::from_secs(2))
        .await
        .is_ok()
}

async fn spawn_managed_fast_backend(
    cfg: &WispConfig,
    fb: &BackendConfig,
) -> Result<(Arc<dyn InferenceProvider>, String, ManagedChildServer), CoreError> {
    let spec = resolve_backend_launch_spec(cfg, true, None)?;
    let mut std_cmd = std::process::Command::new(&spec.program);
    std_cmd
        .args(&spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(ref cwd) = fb.exec.cwd {
        std_cmd.current_dir(cwd);
    }
    if !fb.exec.env.is_empty() {
        std_cmd.envs(&fb.exec.env);
    }

    let mut tokio_cmd = tokio::process::Command::from(std_cmd);
    tokio_cmd.kill_on_drop(true);
    let mut child = tokio_cmd.spawn()?;
    let pid = child.id();

    let url = spec.endpoint;
    let provider = build_provider_for_backend(fb)?;
    let headers = fb.resolved_headers().unwrap_or_default();
    let http = LocalHttpClient::with_headers(&url, Duration::from_secs(2), &headers)?;
    let health_path = fb.effective_health_path();

    let deadline = Instant::now() + Duration::from_secs(fb.exec.ready_timeout_secs.clamp(1, 120));
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(CoreError::Inference(format!(
                "managed child backend exited early with {status}"
            )));
        }
        if http
            .get_bytes(&health_path, Duration::from_secs(2))
            .await
            .is_ok()
        {
            return Ok((
                provider,
                url,
                ManagedChildServer {
                    child: Some(child),
                    pid,
                },
            ));
        }
        sleep(Duration::from_millis(25)).await;
    }

    let _ = child.kill().await;
    Err(CoreError::Inference(format!(
        "timed out waiting for managed child backend at {url}"
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;

    use async_trait::async_trait;
    use tokio::sync::mpsc;
    use wisp_proto::{
        ConcurrencyGate, ModelClass, ModelProfile, ResidencyPolicy, SubagentSchedulingMode,
        TokenBudget,
    };

    use super::*;
    use crate::inference::{ChatRequest, StreamEvent};

    type SlotLog = Arc<StdMutex<Vec<i32>>>;
    type ModelLog = Arc<StdMutex<Vec<String>>>;

    struct RecordingProvider {
        base_url: String,
        erased_slots: SlotLog,
        unloaded_models: ModelLog,
    }

    impl RecordingProvider {
        fn new() -> (Self, SlotLog, ModelLog) {
            let slots = Arc::new(StdMutex::new(Vec::new()));
            let models = Arc::new(StdMutex::new(Vec::new()));
            (
                Self {
                    base_url: "http://127.0.0.1:19999".to_string(),
                    erased_slots: Arc::clone(&slots),
                    unloaded_models: Arc::clone(&models),
                },
                slots,
                models,
            )
        }
    }

    #[async_trait]
    impl InferenceProvider for RecordingProvider {
        fn kind(&self) -> BackendKind {
            BackendKind::Mock
        }

        fn base_url(&self) -> &str {
            &self.base_url
        }

        async fn discover_models(&self) -> Result<Vec<ModelProfile>, CoreError> {
            Ok(vec![ModelProfile {
                name: "child:0.6b".to_string(),
                backend: BackendKind::Mock,
                param_billions: 0.6,
                quantization: None,
                size_mib: 450,
                max_ctx_trained: Some(4096),
                class: ModelClass::Micro,
                supports_tools: true,
            }])
        }

        async fn stream_chat(
            &self,
            _req: ChatRequest,
        ) -> Result<mpsc::Receiver<Result<StreamEvent, CoreError>>, CoreError> {
            let (_tx, rx) = mpsc::channel(1);
            Ok(rx)
        }

        async fn erase_slot(&self, slot_id: i32) -> Result<(), CoreError> {
            if let Ok(mut g) = self.erased_slots.lock() {
                g.push(slot_id);
            }
            Ok(())
        }

        async fn unload_model(&self, model: &str) -> Result<(), CoreError> {
            if let Ok(mut g) = self.unloaded_models.lock() {
                g.push(model.to_string());
            }
            Ok(())
        }
    }

    fn dummy_host_and_profile() -> (HostCapabilities, AdaptiveProfile, WispConfig) {
        let host = HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            logical_cpus: 8,
            physical_cores: 4,
            preferred_inference_cores: 4,
            compute_cpu_ids: vec![0, 1, 2],
            subagent_cpu_ids: vec![3],
            harness_cpu_ids: vec![4, 5],
            os_cpu_ids: vec![6, 7],
            total_ram_mib: 16384,
            available_ram_mib: 10240,
            load_avg_1m: 0.2,
            simd_features: vec!["avx2".to_string()],
        };
        let profile = AdaptiveProfile {
            inference_threads: 3,
            subagent_threads: 1,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
            max_build_jobs: 2,
            max_num_ctx: 4096,
            max_tools_exposed: 4,
            residency_policy: ResidencyPolicy::CoResident,
            concurrency_gate: ConcurrencyGate::ThrottledConcurrent,
            token_budget: TokenBudget {
                system: 400,
                repo_map: 500,
                target_ast: 1000,
                diagnostics: 400,
                history: 1000,
            },
            selected_fast_model: Some("child:0.6b".to_string()),
            selected_think_model: Some("think:7b".to_string()),
            notes: Vec::new(),
        };
        let cfg = WispConfig::from_env();
        (host, profile, cfg)
    }

    #[tokio::test]
    async fn free_immediately_and_wait_for_user_lifelines_manage_eviction()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let (host, profile, cfg) = dummy_host_and_profile();
        let (rec, slots, models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);

        let _acq = mgr
            .acquire_child(ChildAcquireRequest {
                child_id: "fast_sidecar",
                role: "fast_worker",
                model: "child:0.6b",
                slot_id: 2,
                lifeline: ChildLifelinePolicy::FreeImmediately,
                config: &cfg,
                host: &host,
                profile: &profile,
                external_provider: Some(Arc::clone(&prov)),
            })
            .await?;

        let fin = mgr
            .finish_child("fast_sidecar", ChildLifelinePolicy::FreeImmediately)
            .await
            .ok_or("missing finish outcome")?;
        assert!(matches!(fin, ChildFinishOutcome::Released { .. }));
        assert!(mgr.list_children().await.is_empty());
        assert_eq!(*slots.lock().map_err(|e| e.to_string())?, vec![2]);
        assert_eq!(
            *models.lock().map_err(|e| e.to_string())?,
            vec!["child:0.6b".to_string()]
        );

        let _acq2 = mgr
            .acquire_child(ChildAcquireRequest {
                child_id: "fast_sidecar",
                role: "fast_worker",
                model: "child:0.6b",
                slot_id: 1,
                lifeline: ChildLifelinePolicy::WaitForUser,
                config: &cfg,
                host: &host,
                profile: &profile,
                external_provider: Some(Arc::clone(&prov)),
            })
            .await?;

        let fin2 = mgr
            .finish_child("fast_sidecar", ChildLifelinePolicy::WaitForUser)
            .await
            .ok_or("missing wait finish")?;
        assert!(matches!(
            fin2,
            ChildFinishOutcome::Waiting {
                lifeline: ChildLifelinePolicy::WaitForUser,
                ..
            }
        ));
        assert!(mgr.reap_idle_and_pressure(false).await.is_empty());
        assert_eq!(mgr.list_children().await.len(), 1);
        assert!(mgr.list_children().await[0].waiting_for_user);

        let rel = mgr
            .release_child(Some("fast_sidecar"), "user_released")
            .await;
        assert_eq!(rel.len(), 1);
        assert_eq!(rel[0].2, "user_released");
        assert!(mgr.list_children().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn idle_ttl_and_memory_pressure_reap_waiting_children()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let (host, profile, cfg) = dummy_host_and_profile();
        let (rec, _slots, models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);

        mgr.acquire_child(ChildAcquireRequest {
            child_id: "triage",
            role: "triage",
            model: "child:0.6b",
            slot_id: 0,
            lifeline: ChildLifelinePolicy::IdleTtl { secs: 0 },
            config: &cfg,
            host: &host,
            profile: &profile,
            external_provider: Some(Arc::clone(&prov)),
        })
        .await?;
        let _ = mgr
            .finish_child("triage", ChildLifelinePolicy::IdleTtl { secs: 0 })
            .await;
        let reaped = mgr.reap_idle_and_pressure(false).await;
        assert_eq!(reaped.len(), 1);
        assert_eq!(reaped[0].2, "idle_ttl");

        mgr.acquire_child(ChildAcquireRequest {
            child_id: "sticky",
            role: "sticky",
            model: "child:0.6b",
            slot_id: 0,
            lifeline: ChildLifelinePolicy::WaitForUser,
            config: &cfg,
            host: &host,
            profile: &profile,
            external_provider: Some(Arc::clone(&prov)),
        })
        .await?;
        let _ = mgr
            .finish_child("sticky", ChildLifelinePolicy::WaitForUser)
            .await;
        let pressured = mgr.reap_idle_and_pressure(true).await;
        assert_eq!(pressured.len(), 1);
        assert_eq!(pressured[0].2, "memory_pressure");
        assert_eq!(models.lock().map_err(|e| e.to_string())?.len(), 2);
        Ok(())
    }
}
