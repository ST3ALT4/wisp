//! On-demand role servers and their lifelines.
//!
//! When a turn (or `wisp.child.run`) lands on a role whose model wisp manages but is not running,
//! the server is started here. Afterwards the role's [`ChildLifelinePolicy`] (`free_immediately`,
//! `idle_ttl`, `wait_for_user`) decides whether it stays warm; KV slots, Ollama weights, and the
//! process are freed on release or under memory pressure.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use wisp_proto::{ChildLifelinePolicy, ChildStatus};

use crate::config::{BackendConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::InferenceProvider;
use crate::inference::llamacpp::{ManagedServer, backend_healthy, start_managed_server};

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
    /// Logical child identifier (`role:<name>`, or a `wisp.child.run` `child_id`).
    pub child_id: &'a str,
    /// Role name.
    pub role: &'a str,
    /// Target model identifier.
    pub model: &'a str,
    /// KV cache slot ID used for child turns.
    pub slot_id: i32,
    /// Retention policy applied after the child finishes a turn.
    pub lifeline: ChildLifelinePolicy,
    /// Effective configuration (for CPU placement of a started server).
    pub config: &'a WispConfig,
    /// The role model's endpoint; started when wisp manages it and it is down.
    pub backend: Option<&'a BackendConfig>,
    /// Provider for that endpoint.
    pub provider: Arc<dyn InferenceProvider>,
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
    /// True if this acquisition started the server.
    pub newly_spawned: bool,
    /// OS PID if wisp manages this child's server process.
    pub managed_pid: Option<u32>,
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
    managed: Option<ManagedServer>,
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

    /// Acquire `req.child_id` (starting its server if needed) and register a lease.
    ///
    /// # Errors
    /// Returns [`CoreError`] when the role's managed server cannot be started.
    pub async fn acquire_child(
        &self,
        req: ChildAcquireRequest<'_>,
    ) -> Result<AcquiredChild, CoreError> {
        let child_id = req.child_id;
        {
            let mut guard = self.entries.lock().await;
            if let Some(existing) = guard.get_mut(child_id) {
                let alive = existing
                    .managed
                    .as_mut()
                    .is_none_or(ManagedServer::is_running);
                if alive {
                    existing.active_leases = existing.active_leases.saturating_add(1);
                    existing.waiting_for_user = false;
                    existing.last_used = Instant::now();
                    existing.lifeline = req.lifeline;
                    if !req.model.is_empty() {
                        existing.model = req.model.to_string();
                    }
                    return Ok(AcquiredChild {
                        child_id: existing.child_id.clone(),
                        role: existing.role.clone(),
                        model: existing.model.clone(),
                        provider: Arc::clone(&existing.provider),
                        newly_spawned: false,
                        managed_pid: existing.managed.as_ref().and_then(|m| m.pid),
                    });
                }
                guard.remove(child_id);
            }
        }

        let managed = match req.backend {
            Some(b) if b.is_wisp_managed() && !backend_healthy(b).await => {
                Some(start_managed_server(req.config, b).await?)
            }
            _ => None,
        };
        let managed_pid = managed.as_ref().and_then(|m| m.pid);
        let newly_spawned = managed.is_some();

        let entry = ChildEntry {
            child_id: child_id.to_string(),
            role: req.role.to_string(),
            model: req.model.to_string(),
            endpoint: req.provider.base_url().to_string(),
            provider: Arc::clone(&req.provider),
            slot_id: req.slot_id,
            lifeline: req.lifeline,
            last_used: Instant::now(),
            waiting_for_user: false,
            active_leases: 1,
            managed,
        };
        self.entries
            .lock()
            .await
            .insert(child_id.to_string(), entry);
        Ok(AcquiredChild {
            child_id: child_id.to_string(),
            role: req.role.to_string(),
            model: req.model.to_string(),
            provider: req.provider,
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
    if let Some(server) = entry.managed.take() {
        server.stop().await;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;

    use async_trait::async_trait;
    use tokio::sync::mpsc;
    use wisp_proto::{BackendKind, ModelClass, ModelProfile};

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

    #[tokio::test]
    async fn free_immediately_and_wait_for_user_lifelines_manage_eviction()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let cfg = WispConfig::baseline();
        let (rec, slots, models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);

        let _acq = mgr
            .acquire_child(ChildAcquireRequest {
                child_id: "role:fast",
                role: "fast",
                model: "child:0.6b",
                slot_id: 2,
                lifeline: ChildLifelinePolicy::FreeImmediately,
                config: &cfg,
                backend: None,
                provider: Arc::clone(&prov),
            })
            .await?;

        let fin = mgr
            .finish_child("role:fast", ChildLifelinePolicy::FreeImmediately)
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
                child_id: "role:fast",
                role: "fast",
                model: "child:0.6b",
                slot_id: 1,
                lifeline: ChildLifelinePolicy::WaitForUser,
                config: &cfg,
                backend: None,
                provider: Arc::clone(&prov),
            })
            .await?;

        let fin2 = mgr
            .finish_child("role:fast", ChildLifelinePolicy::WaitForUser)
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

        let rel = mgr.release_child(Some("role:fast"), "user_released").await;
        assert_eq!(rel.len(), 1);
        assert_eq!(rel[0].2, "user_released");
        assert!(mgr.list_children().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn idle_ttl_and_memory_pressure_reap_waiting_children()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let cfg = WispConfig::baseline();
        let (rec, _slots, models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);

        mgr.acquire_child(ChildAcquireRequest {
            child_id: "triage",
            role: "triage",
            model: "child:0.6b",
            slot_id: 0,
            lifeline: ChildLifelinePolicy::IdleTtl { secs: 0 },
            config: &cfg,
            backend: None,
            provider: Arc::clone(&prov),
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
            backend: None,
            provider: Arc::clone(&prov),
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
