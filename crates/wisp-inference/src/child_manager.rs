//! On-demand role servers and their lifelines.
//!
//! When a turn (or `wisp.child.run`) lands on a role whose model wisp manages but is not running,
//! the server is started here. Afterwards the role's [`ChildLifelinePolicy`] (unload,
//! keep warm, or keep) decides whether it stays warm; KV slots, Ollama weights, and the
//! process are freed on release or under memory pressure.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use wisp_proto::{ChildLifelinePolicy, ChildStatus};

use crate::InferenceError;
use crate::InferenceProvider;
use crate::llamacpp::{ManagedServer, ServerTuner, backend_healthy, start_managed_server};
use wisp_config::{BackendConfig, WispConfig};

/// Child id of the assistant's on-demand server.
pub const ASSISTANT_CHILD_ID: &str = "role:assistant";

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
    /// Run or session that holds the lease; [`ChildLifecycleManager::end_session`] frees it if the
    /// run ends without finishing the turn (error, interrupt).
    pub owner: &'a str,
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
    /// One entry per active lease, naming the run that holds it.
    owners: Vec<String>,
    /// A turn on this child failed: it is freed (and never reused) once its last lease ends.
    dirty: bool,
    /// Endpoint settings this child was acquired with, to notice a changed model.
    backend: Option<BackendConfig>,
    managed: Option<ManagedServer>,
}

/// Thread-safe governor managing child model lifelines and optional managed child servers.
#[derive(Default)]
pub struct ChildLifecycleManager {
    entries: Mutex<BTreeMap<String, ChildEntry>>,
    /// Held while a child server starts.
    starting: Mutex<()>,
    /// Adjusts the settings of the servers it starts.
    tuner: Option<Arc<dyn ServerTuner>>,
}

impl ChildLifecycleManager {
    /// Create a new empty child lifecycle manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Let `tuner` adjust the settings of the servers this manager starts.
    #[must_use]
    pub fn with_tuner(mut self, tuner: Arc<dyn ServerTuner>) -> Self {
        self.tuner = Some(tuner);
        self
    }

    /// Acquire `req.child_id` (starting its server if needed) and register a lease.
    ///
    /// # Errors
    /// Returns [`InferenceError`] when the role's managed server cannot be started.
    pub async fn acquire_child(
        &self,
        req: ChildAcquireRequest<'_>,
    ) -> Result<AcquiredChild, InferenceError> {
        if let Some(ready) = self.reuse(&req).await? {
            return Ok(ready);
        }
        // One start at a time: a second run asking for the same child waits here and then finds
        // it running, and two big models never load at once.
        let _starting = self.starting.lock().await;
        if let Some(ready) = self.reuse(&req).await? {
            return Ok(ready);
        }
        let child_id = req.child_id;
        let managed = match req.backend {
            Some(b) if b.is_wisp_managed() && !backend_healthy(b).await => {
                Some(start_managed_server(req.config, b, self.tuner.as_deref()).await?)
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
            owners: vec![req.owner.to_string()],
            dirty: false,
            backend: req.backend.cloned(),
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

    /// Lease the running child when it already serves what `req` wants. A child on another model
    /// (the role was switched or the config changed) is stopped so the caller starts a new one.
    async fn reuse(
        &self,
        req: &ChildAcquireRequest<'_>,
    ) -> Result<Option<AcquiredChild>, InferenceError> {
        let mut guard = self.entries.lock().await;
        let Some(existing) = guard.get_mut(req.child_id) else {
            return Ok(None);
        };
        let alive = existing
            .managed
            .as_mut()
            .is_none_or(ManagedServer::is_running);
        let same = existing.backend.as_ref() == req.backend
            && existing.endpoint == req.provider.base_url();
        if alive && same {
            existing.owners.push(req.owner.to_string());
            existing.waiting_for_user = false;
            existing.last_used = Instant::now();
            existing.lifeline = req.lifeline;
            if !req.model.is_empty() {
                existing.model = req.model.to_string();
            }
            return Ok(Some(AcquiredChild {
                child_id: existing.child_id.clone(),
                role: existing.role.clone(),
                model: existing.model.clone(),
                provider: Arc::clone(&existing.provider),
                newly_spawned: false,
                managed_pid: existing.managed.as_ref().and_then(|m| m.pid),
            }));
        }
        if alive && !existing.owners.is_empty() {
            return Err(InferenceError::Config(format!(
                "`{}` is busy with {} in another run; try again when that run finishes",
                req.child_id, existing.model
            )));
        }
        let old = guard.remove(req.child_id);
        drop(guard);
        if let Some(old) = old.filter(|_| alive) {
            cleanup_child_entry(old).await;
        }
        Ok(None)
    }

    /// Complete one lease for `child_id` and apply `effective_lifeline` (`free_immediately`, `idle_ttl`, `wait_for_user`).
    #[cfg(test)]
    pub async fn finish_child(
        &self,
        child_id: &str,
        effective_lifeline: ChildLifelinePolicy,
    ) -> Option<ChildFinishOutcome> {
        self.finish_child_as(None, child_id, effective_lifeline, false)
            .await
    }

    /// Like [`Self::finish_child`], for the lease held by `owner`. With `failed`, the child is
    /// freed whatever its lifeline says (once its last lease ends) so the next task starts on a
    /// fresh server and an empty KV slot instead of reusing state a failed turn may have left.
    pub async fn finish_child_as(
        &self,
        owner: Option<&str>,
        child_id: &str,
        effective_lifeline: ChildLifelinePolicy,
        failed: bool,
    ) -> Option<ChildFinishOutcome> {
        let removed = {
            let mut guard = self.entries.lock().await;
            let entry = guard.get_mut(child_id)?;
            let pos = owner
                .and_then(|o| entry.owners.iter().position(|x| x == o))
                .or_else(|| entry.owners.len().checked_sub(1));
            if let Some(pos) = pos {
                entry.owners.remove(pos);
            }
            entry.dirty |= failed;
            if !entry.owners.is_empty() {
                return Some(ChildFinishOutcome::StillInUse);
            }
            let effective_lifeline = if entry.dirty {
                ChildLifelinePolicy::FreeImmediately
            } else {
                effective_lifeline
            };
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
            let reason = if entry.dirty {
                "error"
            } else {
                "free_immediately"
            };
            cleanup_child_entry(entry).await;
            return Some(ChildFinishOutcome::Released {
                model,
                reason: reason.to_string(),
            });
        }
        None
    }

    /// End every lease `owner` still holds (the run finished, failed or was interrupted without
    /// finishing its turn). A `failed` run frees those children whatever their lifeline says;
    /// otherwise each child follows its own lifeline. Returns `(child_id, model, reason)` for
    /// every child freed.
    pub async fn end_session(&self, owner: &str, failed: bool) -> Vec<(String, String, String)> {
        let doomed: Vec<(ChildEntry, &'static str)> = {
            let mut guard = self.entries.lock().await;
            let mut ids = Vec::new();
            for (id, entry) in guard.iter_mut() {
                let before = entry.owners.len();
                entry.owners.retain(|o| o != owner);
                if entry.owners.len() == before {
                    continue;
                }
                entry.dirty |= failed;
                entry.last_used = Instant::now();
                if entry.owners.is_empty()
                    && (entry.dirty || entry.lifeline == ChildLifelinePolicy::FreeImmediately)
                {
                    ids.push((
                        id.clone(),
                        if entry.dirty {
                            "error"
                        } else {
                            "free_immediately"
                        },
                    ));
                }
            }
            ids.into_iter()
                .filter_map(|(id, why)| guard.remove(&id).map(|e| (e, why)))
                .collect()
        };
        let mut released = Vec::with_capacity(doomed.len());
        for (entry, why) in doomed {
            let (id, model) = (entry.child_id.clone(), entry.model.clone());
            cleanup_child_entry(entry).await;
            released.push((id, model, why.to_string()));
        }
        released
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
                if !entry.owners.is_empty() {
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
                    .filter(|e| e.owners.is_empty())
                    .map(|_| vec![id.to_string()])
                    .unwrap_or_default(),
                None => guard
                    .iter()
                    .filter(|(_, e)| e.owners.is_empty())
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
    // A server wisp started dies with its process: asking it to erase and unload first only
    // adds round trips (each up to 5 s on a swapped-out server) before the kill.
    if let Some(server) = entry.managed.take() {
        server.stop().await;
        return;
    }
    let _ = entry.provider.erase_slot(entry.slot_id).await;
    let _ = entry.provider.unload_model(&entry.model).await;
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;

    use async_trait::async_trait;
    use tokio::sync::mpsc;
    use wisp_proto::{BackendKind, ModelClass, ModelProfile};

    use super::*;
    use crate::{ChatRequest, StreamEvent};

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

        async fn discover_models(&self) -> Result<Vec<ModelProfile>, InferenceError> {
            Ok(vec![ModelProfile {
                name: "child:0.6b".to_string(),
                backend: BackendKind::Mock,
                param_billions: 0.6,
                quantization: None,
                size_mib: 450,
                max_ctx_trained: Some(4096),
                served_ctx: None,
                ctx_mib_per_1k: None,
                fits_ctx: None,
                class: ModelClass::Micro,
                supports_tools: true,
            }])
        }

        async fn stream_chat(
            &self,
            _req: ChatRequest,
        ) -> Result<mpsc::Receiver<Result<StreamEvent, InferenceError>>, InferenceError> {
            let (_tx, rx) = mpsc::channel(1);
            Ok(rx)
        }

        async fn erase_slot(&self, slot_id: i32) -> Result<(), InferenceError> {
            if let Ok(mut g) = self.erased_slots.lock() {
                g.push(slot_id);
            }
            Ok(())
        }

        async fn unload_model(&self, model: &str) -> Result<(), InferenceError> {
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
                owner: "test",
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
                owner: "test",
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

    async fn acquire(
        mgr: &ChildLifecycleManager,
        owner: &str,
        life: ChildLifelinePolicy,
        prov: &Arc<dyn InferenceProvider>,
    ) -> Result<(), InferenceError> {
        let cfg = WispConfig::baseline();
        mgr.acquire_child(ChildAcquireRequest {
            owner,
            child_id: "role:w",
            role: "w",
            model: "child:0.6b",
            slot_id: 3,
            lifeline: life,
            config: &cfg,
            backend: None,
            provider: Arc::clone(prov),
        })
        .await
        .map(|_| ())
    }

    #[tokio::test]
    async fn a_failed_turn_frees_the_child_whatever_its_lifeline_says()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let (rec, slots, _models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);

        // A successful turn keeps a `wait_for_user` child warm...
        acquire(&mgr, "s1", ChildLifelinePolicy::WaitForUser, &prov).await?;
        let ok = mgr
            .finish_child_as(
                Some("s1"),
                "role:w",
                ChildLifelinePolicy::WaitForUser,
                false,
            )
            .await;
        assert!(matches!(ok, Some(ChildFinishOutcome::Waiting { .. })));

        // ...a failed one frees it, so the next task starts clean.
        acquire(&mgr, "s2", ChildLifelinePolicy::WaitForUser, &prov).await?;
        let failed = mgr
            .finish_child_as(Some("s2"), "role:w", ChildLifelinePolicy::WaitForUser, true)
            .await;
        assert!(
            matches!(&failed, Some(ChildFinishOutcome::Released { reason, .. }) if reason == "error"),
            "{failed:?}"
        );
        assert!(mgr.list_children().await.is_empty());
        assert_eq!(*slots.lock().map_err(|e| e.to_string())?, vec![3]);
        Ok(())
    }

    #[tokio::test]
    async fn a_failure_waits_for_the_other_subworkers_then_frees()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let (rec, _slots, _models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);
        acquire(&mgr, "a", ChildLifelinePolicy::WaitForUser, &prov).await?;
        acquire(&mgr, "b", ChildLifelinePolicy::WaitForUser, &prov).await?;

        let first = mgr
            .finish_child_as(Some("a"), "role:w", ChildLifelinePolicy::WaitForUser, true)
            .await;
        assert_eq!(first, Some(ChildFinishOutcome::StillInUse));
        assert_eq!(mgr.list_children().await.len(), 1);

        let last = mgr
            .finish_child_as(Some("b"), "role:w", ChildLifelinePolicy::WaitForUser, false)
            .await;
        assert!(matches!(last, Some(ChildFinishOutcome::Released { .. })));
        assert!(mgr.list_children().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn ending_a_session_frees_leases_it_never_finished()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let (rec, _slots, models) = RecordingProvider::new();
        let prov: Arc<dyn InferenceProvider> = Arc::new(rec);

        // Interrupted run: even a `wait_for_user` child is freed, not stuck as "in use".
        acquire(&mgr, "run1", ChildLifelinePolicy::WaitForUser, &prov).await?;
        assert!(mgr.reap_idle_and_pressure(true).await.is_empty());
        let freed = mgr.end_session("run1", true).await;
        assert_eq!(freed.len(), 1);
        assert_eq!(freed[0].2, "error");
        assert!(mgr.list_children().await.is_empty());

        // A run that ends cleanly leaves a warm child to its lifeline.
        acquire(&mgr, "run2", ChildLifelinePolicy::WaitForUser, &prov).await?;
        assert!(mgr.end_session("run2", false).await.is_empty());
        assert_eq!(mgr.list_children().await.len(), 1);

        // Another run's lease is untouched.
        acquire(&mgr, "run3", ChildLifelinePolicy::WaitForUser, &prov).await?;
        assert!(mgr.end_session("other", true).await.is_empty());
        assert_eq!(models.lock().map_err(|e| e.to_string())?.len(), 1);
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
            owner: "test",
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
            owner: "test",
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

    #[tokio::test]
    async fn a_switched_model_replaces_the_kept_child() -> Result<(), Box<dyn std::error::Error>> {
        let mgr = ChildLifecycleManager::new();
        let cfg = WispConfig::baseline();
        let provider = |url: &str| -> (Arc<dyn InferenceProvider>, ModelLog) {
            let (mut rec, _slots, models) = RecordingProvider::new();
            rec.base_url = url.to_string();
            (Arc::new(rec), models)
        };
        let (old, old_unloads) = provider("http://127.0.0.1:1");
        let (new, _) = provider("http://127.0.0.1:2");
        let req = |owner, model, provider: &Arc<dyn InferenceProvider>| ChildAcquireRequest {
            owner,
            child_id: "role:assistant",
            role: "assistant",
            model,
            slot_id: 0,
            lifeline: ChildLifelinePolicy::WaitForUser,
            config: &cfg,
            backend: None,
            provider: Arc::clone(provider),
        };
        mgr.acquire_child(req("a", "old", &old)).await?;

        // While another run still uses the old model, the switch is refused, not mixed up.
        let busy = mgr.acquire_child(req("b", "new", &new)).await;
        assert!(busy.is_err_and(|e| e.to_string().contains("busy")));

        mgr.finish_child("role:assistant", ChildLifelinePolicy::WaitForUser)
            .await;
        let acq = mgr.acquire_child(req("b", "new", &new)).await?;
        assert_eq!(acq.provider.base_url(), "http://127.0.0.1:2");
        assert_eq!(*old_unloads.lock().map_err(|e| e.to_string())?, vec!["old"]);
        Ok(())
    }
}
