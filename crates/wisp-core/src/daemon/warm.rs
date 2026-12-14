//! Keeping main's KV prefix warm.
//!
//! llama-server never expires a slot on a timer: once a request has prefilled the system prompt
//! and tool schemas, later turns reuse them until something evicts the slot (an erase under
//! memory pressure, an idle unload, a server restart, a model switch). So warmth is tracked by
//! those events, not by a TTL. A warm-up sends exactly the prefix the next run will send (see
//! `agent::build_main_prefix`), with `max_tokens: 1`, while the user is still typing.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use wisp_proto::{
    KvPrefixState, KvPrefixStatus, ReasoningEffort, SamplingParams, WarmRequest, WarmupMode,
};

use super::handlers::{role_switch_pending, setup_roles};
use super::runtime::DaemonRuntime;
use crate::agent::{PrefixInputs, assistant_tool_for, build_main_prefix, prefix_key};
use crate::error::CoreError;
use crate::inference::{ChatMessage, ChatRequest};
use crate::sysprobe::{compute_adaptive_profile, probe_host_for_config};

/// Prompts shorter than this say little about the prefill rate (fixed per-request overhead).
const MIN_RATE_TOKENS: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    Cold,
    Warming { key: u64, expected_ms: Option<u64> },
    Warm { key: u64, tokens: u32 },
}

#[derive(Debug)]
struct Inner {
    phase: Phase,
    since: Instant,
    last_cold: Option<String>,
    /// Prefill rate last measured on main (tokens/s), for the warm-up ETA.
    prefill_tps: Option<f64>,
    /// The session a client last warmed or ran; re-warmed after the slot is lost.
    last_target: Option<WarmRequest>,
}

/// What main's KV slot holds, as far as the daemon knows.
#[derive(Debug)]
pub(crate) struct WarmTracker {
    inner: Mutex<Inner>,
}

impl Default for WarmTracker {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner {
                phase: Phase::Cold,
                since: Instant::now(),
                last_cold: Some("not warmed yet".to_string()),
                prefill_tps: None,
                last_target: None,
            }),
        }
    }
}

impl WarmTracker {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        // The state is a few plain fields; a panic mid-update cannot leave it inconsistent.
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Snapshot for `Warm`, `Ping` and `Doctor`.
    pub(crate) fn status(&self) -> KvPrefixStatus {
        let g = self.lock();
        let age = g.since.elapsed();
        let (state, tokens, eta_secs) = match g.phase {
            Phase::Cold => (KvPrefixState::Cold, 0, None),
            Phase::Warming { expected_ms, .. } => (
                KvPrefixState::Warming,
                0,
                expected_ms.map(|ms| remaining_secs(ms, age)),
            ),
            Phase::Warm { tokens, .. } => (KvPrefixState::Warm, tokens, None),
        };
        KvPrefixStatus {
            state,
            age_secs: age.as_secs(),
            tokens,
            eta_secs,
            last_cold: g.last_cold.clone(),
        }
    }

    /// Seconds left of a running warm-up (`Some(None)` = running, no estimate yet).
    pub(crate) fn warming_eta(&self) -> Option<Option<u64>> {
        let g = self.lock();
        match g.phase {
            Phase::Warming { expected_ms, .. } => {
                Some(expected_ms.map(|ms| remaining_secs(ms, g.since.elapsed())))
            }
            _ => None,
        }
    }

    /// Claim a warm-up of `key`. `false` when the slot already holds it or a warm-up is running.
    fn begin(&self, key: u64, est_tokens: u32) -> bool {
        let mut g = self.lock();
        match g.phase {
            Phase::Warm { key: k, .. } if k == key => false,
            Phase::Warming { .. } => false,
            _ => {
                let expected_ms = g
                    .prefill_tps
                    .filter(|tps| *tps > 0.0)
                    .map(|tps| (f64::from(est_tokens) * 1000.0 / tps) as u64);
                g.phase = Phase::Warming { key, expected_ms };
                g.since = Instant::now();
                true
            }
        }
    }

    /// Whether the warm-up of `key` is still wanted (a run may have filled the slot meanwhile).
    fn still_wanted(&self, key: u64) -> bool {
        matches!(self.lock().phase, Phase::Warming { key: k, .. } if k == key)
    }

    /// The warm-up of `key` finished; `tokens` is the prompt size the server reported.
    fn finished(&self, key: u64, tokens: Option<u32>, took: Duration) {
        let mut g = self.lock();
        if !matches!(g.phase, Phase::Warming { key: k, .. } if k == key) {
            return; // the slot was lost (or refilled by a run) while this one ran
        }
        if let Some(n) = tokens.filter(|n| *n >= MIN_RATE_TOKENS)
            && took.as_millis() > 0
        {
            g.prefill_tps = Some(f64::from(n) / took.as_secs_f64());
        }
        g.phase = Phase::Warm {
            key,
            tokens: tokens.unwrap_or(0),
        };
        g.since = Instant::now();
    }

    /// The warm-up of `key` failed; the slot stays cold.
    fn failed(&self, key: u64, reason: String) {
        let mut g = self.lock();
        if matches!(g.phase, Phase::Warming { key: k, .. } if k == key) {
            g.phase = Phase::Cold;
            g.since = Instant::now();
            g.last_cold = Some(reason);
        }
    }

    /// A run finished on main's server and left the prefix `key` (plus its chat) in the slot.
    pub(crate) fn turn_done(&self, key: u64, tokens: u32, prefill: Option<(u32, f64)>) {
        let mut g = self.lock();
        if let Some((n, tps)) = prefill
            && n >= MIN_RATE_TOKENS
            && tps > 0.0
        {
            g.prefill_tps = Some(tps);
        }
        if !matches!(g.phase, Phase::Warm { key: k, .. } if k == key) {
            g.since = Instant::now();
        }
        g.phase = Phase::Warm { key, tokens };
    }

    /// Main's slot was emptied (`reason` is shown by `/doctor`).
    pub(crate) fn lost(&self, reason: &str) {
        let mut g = self.lock();
        if g.phase != Phase::Cold {
            g.since = Instant::now();
        }
        g.phase = Phase::Cold;
        g.last_cold = Some(reason.to_string());
    }

    /// Remember the session to re-warm after the slot is lost.
    pub(crate) fn set_target(&self, target: WarmRequest) {
        self.lock().last_target = Some(target);
    }

    /// The session last warmed or run, if any.
    pub(crate) fn target(&self) -> Option<WarmRequest> {
        self.lock().last_target.clone()
    }
}

fn remaining_secs(expected_ms: u64, elapsed: Duration) -> u64 {
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    expected_ms.saturating_sub(elapsed_ms).div_ceil(1000)
}

/// Spawn a background warm-up of `target` (no-op when it is already warm or warming).
///
/// The returned receiver resolves once the warm-up has claimed the slot or decided not to, so a
/// caller can report the state that follows (`warming`) instead of the one before (`cold`).
pub(crate) fn spawn_warm(
    rt: &Arc<DaemonRuntime>,
    target: WarmRequest,
) -> tokio::sync::oneshot::Receiver<()> {
    let (decided_tx, decided_rx) = tokio::sync::oneshot::channel();
    let rt = Arc::clone(rt);
    tokio::spawn(async move {
        // Dropping the sender on any early return also resolves the receiver.
        let mut decided = Some(decided_tx);
        if let Err(err) = ensure_warm_inner(&rt, &target, &mut decided).await {
            tracing::warn!(error = %err, cwd = %target.cwd, "KV prefix warm-up failed");
        }
    });
    decided_rx
}

/// [`spawn_warm`] without the task: returns when the warm-up is done (tests).
#[cfg(test)]
pub(crate) async fn ensure_warm(
    rt: &Arc<DaemonRuntime>,
    target: &WarmRequest,
) -> Result<(), CoreError> {
    ensure_warm_inner(rt, target, &mut None).await
}

/// Prefill main's slot with the prefix a run in `target.cwd` would send, unless it holds it.
///
/// Never switches models: if the requested roles need a different server, the next run loads
/// it (and pays the prefill then). `decided` is resolved once the slot is claimed or skipped.
async fn ensure_warm_inner(
    rt: &Arc<DaemonRuntime>,
    target: &WarmRequest,
    decided: &mut Option<tokio::sync::oneshot::Sender<()>>,
) -> Result<(), CoreError> {
    let mut cfg = rt.config.read().await.clone();
    if cfg.models.warmup == WarmupMode::Off {
        return Ok(());
    }
    rt.warm.set_target(target.clone());
    let lua_worker = rt
        .resolve_lua_worker_for_cwd(Path::new(&target.cwd), &mut cfg)
        .await?;
    if role_switch_pending(rt, &cfg, &target.roles).await? {
        tracing::debug!("warm-up skipped: the next run switches models");
        return Ok(());
    }
    let roles = setup_roles(rt, &mut cfg, &target.roles, &mut None).await?;
    let host = probe_host_for_config(&cfg);
    let profile = compute_adaptive_profile(&host, &roles.models, &cfg, None);
    let model = profile
        .selected_model
        .clone()
        .ok_or(CoreError::NoModelsAvailable)?;

    let (messages, tools, tools_raw_json, key) = if cfg.models.warmup == WarmupMode::Ping {
        // Only faults pages in; the prefix is left to the first run.
        (vec![ChatMessage::user("hi")], Vec::new(), None, None)
    } else {
        let built = build_main_prefix(&PrefixInputs {
            config: &cfg,
            profile: &profile,
            cwd: &target.cwd,
            read_only: target.read_only,
            assistant_tool: assistant_tool_for(&cfg),
            lua_worker: Some(&lua_worker),
        })
        .await;
        let prefix = built.prefix;
        let key = prefix_key(&prefix, &model, &cfg);
        // About 4 bytes per token: only for the ETA.
        let bytes =
            prefix.system_prompt().len() + prefix.tools_raw_json().map_or(0, |r| r.get().len());
        let claimed = rt
            .warm
            .begin(key, u32::try_from(bytes / 4).unwrap_or(u32::MAX));
        if let Some(tx) = decided.take() {
            // The receiver may have timed out and gone; nothing else waits on it.
            let _ = tx.send(());
        }
        if !claimed {
            return Ok(());
        }
        (
            vec![
                ChatMessage::system(prefix.system_prompt().to_string()),
                ChatMessage::user("ready"),
            ],
            prefix.tools().to_vec(),
            prefix.tools_raw_json(),
            Some(key),
        )
    };

    // Waits behind a running turn; a turn sent meanwhile waits behind this one and reuses it.
    let _permit = rt
        .gates
        .main
        .acquire()
        .await
        .map_err(|e| CoreError::Internal(format!("main gate closed: {e}")))?;
    if key.is_some_and(|k| !rt.warm.still_wanted(k)) {
        return Ok(());
    }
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
        tools: Arc::new(tools),
        tools_raw_json,
        tool_choice: None,
        response_format: None,
        grammar: None,
        stop: cfg.prompt.stop.clone(),
        chat_template_kwargs: cfg.prompt.chat_template_kwargs.clone(),
    };
    let started = Instant::now();
    match roles.main_provider.warmup(req).await {
        Ok(tokens) => {
            if let Some(k) = key {
                rt.warm.finished(k, tokens, started.elapsed());
            }
            tracing::info!(
                mode = %cfg.models.warmup,
                tokens = tokens.unwrap_or(0),
                ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                "KV prefix warm"
            );
            Ok(())
        }
        Err(err) => {
            if let Some(k) = key {
                rt.warm.failed(k, format!("warm-up failed: {err}"));
            }
            Err(err.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn begins_once_per_key_and_reports_eta_from_measured_rate() {
        let t = WarmTracker::default();
        assert_eq!(t.status().state, KvPrefixState::Cold);
        assert!(t.begin(1, 1000));
        assert!(!t.begin(1, 1000), "already warming");
        assert!(!t.begin(2, 1000), "one warm-up at a time");
        assert_eq!(t.warming_eta(), Some(None), "no rate measured yet");
        t.finished(1, Some(1000), Duration::from_secs(40));
        let st = t.status();
        assert_eq!((st.state, st.tokens), (KvPrefixState::Warm, 1000));
        assert!(!t.begin(1, 1000), "slot already holds it");

        // 25 tok/s measured: a 500-token prefix is expected to take 20 s.
        assert!(t.begin(2, 500));
        assert_eq!(t.warming_eta(), Some(Some(20)));
    }

    #[test]
    fn a_lost_slot_turns_cold_and_ignores_the_stale_warm_up() {
        let t = WarmTracker::default();
        assert!(t.begin(7, 100));
        t.lost("memory pressure");
        t.finished(7, Some(100), Duration::from_secs(1));
        let st = t.status();
        assert_eq!(st.state, KvPrefixState::Cold);
        assert_eq!(st.last_cold.as_deref(), Some("memory pressure"));
        assert!(t.begin(7, 100), "cold again, so warming is wanted");
    }

    #[test]
    fn a_run_fills_the_slot_and_cancels_a_queued_warm_up() {
        let t = WarmTracker::default();
        assert!(t.begin(3, 100));
        t.turn_done(3, 1500, Some((1200, 30.0)));
        assert!(!t.still_wanted(3));
        assert_eq!(t.status().tokens, 1500);
        t.failed(3, "late failure".to_string());
        assert_eq!(
            t.status().state,
            KvPrefixState::Warm,
            "a run's fill is not undone"
        );
    }
}
