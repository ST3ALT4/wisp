//! Role registry and default turn routing.
//!
//! Rust only provides the mechanism: every role (`main` plus each custom role) resolves to a
//! provider on its own model's backend. Which role runs a turn, and at what effort, is policy: the
//! default is `main`, and a Lua `on_route` hook can pick any registered role instead.

use std::collections::BTreeMap;
use std::sync::Arc;

use tokio::sync::Semaphore;
use wisp_proto::{AdaptiveProfile, ChildLifelinePolicy, ReasoningEffort, SamplingParams};

use crate::build_provider_for_backend;
use crate::config::{BackendConfig, SamplingProfilesConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::InferenceProvider;
use crate::inference::sampling::sampling_for_effort;

/// KV slot of a role's own server, which runs one role at a time.
const ROLE_SERVER_SLOT: i32 = 0;

/// Name of the role that runs every step unless Lua routes elsewhere.
pub const MAIN_ROLE: &str = "main";

/// Failed verifications after which effort escalates to `high` and a thinker assistant is
/// consulted. Lua `on_route` / `on_verify_fail` can override either.
pub const REPAIRS_BEFORE_ESCALATION: u32 = 2;

/// Daemon-wide permits that keep inference from oversubscribing the local CPU cores.
#[derive(Clone)]
pub struct InferenceGates {
    /// Main's compute cores: main, roles on main's server, and managed `placement = "main"` roles.
    pub main: Arc<Semaphore>,
    /// The reserved side core(s): managed `placement = "side"` roles.
    pub side: Arc<Semaphore>,
}

impl Default for InferenceGates {
    fn default() -> Self {
        Self {
            main: Arc::new(Semaphore::new(1)),
            side: Arc::new(Semaphore::new(1)),
        }
    }
}

/// A role resolved to a ready provider.
pub struct ResolvedRole {
    /// Role name.
    pub name: String,
    /// Provider serving this role's model.
    pub provider: Arc<dyn InferenceProvider>,
    /// Model identifier sent with each request.
    pub model: String,
    /// CPU threads hint for the request.
    pub threads: usize,
    /// KV cache slot to pin.
    pub id_slot: i32,
    /// Role default reasoning effort.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Role generation cap.
    pub max_tokens: Option<u32>,
    /// Role sampling temperature.
    pub temperature: Option<f32>,
    /// Role system prompt.
    pub system_prompt: Option<String>,
    /// What happens to an on-demand server after a turn.
    pub lifeline: ChildLifelinePolicy,
    /// Keep the server per `lifeline` even after a failed turn.
    pub keep_on_error: bool,
    /// Endpoint wisp starts on demand for this role (its own wisp-managed server), if any.
    pub on_demand: Option<BackendConfig>,
    /// Send this role's thinking back within a run (`preserve_thinking`).
    pub keep_thinking: bool,
    /// Served by main's server (same provider as `main`).
    pub on_main_server: bool,
    /// Permit taken around each request; `None` for remote or API servers.
    pub gate: Option<Arc<Semaphore>>,
}

/// Provider, model, and request parameters chosen for one turn.
#[derive(Clone)]
pub struct TurnAssignment {
    /// Role name running the turn.
    pub role: String,
    /// Provider serving the turn.
    pub provider: Arc<dyn InferenceProvider>,
    /// Model identifier.
    pub model: String,
    /// CPU threads hint.
    pub num_thread: usize,
    /// KV cache slot.
    pub id_slot: Option<i32>,
    /// Send thinking back with later steps (`preserve_thinking`); `false` keeps it out of history.
    pub keep_thinking: bool,
    /// Reasoning effort.
    pub effort: ReasoningEffort,
    /// Sampling parameters paired with `effort`.
    pub sampling: SamplingParams,
    /// Short rationale for events and logs.
    pub reason: String,
    /// Permit taken around the request; `None` for remote or API servers.
    pub gate: Option<Arc<Semaphore>>,
}

/// All roles of a run, resolved to providers.
pub struct RoleRegistry {
    main: ResolvedRole,
    custom: BTreeMap<String, ResolvedRole>,
    sampling: SamplingProfilesConfig,
}

impl RoleRegistry {
    /// Resolve `main` (on `main_provider`) and every custom role in `config.roles`.
    ///
    /// Roles on main's server share `main_provider`; roles on another server get their own
    /// provider, shared between roles that use the same server.
    ///
    /// # Errors
    /// Returns [`CoreError`] if a role's backend cannot be turned into a provider.
    pub fn build(
        config: &WispConfig,
        profile: &AdaptiveProfile,
        main_provider: Arc<dyn InferenceProvider>,
        main_model: String,
        gates: &InferenceGates,
    ) -> Result<Self, CoreError> {
        let main = ResolvedRole {
            name: MAIN_ROLE.to_string(),
            provider: Arc::clone(&main_provider),
            model: main_model.clone(),
            threads: profile.inference_threads.max(1),
            id_slot: config.models.primary_slot,
            reasoning_effort: config.roles.main_reasoning_effort,
            max_tokens: config.roles.main_max_tokens,
            temperature: None,
            system_prompt: None,
            lifeline: ChildLifelinePolicy::default(),
            keep_on_error: false,
            on_demand: None,
            keep_thinking: config.roles.main_keep_thinking.unwrap_or(true),
            on_main_server: true,
            gate: Some(Arc::clone(&gates.main)),
        };

        let mut providers: Vec<(BackendConfig, Arc<dyn InferenceProvider>)> = Vec::new();
        let mut custom = BTreeMap::new();
        for (name, spec) in &config.roles.custom {
            let own = spec
                .backend
                .as_ref()
                .filter(|ep| !ep.same_server(&config.backend));
            let (provider, threads, id_slot, on_demand, gate) = match own {
                None => (
                    Arc::clone(&main_provider),
                    profile.inference_threads.max(1),
                    config.models.primary_slot,
                    None,
                    Some(Arc::clone(&gates.main)),
                ),
                Some(ep) => {
                    let provider = match providers.iter().find(|(e, _)| e.same_server(ep)) {
                        Some((_, p)) => Arc::clone(p),
                        None => {
                            let p = build_provider_for_backend(ep)?;
                            providers.push((ep.clone(), Arc::clone(&p)));
                            p
                        }
                    };
                    let on_demand = ep.is_wisp_managed().then(|| ep.clone());
                    (
                        provider,
                        threads_for(ep, profile),
                        ROLE_SERVER_SLOT,
                        on_demand,
                        gate_for(ep, gates),
                    )
                }
            };
            let model = spec
                .model
                .clone()
                .or_else(|| own.and(spec.model_key.clone()))
                .unwrap_or_else(|| main_model.clone());
            custom.insert(
                name.clone(),
                ResolvedRole {
                    name: name.clone(),
                    provider,
                    model,
                    threads,
                    id_slot,
                    reasoning_effort: spec.reasoning_effort,
                    max_tokens: spec.max_tokens,
                    temperature: spec.temperature,
                    system_prompt: spec.system_prompt.clone(),
                    lifeline: spec.lifeline.unwrap_or_default(),
                    keep_on_error: spec.keep_on_error,
                    on_demand,
                    keep_thinking: spec.keep_thinking.unwrap_or(true),
                    on_main_server: own.is_none(),
                    gate,
                },
            );
        }
        Ok(Self {
            main,
            custom,
            sampling: config.sampling.clone(),
        })
    }

    /// The `main` role.
    #[must_use]
    pub const fn main(&self) -> &ResolvedRole {
        &self.main
    }

    /// Look up a role by name (`"main"` or a custom role).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ResolvedRole> {
        if name == MAIN_ROLE {
            Some(&self.main)
        } else {
            self.custom.get(name)
        }
    }

    /// Names of every role, `main` first.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        std::iter::once(MAIN_ROLE.to_string())
            .chain(self.custom.keys().cloned())
            .collect()
    }

    /// Build a turn assignment for `role` (see [`default_effort`] for the effort rule).
    #[must_use]
    pub fn assign(
        &self,
        role: &ResolvedRole,
        explicit_effort: Option<ReasoningEffort>,
        repair_attempt: u32,
    ) -> TurnAssignment {
        let effort = default_effort(explicit_effort, role.reasoning_effort, repair_attempt);
        let mut sampling = self.sampling_for(effort, role.max_tokens);
        if let Some(t) = role.temperature {
            sampling.temperature = t;
        }
        TurnAssignment {
            role: role.name.clone(),
            provider: Arc::clone(&role.provider),
            model: role.model.clone(),
            num_thread: role.threads,
            id_slot: Some(role.id_slot),
            keep_thinking: role.keep_thinking,
            effort,
            sampling,
            reason: format!("role {} (effort {effort})", role.name),
            gate: role.gate.clone(),
        }
    }

    /// Sampling curve for `effort` with the configured Lua `sampling` overrides.
    #[must_use]
    pub fn sampling_for(&self, effort: ReasoningEffort, max_tokens: Option<u32>) -> SamplingParams {
        sampling_for_effort(effort, max_tokens, &self.sampling)
    }
}

/// Permit a model on its own endpoint waits for: a server wisp runs here competes for local
/// cores (side or main), a remote one does not.
pub(crate) fn gate_for(ep: &BackendConfig, gates: &InferenceGates) -> Option<Arc<Semaphore>> {
    match (ep.is_wisp_managed(), ep.llama.side) {
        (true, true) => Some(Arc::clone(&gates.side)),
        (true, false) => Some(Arc::clone(&gates.main)),
        (false, _) => None,
    }
}

/// CPU threads hint for a model on its own endpoint (side placement gets the side cores).
pub(crate) fn threads_for(ep: &BackendConfig, profile: &AdaptiveProfile) -> usize {
    let threads = if ep.llama.side {
        profile.side_threads
    } else {
        ep.llama.threads.unwrap_or(profile.inference_threads)
    };
    threads.max(1)
}

/// Default reasoning effort: explicit override, then the role's setting, then `high` once
/// verification has failed twice, otherwise `low`. Lua `on_route` can override any of it.
#[must_use]
pub fn default_effort(
    explicit: Option<ReasoningEffort>,
    role: Option<ReasoningEffort>,
    repair_attempt: u32,
) -> ReasoningEffort {
    explicit
        .or(role)
        .unwrap_or(if repair_attempt >= REPAIRS_BEFORE_ESCALATION {
            ReasoningEffort::High
        } else {
            ReasoningEffort::Low
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RoleConfig;
    use crate::inference::MockProvider;
    use wisp_proto::{BackendKind, ConcurrencyGate};

    fn profile() -> AdaptiveProfile {
        AdaptiveProfile {
            inference_threads: 6,
            side_threads: 2,
            max_build_jobs: 1,
            max_num_ctx: 8192,
            max_tools_exposed: 8,
            concurrency_gate: ConcurrencyGate::MutualExclusion,
            token_budget: wisp_proto::TokenBudget {
                system: 500,
                repo_map: 1000,
                target_ast: 2000,
                diagnostics: 800,
                history: 2000,
            },
            selected_model: None,
            notes: Vec::new(),
        }
    }

    #[test]
    fn effort_rule_prefers_explicit_then_role_then_repair() {
        use ReasoningEffort::{High, Low, Off};
        assert_eq!(default_effort(Some(Off), Some(High), 5), Off);
        assert_eq!(default_effort(None, Some(Off), 5), Off);
        assert_eq!(default_effort(None, None, 2), High);
        assert_eq!(default_effort(None, None, 0), Low);
    }

    #[test]
    fn own_endpoints_wait_on_the_cores_they_run_on() -> Result<(), Box<dyn std::error::Error>> {
        let gates = InferenceGates::default();
        let mut ep = BackendConfig::primary_default();
        ep.url = None;
        ep.llama.model = Some("/m/a.gguf".to_string());
        assert!(ep.is_wisp_managed());

        ep.llama.side = true;
        let side = gate_for(&ep, &gates).ok_or("side gate")?;
        assert!(Arc::ptr_eq(&side, &gates.side));
        assert_eq!(threads_for(&ep, &profile()), 2);

        ep.llama.side = false;
        ep.llama.threads = Some(4);
        let main = gate_for(&ep, &gates).ok_or("main gate")?;
        assert!(Arc::ptr_eq(&main, &gates.main));
        assert_eq!(threads_for(&ep, &profile()), 4);

        // A server wisp does not run (another machine, an OpenAI-compatible API) needs no permit.
        let mut remote = BackendConfig::primary_default();
        remote.kind = BackendKind::OpenAi;
        remote.url = Some("http://100.64.0.12:8000/v1".to_string());
        assert!(!remote.is_wisp_managed());
        assert!(
            gate_for(&remote, &gates).is_none(),
            "remote servers use no local cores"
        );
        Ok(())
    }

    #[test]
    fn roles_get_their_own_backend_provider() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        let mut tower = BackendConfig::primary_default();
        tower.kind = BackendKind::OpenAi;
        tower.url = Some("http://100.64.0.12:8000/v1".to_string());
        tower.model = Some("qwen-32b".to_string());
        cfg.roles.custom.insert(
            "reviewer".to_string(),
            RoleConfig {
                model_key: Some("big".to_string()),
                backend: Some(tower),
                model: Some("qwen-32b".to_string()),
                reasoning_effort: Some(ReasoningEffort::High),
                ..RoleConfig::default()
            },
        );
        cfg.roles.custom.insert(
            "quick".to_string(),
            RoleConfig {
                model_key: Some("small".to_string()),
                reasoning_effort: Some(ReasoningEffort::Off),
                ..RoleConfig::default()
            },
        );
        let managed = |file: &str, url: &str, side: bool| {
            let mut ep = BackendConfig::primary_default();
            ep.url = Some(url.to_string());
            ep.llama.model = Some(file.to_string());
            ep.llama.side = side;
            ep
        };
        for (name, ep) in [
            (
                "helper",
                managed("/m/tiny.gguf", "http://127.0.0.1:18081", false),
            ),
            (
                "sider",
                managed("/m/tiny2.gguf", "http://127.0.0.1:18082", true),
            ),
        ] {
            cfg.roles.custom.insert(
                name.to_string(),
                RoleConfig {
                    model_key: Some(name.to_string()),
                    backend: Some(ep),
                    ..RoleConfig::default()
                },
            );
        }
        let main: Arc<dyn InferenceProvider> = Arc::new(MockProvider::sample(vec![]));
        let gates = InferenceGates::default();
        let reg = RoleRegistry::build(&cfg, &profile(), main, "small".to_string(), &gates)?;
        let gate_is = |role: &str, want: Option<&Arc<Semaphore>>| -> Result<bool, String> {
            let r = reg.get(role).ok_or_else(|| role.to_string())?;
            Ok(match (r.gate.as_ref(), want) {
                (Some(g), Some(w)) => Arc::ptr_eq(g, w),
                (None, None) => true,
                _ => false,
            })
        };
        // Same cores as main -> main's permit; reserved side core -> side permit; remote -> none.
        assert!(gate_is("main", Some(&gates.main))?);
        assert!(gate_is("quick", Some(&gates.main))?);
        assert!(gate_is("helper", Some(&gates.main))?);
        assert!(gate_is("sider", Some(&gates.side))?);
        assert!(gate_is("reviewer", None)?);
        assert!(reg.get("helper").ok_or("helper")?.on_demand.is_some());

        assert_eq!(
            reg.names(),
            vec!["main", "helper", "quick", "reviewer", "sider"]
        );
        let reviewer = reg.get("reviewer").ok_or("reviewer")?;
        assert_eq!(reviewer.provider.kind(), BackendKind::OpenAi);
        assert_eq!(reviewer.provider.base_url(), "http://100.64.0.12:8000/v1");
        assert_eq!(reviewer.model, "qwen-32b");
        assert!(reviewer.on_demand.is_none());
        let a = reg.assign(reviewer, None, 0);
        assert_eq!(a.effort, ReasoningEffort::High);

        let quick = reg.get("quick").ok_or("quick")?;
        assert_eq!(quick.provider.kind(), BackendKind::Mock);
        assert_eq!(quick.model, "small");
        assert_eq!(reg.assign(quick, None, 3).effort, ReasoningEffort::Off);
        assert_eq!(
            reg.assign(reg.main(), None, 3).effort,
            ReasoningEffort::High
        );
        Ok(())
    }
}
