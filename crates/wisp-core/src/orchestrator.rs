//! Hierarchical orchestrator coordinating `Fast` (`0.5B-1B`) subagents and `Think` (`Slot 0`).

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;
use wisp_proto::{
    AdaptiveProfile, DelegationRole, ModelTier, OrchestrationMode, ReasoningEffort, SamplingParams,
    SubagentSchedulingMode,
};

use crate::config::RoleConfig;

use crate::context::budget::{
    ContextBudgeter, apply_compaction, deterministic_digest, split_for_compaction,
};
use crate::error::CoreError;
use crate::inference::{ChatMessage, ChatRequest, InferenceProvider, collect_stream_events};
use crate::router::{RouteDecision, TurnRouter, sampling_for_effort};
use crate::sysprobe::fast_available_ram_mib;

/// GBNF grammar constraining fast triage responses to a single compact JSON object.
pub const TRIAGE_GBNF_GRAMMAR: &str =
    r#"root ::= "{\"route\":\"" ("fast_leaf" | "think_low" | "think_high") "\"}" "#;

/// Resolved worker target and request parameters for a turn or subtask.
#[derive(Clone)]
pub struct WorkerAssignment {
    /// Delegation role (`FastWorker` vs `ThinkPrimary`).
    pub role: DelegationRole,
    /// Provider serving this worker.
    pub provider: Arc<dyn InferenceProvider>,
    /// Model identifier to invoke.
    pub model: String,
    /// Thread count for this worker (`subagent_threads` vs `inference_threads`).
    pub num_thread: usize,
    /// Slot ID to pin (`Some(0)`).
    pub id_slot: Option<i32>,
    /// Selected reasoning effort and paired sampling curve.
    pub decision: RouteDecision,
}

/// Routing topology and custom role configuration for [`Orchestrator`].
#[derive(Debug, Clone)]
pub struct OrchestratorPolicy {
    /// Primary KV cache slot ID.
    pub primary_slot: i32,
    /// Minimum available RAM (MiB) required to permit child delegation.
    pub min_avail_ram_mib: u64,
    /// Orchestration mode (`Auto`, `SingleModel`, `Orchestrator`).
    pub mode: OrchestrationMode,
    /// Named custom Lua/config roles.
    pub roles: BTreeMap<String, RoleConfig>,
}

/// Coordinates delegation between a fast `0.5B-1B` / named child workers and the primary `Think` model.
pub struct Orchestrator {
    think_provider: Arc<dyn InferenceProvider>,
    fast_provider: Option<Arc<dyn InferenceProvider>>,
    think_model: String,
    fast_model: Option<String>,
    profile: AdaptiveProfile,
    primary_slot: i32,
    min_avail_ram_mib: u64,
    mode: OrchestrationMode,
    roles: BTreeMap<String, RoleConfig>,
}

impl Orchestrator {
    /// Construct an orchestrator over the resolved `Think` and optional `Fast` sidecar providers.
    #[must_use]
    pub fn new(
        think_provider: Arc<dyn InferenceProvider>,
        fast_provider: Option<Arc<dyn InferenceProvider>>,
        think_model: String,
        fast_model: Option<String>,
        profile: AdaptiveProfile,
        primary_slot: i32,
        min_avail_ram_mib: u64,
    ) -> Self {
        Self::with_policy(
            think_provider,
            fast_provider,
            think_model,
            fast_model,
            profile,
            OrchestratorPolicy {
                primary_slot,
                min_avail_ram_mib,
                mode: OrchestrationMode::Auto,
                roles: BTreeMap::new(),
            },
        )
    }

    /// Construct an orchestrator with explicit [`OrchestratorPolicy`].
    #[must_use]
    pub fn with_policy(
        think_provider: Arc<dyn InferenceProvider>,
        fast_provider: Option<Arc<dyn InferenceProvider>>,
        think_model: String,
        fast_model: Option<String>,
        profile: AdaptiveProfile,
        policy: OrchestratorPolicy,
    ) -> Self {
        Self {
            think_provider,
            fast_provider,
            think_model,
            fast_model,
            profile,
            primary_slot: policy.primary_slot,
            min_avail_ram_mib: policy.min_avail_ram_mib,
            mode: policy.mode,
            roles: policy.roles,
        }
    }

    /// Active orchestration mode (`auto`, `single_model`, `orchestrator`).
    #[must_use]
    pub const fn mode(&self) -> OrchestrationMode {
        self.mode
    }

    /// Look up a named custom role specification if configured.
    #[must_use]
    pub fn role(&self, name: &str) -> Option<&RoleConfig> {
        self.roles.get(name)
    }

    /// Resolve a [`WorkerAssignment`] targeting a named custom role (`wisp.register_role`).
    #[must_use]
    pub fn assign_named_role(&self, name: &str) -> Option<WorkerAssignment> {
        let spec = self.roles.get(name)?;
        let use_fast = spec.tier == Some(ModelTier::Fast) && self.fast_worker_ready();
        let (role, provider, default_model, default_threads, default_slot) = if use_fast
            && let (Some(fp), Some(fm)) = (&self.fast_provider, self.fast_model.as_ref())
        {
            (
                DelegationRole::FastWorker,
                Arc::clone(fp),
                fm.clone(),
                self.profile.subagent_threads.max(1),
                0,
            )
        } else {
            (
                DelegationRole::ThinkPrimary,
                Arc::clone(&self.think_provider),
                self.think_model.clone(),
                self.profile.inference_threads.max(1),
                self.primary_slot,
            )
        };

        let effort = spec.reasoning_effort.unwrap_or(ReasoningEffort::Low);
        let mut sampling = sampling_for_effort(effort, spec.max_tokens);
        if let Some(temp) = spec.temperature {
            sampling.temperature = temp;
        }
        Some(WorkerAssignment {
            role,
            provider,
            model: spec.model.clone().unwrap_or(default_model),
            num_thread: spec.threads.unwrap_or(default_threads).max(1),
            id_slot: Some(default_slot),
            decision: RouteDecision {
                effort,
                sampling,
                delegate_fast: use_fast,
                ambiguous: false,
                reason: format!("custom role '{name}'"),
            },
        })
    }

    /// Return `true` when orchestration permits child delegation and RAM is healthy.
    #[must_use]
    pub fn fast_worker_ready(&self) -> bool {
        self.mode != OrchestrationMode::SingleModel
            && self.fast_provider.is_some()
            && self.fast_model.is_some()
            && fast_available_ram_mib() >= self.min_avail_ram_mib
    }

    /// Decide whether a turn should run on the `Fast` worker or `Think` primary model.
    pub async fn assign_turn(
        &self,
        prompt: &str,
        stdin_ctx: Option<&str>,
        has_lsp_diagnostics: bool,
        repair_attempt: u32,
        reasoning_override: Option<ReasoningEffort>,
        force_think: bool,
    ) -> WorkerAssignment {
        let mut decision = TurnRouter::route(
            prompt,
            stdin_ctx,
            has_lsp_diagnostics,
            repair_attempt,
            reasoning_override,
        );

        if self.mode == OrchestrationMode::SingleModel {
            decision.delegate_fast = false;
            decision.ambiguous = false;
            decision.reason = "single_model mode pinned to primary model".to_string();
            return WorkerAssignment {
                role: DelegationRole::ThinkPrimary,
                provider: Arc::clone(&self.think_provider),
                model: self.think_model.clone(),
                num_thread: self.profile.inference_threads.max(1),
                id_slot: Some(self.primary_slot),
                decision,
            };
        }

        // If heuristic confidence is low and a fast 0.5B-1B sidecar is ready, triage in ~100ms.
        if !force_think
            && decision.ambiguous
            && self.fast_worker_ready()
            && let Some(refined) = self.triage_with_fast(prompt, stdin_ctx).await
        {
            decision = refined;
        }

        if !force_think
            && decision.delegate_fast
            && self.fast_worker_ready()
            && let (Some(fast_prov), Some(fast_mod)) =
                (&self.fast_provider, self.fast_model.as_ref())
        {
            let threads = match self.profile.subagent_mode {
                SubagentSchedulingMode::ReservedCoreConcurrent => self.profile.subagent_threads,
                SubagentSchedulingMode::SerializedCompute => self.profile.inference_threads,
            };
            return WorkerAssignment {
                role: DelegationRole::FastWorker,
                provider: Arc::clone(fast_prov),
                model: fast_mod.clone(),
                num_thread: threads.max(1),
                id_slot: Some(0),
                decision,
            };
        }

        WorkerAssignment {
            role: DelegationRole::ThinkPrimary,
            provider: Arc::clone(&self.think_provider),
            model: self.think_model.clone(),
            num_thread: self.profile.inference_threads.max(1),
            id_slot: Some(self.primary_slot),
            decision,
        }
    }

    /// Compact older conversation turns using the `Fast` sidecar if available, else deterministic digest.
    pub async fn compact_if_needed(
        &self,
        budgeter: &ContextBudgeter,
        messages: &mut Vec<ChatMessage>,
        keep_recent: usize,
        force: bool,
    ) -> Option<(u32, u32, usize, bool)> {
        if !force && !budgeter.should_compact(messages) {
            return None;
        }
        let before = budgeter.estimate_tokens(messages);
        let (_, middle, _) = split_for_compaction(messages, keep_recent)?;

        let (summary, delegated_to_fast) = if !force && self.fast_worker_ready() {
            match self.summarize_with_fast(middle).await {
                Ok(text) if !text.trim().is_empty() => (text, true),
                _ => (deterministic_digest(middle), false),
            }
        } else {
            (deterministic_digest(middle), false)
        };

        let dropped = apply_compaction(messages, &summary, keep_recent);
        if dropped == 0 {
            return None;
        }
        let after = budgeter.estimate_tokens(messages);
        Some((before, after, dropped, delegated_to_fast))
    }

    async fn triage_with_fast(
        &self,
        prompt: &str,
        stdin_ctx: Option<&str>,
    ) -> Option<RouteDecision> {
        let fast_prov = self.fast_provider.as_ref()?;
        let fast_mod = self.fast_model.as_ref()?;

        let preview: String = prompt.chars().take(400).collect();
        let ctx_len = stdin_ctx.map_or(0, str::len);
        let req = ChatRequest {
            model: fast_mod.clone(),
            messages: Arc::from([
                ChatMessage::system(
                    "Classify coding task complexity. Output JSON {\"route\":\"fast_leaf|think_low|think_high\"}.",
                ),
                ChatMessage::user(format!("prompt: {preview}\ncontext_bytes: {ctx_len}")),
            ]),
            num_ctx: 1024,
            num_thread: self.profile.subagent_threads.max(1),
            keep_alive: None,
            id_slot: Some(0),
            cache_prompt: true,
            reasoning_effort: Some(ReasoningEffort::Off),
            preserve_thinking: false,
            sampling: SamplingParams {
                temperature: 0.1,
                top_p: 0.80,
                top_k: 20,
                presence_penalty: 1.2,
                min_p: None,
                repeat_penalty: None,
                max_tokens: Some(24),
            },
            tools: Arc::new(Vec::new()),
            tools_raw_json: None,
            tool_choice: None,
            response_format: None,
            grammar: Some(TRIAGE_GBNF_GRAMMAR.to_string()),
            stop: vec!["}".to_string()],
            chat_template_kwargs: std::collections::BTreeMap::new(),
        };

        let raw = collect_text(fast_prov.as_ref(), req).await.ok()?;
        let parsed: TriageOutput = serde_json::from_str(raw.trim()).ok()?;
        match parsed.route.as_str() {
            "fast_leaf" => Some(RouteDecision {
                effort: ReasoningEffort::Off,
                sampling: sampling_for_effort(ReasoningEffort::Off, Some(1024)),
                delegate_fast: true,
                ambiguous: false,
                reason: "fast subagent triage selected fast_leaf".to_string(),
            }),
            "think_high" => Some(RouteDecision {
                effort: ReasoningEffort::High,
                sampling: sampling_for_effort(ReasoningEffort::High, None),
                delegate_fast: false,
                ambiguous: false,
                reason: "fast subagent triage escalated to think_high".to_string(),
            }),
            _ => Some(RouteDecision {
                effort: ReasoningEffort::Low,
                sampling: sampling_for_effort(ReasoningEffort::Low, None),
                delegate_fast: false,
                ambiguous: false,
                reason: "fast subagent triage selected think_low".to_string(),
            }),
        }
    }

    async fn summarize_with_fast(&self, middle: &[ChatMessage]) -> Result<String, CoreError> {
        let fast_prov = self
            .fast_provider
            .as_ref()
            .ok_or_else(|| CoreError::Config("no fast provider configured".to_string()))?;
        let fast_mod = self
            .fast_model
            .as_ref()
            .ok_or_else(|| CoreError::Config("no fast model configured".to_string()))?;

        let digest_input = deterministic_digest(middle);
        let req = ChatRequest {
            model: fast_mod.clone(),
            messages: Arc::from([
                ChatMessage::system(
                    "Compress these agent turns into <=6 concise bullet points keeping exact file paths, symbols, and errors.",
                ),
                ChatMessage::user(digest_input),
            ]),
            num_ctx: 2048,
            num_thread: self.profile.subagent_threads.max(1),
            keep_alive: None,
            id_slot: Some(0),
            cache_prompt: true,
            reasoning_effort: Some(ReasoningEffort::Off),
            preserve_thinking: false,
            sampling: SamplingParams {
                temperature: 0.3,
                top_p: 0.85,
                top_k: 20,
                presence_penalty: 1.2,
                min_p: None,
                repeat_penalty: None,
                max_tokens: Some(220),
            },
            tools: Arc::new(Vec::new()),
            tools_raw_json: None,
            tool_choice: None,
            response_format: None,
            grammar: None,
            stop: Vec::new(),
            chat_template_kwargs: std::collections::BTreeMap::new(),
        };
        collect_text(fast_prov.as_ref(), req).await
    }
}

#[derive(Debug, Deserialize)]
struct TriageOutput {
    route: String,
}

async fn collect_text(
    provider: &dyn InferenceProvider,
    req: ChatRequest,
) -> Result<String, CoreError> {
    let rx = provider.stream_chat(req).await?;
    let collected = collect_stream_events(rx, |_| Ok(())).await?;
    Ok(collected.text)
}

#[cfg(test)]
mod tests {
    use wisp_proto::{
        BackendKind, ConcurrencyGate, ModelClass, ModelProfile, ResidencyPolicy, TokenBudget,
    };

    use super::*;
    use crate::inference::{MockProvider, MockTurn};

    fn test_profile() -> AdaptiveProfile {
        AdaptiveProfile {
            inference_threads: 5,
            subagent_threads: 2,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
            max_build_jobs: 2,
            max_num_ctx: 12288,
            max_tools_exposed: 6,
            residency_policy: ResidencyPolicy::CoResident,
            concurrency_gate: ConcurrencyGate::ThrottledConcurrent,
            token_budget: TokenBudget {
                system: 600,
                repo_map: 1000,
                target_ast: 2000,
                diagnostics: 800,
                history: 3000,
            },
            selected_fast_model: Some("qwen4:0.6b".to_string()),
            selected_think_model: Some("qwen4:35b-a3b".to_string()),
            notes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn delegates_leaf_tasks_and_compaction_to_fast_subagent()
    -> Result<(), Box<dyn std::error::Error>> {
        let fast_model = ModelProfile {
            name: "qwen4:0.6b".to_string(),
            backend: BackendKind::Mock,
            param_billions: 0.6,
            quantization: Some("Q4_K_M".to_string()),
            size_mib: 450,
            max_ctx_trained: Some(32768),
            class: ModelClass::Micro,
            supports_tools: true,
        };
        let fast = Arc::new(MockProvider::scripted(
            vec![fast_model],
            vec![MockTurn {
                chunks: vec!["- edited src/lib.rs cleanly".to_string()],
                ..MockTurn::default()
            }],
        ));
        let think = Arc::new(MockProvider::sample(vec!["ok".to_string()]));
        let orch = Orchestrator::new(
            think,
            Some(fast.clone()),
            "qwen4:35b-a3b".to_string(),
            Some("qwen4:0.6b".to_string()),
            test_profile(),
            0,
            128,
        );

        let leaf = orch
            .assign_turn("Write a commit message", None, false, 0, None, false)
            .await;
        assert_eq!(leaf.role, DelegationRole::FastWorker);
        assert_eq!(leaf.num_thread, 2);

        let complex = orch
            .assign_turn(
                "Refactor architecture across files",
                None,
                true,
                0,
                None,
                false,
            )
            .await;
        assert_eq!(complex.role, DelegationRole::ThinkPrimary);
        assert_eq!(complex.num_thread, 5);
        assert_eq!(complex.id_slot, Some(0));

        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("u1 with enough text to cross threshold"),
            ChatMessage::assistant("a1 with enough text", None, Vec::new()),
            ChatMessage::user("u2 with enough text"),
            ChatMessage::assistant("a2 with enough text", None, Vec::new()),
            ChatMessage::user("u3"),
        ];
        let budgeter = ContextBudgeter::new(1024, Some(10));
        let res = orch.compact_if_needed(&budgeter, &mut msgs, 2, false).await;
        assert!(res.is_some());
        let (_, _, dropped, used_fast) = res.ok_or("expected compaction")?;
        assert_eq!(dropped, 3);
        assert!(used_fast);
        assert_eq!(fast.recorded_requests()?.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn single_model_mode_forces_primary_model_without_child_triage()
    -> Result<(), Box<dyn std::error::Error>> {
        let fast = Arc::new(MockProvider::sample(vec!["nope".to_string()]));
        let think = Arc::new(MockProvider::sample(vec!["ok".to_string()]));
        let mut roles = BTreeMap::new();
        roles.insert(
            "reviewer".to_string(),
            RoleConfig {
                model: Some("custom-rev:7b".to_string()),
                reasoning_effort: Some(ReasoningEffort::High),
                ..RoleConfig::default()
            },
        );
        let orch = Orchestrator::with_policy(
            think,
            Some(fast.clone()),
            "qwen4:35b-a3b".to_string(),
            Some("qwen4:0.6b".to_string()),
            test_profile(),
            OrchestratorPolicy {
                primary_slot: 0,
                min_avail_ram_mib: 128,
                mode: OrchestrationMode::SingleModel,
                roles,
            },
        );

        assert!(!orch.fast_worker_ready());
        let leaf = orch
            .assign_turn("Write a commit message", None, false, 0, None, false)
            .await;
        assert_eq!(leaf.role, DelegationRole::ThinkPrimary);
        assert_eq!(leaf.model, "qwen4:35b-a3b");
        assert!(fast.recorded_requests()?.is_empty());

        let rev = orch.assign_named_role("reviewer").ok_or("missing role")?;
        assert_eq!(rev.model, "custom-rev:7b");
        assert_eq!(rev.decision.effort, ReasoningEffort::High);
        Ok(())
    }
}
