//! Routing, scheduling, sampling, and lifecycle policy enums/structs.

use std::fmt;

use serde::{Deserialize, Serialize};

/// User-facing inference routing tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Low-latency tier for quick summaries, commit messages, and inline completions.
    Fast,
    /// Higher-capability tier for multi-step coding, patching, and verification.
    #[default]
    Think,
}

impl fmt::Display for ModelTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fast => f.write_str("fast"),
            Self::Think => f.write_str("think"),
        }
    }
}

/// Model capability bucket derived from parameter count and footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelClass {
    /// Tiny models up to ~2.5B parameters.
    Micro,
    /// Small quantized local models (~2.5B–6.5B parameters).
    Small,
    /// Medium local models (~6.5B–15B parameters).
    Medium,
    /// Large local models (>15B parameters).
    Large,
}

impl ModelClass {
    /// Classify a model from its estimated parameter count in billions.
    #[must_use]
    pub fn from_params_billions(params_b: f32) -> Self {
        if params_b <= 2.5 {
            Self::Micro
        } else if params_b <= 6.5 {
            Self::Small
        } else if params_b <= 15.0 {
            Self::Medium
        } else {
            Self::Large
        }
    }
}

impl fmt::Display for ModelClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Micro => f.write_str("micro"),
            Self::Small => f.write_str("small"),
            Self::Medium => f.write_str("medium"),
            Self::Large => f.write_str("large"),
        }
    }
}

/// Supported inference backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Standalone `llama.cpp` HTTP/UDS server (`llama-server`).
    #[default]
    LlamaCpp,
    /// Local or remote Ollama HTTP API (`/api/chat`, `/api/tags`).
    Ollama,
    /// Any OpenAI-compatible HTTP/HTTPS/UDS server (vLLM, LM Studio, llamafile, SGLang, OpenRouter, LiteLLM, OpenAI, etc.).
    OpenAi,
    /// Deterministic in-memory mock provider for tests and offline replay.
    Mock,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ollama => f.write_str("ollama"),
            Self::LlamaCpp => f.write_str("llama_cpp"),
            Self::OpenAi => f.write_str("openai"),
            Self::Mock => f.write_str("mock"),
        }
    }
}

/// Memory residency strategy for local models across `Fast` and `Think` tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyPolicy {
    /// Keep only a single lightest-viable model loaded across tiers.
    SingleModelOnly,
    /// Unload the inactive tier model before loading the other to avoid swap thrashing.
    SwapOnTierChange,
    /// Enough RAM headroom exists to keep both tier models warm simultaneously.
    CoResident,
}

impl fmt::Display for ResidencyPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingleModelOnly => f.write_str("single_model_only"),
            Self::SwapOnTierChange => f.write_str("swap_on_tier_change"),
            Self::CoResident => f.write_str("co_resident"),
        }
    }
}

/// Scheduling policy governing heavy tool/build jobs relative to active inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConcurrencyGate {
    /// Pause heavy builds/checks while inference is running.
    MutualExclusion,
    /// Allow light/throttled verification builds concurrently with capped job count.
    ThrottledConcurrent,
    /// Run bounded parallel builds alongside inference on high-core/high-RAM hosts.
    ParallelBudgeted,
}

impl fmt::Display for ConcurrencyGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MutualExclusion => f.write_str("mutual_exclusion"),
            Self::ThrottledConcurrent => f.write_str("throttled_concurrent"),
            Self::ParallelBudgeted => f.write_str("parallel_budgeted"),
        }
    }
}

/// Reasoning effort level requested for a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    /// Disable chain-of-thought thinking tokens completely.
    Off,
    /// Lightweight chain-of-thought reasoning.
    #[default]
    Low,
    /// Deep chain-of-thought reasoning for complex multi-file or architectural tasks.
    High,
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Low => f.write_str("low"),
            Self::High => f.write_str("high"),
        }
    }
}

/// Paired sampling configuration applied to an inference request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Sampling temperature.
    pub temperature: f32,
    /// Nucleus sampling probability cutoff.
    pub top_p: f32,
    /// Top-K token candidate limit.
    pub top_k: u32,
    /// Repetition / presence penalty.
    pub presence_penalty: f32,
    /// Optional `min_p` filter supported by `llama.cpp`.
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Optional `repeat_penalty` supported by `llama.cpp`.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// Optional generation token limit for the turn.
    pub max_tokens: Option<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.80,
            top_k: 20,
            presence_penalty: 1.5,
            min_p: None,
            repeat_penalty: None,
            max_tokens: None,
        }
    }
}

/// CPU core scheduling policy between `Think` and co-resident `Fast` subagents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentSchedulingMode {
    /// Reserve one physical core + SMT sibling(s) for concurrent `Fast` subagents.
    #[default]
    ReservedCoreConcurrent,
    /// Give `Think` all primary compute cores and serialize `Fast` + `Think` calls.
    SerializedCompute,
}

impl fmt::Display for SubagentSchedulingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReservedCoreConcurrent => f.write_str("reserved_core"),
            Self::SerializedCompute => f.write_str("serialized"),
        }
    }
}

/// Orchestrator delegation target role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DelegationRole {
    /// Lightweight `0.5B-1B` worker for triage, compaction, and leaf tasks.
    FastWorker,
    /// Primary high-capability model pinned to Slot 0.
    ThinkPrimary,
}

impl fmt::Display for DelegationRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FastWorker => f.write_str("fast_worker"),
            Self::ThinkPrimary => f.write_str("think_primary"),
        }
    }
}

/// Startup warm-up mode for pre-faulting mmap'd weights/n-gram pages and Slot 0 KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarmupMode {
    /// Pre-warm Slot 0 with the immutable system prompt and tool schemas (`max_tokens: 1`).
    #[default]
    Prefix,
    /// Send a minimal 1-token ping (`max_tokens: 1`) to fault hot pages into RAM.
    Ping,
    /// Disable automatic startup warm-up.
    Off,
}

impl fmt::Display for WarmupMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prefix => f.write_str("prefix"),
            Self::Ping => f.write_str("ping"),
            Self::Off => f.write_str("off"),
        }
    }
}

/// Overall machine workload preset governing OS vs inference core and RAM reserves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MachineProfile {
    /// Balanced desktop/laptop preset: reserves dedicated OS/Neovim/LSP cores and safe RAM headroom.
    #[default]
    DailyDriver,
    /// Dedicated AI inference host: uses all physical cores and lowers OS RAM reserve to minimum.
    PureAi,
    /// Low-power / heavy-multitasking preset: leaves extra OS cores and tighter context bounds.
    Eco,
}

impl MachineProfile {
    /// Explicit human-readable explanation of what this preset configures.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::DailyDriver => {
                "Balanced workstation/laptop default: reserves 1 physical core (+SMT) on >=6-core hosts for OS/editor/LSP, keeps >=1536-4096 MiB RAM free, caps model RAM at 65%, runs tools at nice 10, uses 1 daemon worker, and throttles concurrent builds."
            }
            Self::PureAi => {
                "Dedicated inference host: allocates all preferred physical cores (0 OS reserved), keeps a minimal 1024 MiB RAM reserve, allows up to 80% available RAM for models, boosts context >=16384 on >10 GiB RAM hosts, runs tools at normal priority (nice 0), and uses 2 daemon workers."
            }
            Self::Eco => {
                "Battery & cool-and-quiet mode: reserves up to 2 physical cores (>=6c) or 1 core (>=4c), keeps >=2048-6144 MiB RAM free, caps model RAM at 55% and context at 4096 tokens, runs tools at nice 10, and forces mutual exclusion between builds and inference."
            }
        }
    }
}

impl fmt::Display for MachineProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DailyDriver => f.write_str("daily_driver"),
            Self::PureAi => f.write_str("pure_ai"),
            Self::Eco => f.write_str("eco"),
        }
    }
}

/// Orchestration topology governing single-model vs coordinator + child execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrchestrationMode {
    /// Automatically delegate leaf/compaction tasks when a sidecar/child model fits RAM headroom.
    #[default]
    Auto,
    /// Run strictly on the primary active model with zero child offload or model swapping.
    SingleModel,
    /// Always run as a coordinator delegating leaf/role tasks to configured child workers.
    Orchestrator,
}

impl fmt::Display for OrchestrationMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::SingleModel => f.write_str("single_model"),
            Self::Orchestrator => f.write_str("orchestrator"),
        }
    }
}

/// Resource lifetime policy applied after an orchestrator child worker finishes a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChildLifelinePolicy {
    /// Immediately release KV slots, unload Ollama weights, and stop managed child servers.
    #[default]
    FreeImmediately,
    /// Keep the child warm in memory for `secs` waiting for follow-up tasks, then reap.
    IdleTtl {
        /// Idle seconds before reaping child resources.
        secs: u64,
    },
    /// Keep the child warm waiting for the user's next turn until released or under RAM pressure.
    WaitForUser,
}

impl fmt::Display for ChildLifelinePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FreeImmediately => f.write_str("free_immediately"),
            Self::IdleTtl { secs } => write!(f, "idle_ttl({secs}s)"),
            Self::WaitForUser => f.write_str("wait_for_user"),
        }
    }
}
