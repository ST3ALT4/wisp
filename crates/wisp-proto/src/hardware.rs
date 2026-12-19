//! Hardware topology, memory telemetry, model metadata, and adaptive execution profile types.

use serde::{Deserialize, Serialize};

use crate::policy::{BackendKind, ConcurrencyGate, ModelClass};

/// Live OS memory and page-cache pressure snapshot from `/proc/meminfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MemorySnapshot {
    /// Total installed physical RAM in MiB.
    pub total_mib: u64,
    /// Kernel `MemAvailable` estimate in MiB (includes reclaimable clean page cache).
    pub available_mib: u64,
    /// Truly unallocated free RAM (`MemFree`) in MiB.
    pub free_mib: u64,
    /// File-backed page cache (`Cached`) in MiB (e.g., SSD-mmap'd n-gram pages).
    pub cached_mib: u64,
    /// Used swap space (`SwapTotal - SwapFree`) in MiB.
    pub swap_used_mib: u64,
}

/// Hardware capabilities probed dynamically from the host system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostCapabilities {
    /// Operating system name (e.g., `linux`, `macos`, `windows`).
    pub os: String,
    /// CPU architecture (e.g., `x86_64`, `aarch64`).
    pub arch: String,
    /// Total logical CPU threads reported by the OS.
    pub logical_cpus: usize,
    /// Estimated physical CPU cores.
    pub physical_cores: usize,
    /// Preferred high-throughput compute cores for memory-bandwidth-bound LLM inference.
    pub preferred_inference_cores: usize,
    /// Logical CPU IDs reserved for primary `Think` inference compute cores.
    #[serde(default)]
    pub compute_cpu_ids: Vec<usize>,
    /// Logical CPU IDs reserved for `placement = "side"` model servers (1 core + SMT sibling).
    #[serde(default)]
    pub side_cpu_ids: Vec<usize>,
    /// Logical CPU IDs assigned to `wispd`, Neovim RPC, and spawned build/search tools.
    #[serde(default)]
    pub harness_cpu_ids: Vec<usize>,
    /// Logical CPU IDs strictly reserved for desktop OS, Neovim UI, and LSP (`daily_driver` / `eco`).
    #[serde(default)]
    pub os_cpu_ids: Vec<usize>,
    /// Mid-tier efficiency cores (hybrid E-cores) usable for prompt processing; excludes
    /// the slowest low-power tier, which only slows synchronized llama.cpp threads.
    #[serde(default)]
    pub efficiency_cpu_ids: Vec<usize>,
    /// Total physical RAM in MiB.
    pub total_ram_mib: u64,
    /// Live available physical RAM in MiB at probe time.
    pub available_ram_mib: u64,
    /// 1-minute OS load average (`0.0` if unsupported on target OS).
    pub load_avg_1m: f32,
    /// Detected SIMD instruction extensions relevant to CPU inference.
    pub simd_features: Vec<String>,
}

/// Inspected metadata for a locally available model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Backend model identifier (e.g., `qwen3.5:4b-q4_K_M`).
    pub name: String,
    /// Backend serving this model.
    pub backend: BackendKind,
    /// Estimated parameter count in billions (e.g., `1.5`, `4.0`, `7.0`).
    pub param_billions: f32,
    /// Quantization tag if reported by backend (e.g., `Q4_K_M`).
    pub quantization: Option<String>,
    /// Approximate on-disk / resident weight size in MiB.
    pub size_mib: u64,
    /// Maximum trained context window reported by backend, if known.
    pub max_ctx_trained: Option<u32>,
    /// Context the running server was started with (`llama-server -c`), if it reports one.
    /// This is what a request can actually use, whatever the host could fit.
    #[serde(default)]
    pub served_ctx: Option<u32>,
    /// Coarse capability bucket used for prompt and tool budgeting.
    pub class: ModelClass,
    /// Whether the model template advertises native tool calling.
    pub supports_tools: bool,
}

/// Token budget split enforced by the context packer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenBudget {
    /// Fixed prefix budget for system prompt and tool schemas.
    pub system: u32,
    /// Structural `tree-sitter` repository outline budget.
    pub repo_map: u32,
    /// Focused AST subtree and source span budget.
    pub target_ast: u32,
    /// LSP / compiler diagnostics and diff context budget.
    pub diagnostics: u32,
    /// Rolling turn history budget.
    pub history: u32,
}

impl TokenBudget {
    /// Total active prompt token ceiling across all sections.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.system + self.repo_map + self.target_ast + self.diagnostics + self.history
    }
}

/// Hardware- and model-adaptive execution profile computed by `wisp`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveProfile {
    /// Optimal thread count passed to the primary `Think` CPU inference backend.
    pub inference_threads: usize,
    /// Thread count for `placement = "side"` model servers.
    #[serde(default)]
    pub side_threads: usize,
    /// Maximum parallel jobs allowed for background build/check commands.
    pub max_build_jobs: usize,
    /// Maximum active `num_ctx` requested from the backend.
    pub max_num_ctx: u32,
    /// Maximum number of tool schemas exposed in a single step.
    pub max_tools_exposed: usize,
    /// Build-vs-inference concurrency gate.
    pub concurrency_gate: ConcurrencyGate,
    /// Active prompt section token budget.
    pub token_budget: TokenBudget,
    /// Model the governor sized the profile for (smallest that fits, or the configured one).
    pub selected_model: Option<String>,
    /// Human-readable rationale lines surfaced by `wisp doctor`.
    pub notes: Vec<String>,
}

/// Streaming and token-throughput telemetry for one inference turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceStats {
    /// Model used for this turn.
    pub model: String,
    /// Backend used for this turn.
    pub backend: BackendKind,
    /// Time to first non-empty output token in milliseconds.
    pub ttft_ms: u64,
    /// Prompt tokens evaluated by the backend.
    pub prompt_tokens: u32,
    /// Prompt prefill duration in milliseconds.
    pub prompt_eval_ms: u64,
    /// Output tokens generated by the backend.
    pub decode_tokens: u32,
    /// Output decode duration in milliseconds.
    pub decode_ms: u64,
    /// Prompt tokens served from KV prefix cache when reported by backend.
    pub cache_hit_tokens: Option<u32>,
}

impl InferenceStats {
    /// Compute decode throughput in tokens per second.
    #[must_use]
    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_ms == 0 || self.decode_tokens == 0 {
            return 0.0;
        }
        (f64::from(self.decode_tokens) * 1000.0) / (self.decode_ms as f64)
    }

    /// Compute prompt prefill throughput in tokens per second.
    #[must_use]
    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.prompt_eval_ms == 0 || self.prompt_tokens == 0 {
            return 0.0;
        }
        (f64::from(self.prompt_tokens) * 1000.0) / (self.prompt_eval_ms as f64)
    }

    /// Whole prompt size: evaluated tokens plus tokens served from the KV prefix cache.
    ///
    /// llama-server's `prompt_n` counts only the evaluated part, so on a warm cache
    /// `prompt_tokens` alone is far below what the prompt really occupies in the window.
    #[must_use]
    pub fn total_prompt_tokens(&self) -> u32 {
        self.prompt_tokens
            .saturating_add(self.cache_hit_tokens.unwrap_or(0))
    }
}
