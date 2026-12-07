//! Shared wire protocol, hardware telemetry, and adaptive profile types for `wisp`.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current wire protocol version spoken between `wisp` clients and `wispd`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Maximum NDJSON line size accepted over the daemon socket (1 MiB).
pub const MAX_RPC_LINE_BYTES: usize = 1024 * 1024;

/// Errors returned when parsing or validating protocol payloads.
#[derive(Debug, Error)]
pub enum ProtoError {
    /// Failed to serialize or deserialize JSON wire data.
    #[error("json protocol error: {0}")]
    Json(#[from] serde_json::Error),

    /// Protocol version mismatch between client and daemon.
    #[error("protocol version mismatch: expected {expected}, got {found}")]
    VersionMismatch {
        /// Expected protocol version.
        expected: u32,
        /// Received protocol version.
        found: u32,
    },
}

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

/// Supported local inference backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Local Ollama HTTP API (`127.0.0.1:11434`).
    Ollama,
    /// Standalone `llama.cpp` HTTP server (`llama-server`).
    #[default]
    LlamaCpp,
    /// Deterministic in-memory mock provider for tests and offline replay.
    Mock,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ollama => f.write_str("ollama"),
            Self::LlamaCpp => f.write_str("llama_cpp"),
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

/// LSP or editor diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditorDiagnosticSeverity {
    /// Compiler or static analysis error.
    #[default]
    Error,
    /// Compiler or linter warning.
    Warn,
    /// Informational diagnostic.
    Info,
    /// Style or optimization hint.
    Hint,
}

/// Single diagnostic reported by an editor or LSP bridge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditorDiagnostic {
    /// Workspace-relative or absolute file path.
    pub file: String,
    /// 1-based start line number.
    pub line: u32,
    /// 1-based start column number.
    pub col: u32,
    /// Diagnostic severity level.
    pub severity: EditorDiagnosticSeverity,
    /// Concise diagnostic message.
    pub message: String,
    /// Diagnostic source (e.g., `rust-analyzer`, `lua_ls`).
    pub source: Option<String>,
}

/// 1-based visual or range selection inside an editor buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditorSelection {
    /// Start line (1-based).
    pub start_line: u32,
    /// Start column (1-based).
    pub start_col: u32,
    /// End line (1-based).
    pub end_line: u32,
    /// End column (1-based).
    pub end_col: u32,
}

/// Capabilities supported by a connected IDE adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IdeCapabilities {
    /// Adapter can review and apply hunk-level diffs inside open buffers.
    pub diff_review: bool,
    /// Adapter can prompt the user interactively for diff or shell approvals.
    pub approval_prompt: bool,
    /// Adapter can provide live LSP/editor diagnostics.
    pub diagnostics: bool,
    /// Adapter can reload open buffers after on-disk edits.
    pub buffer_reload: bool,
}

/// Editor-agnostic context snapshot extracted from the connected IDE.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EditorSnapshot {
    /// Connected IDE adapter name (e.g., `nvim`).
    pub ide_name: String,
    /// Editor workspace directory.
    pub cwd: String,
    /// Active buffer path, if attached to a file.
    pub active_file: Option<String>,
    /// Language/filetype identifier (e.g., `rust`, `lua`).
    pub language_id: Option<String>,
    /// Current 1-based cursor line.
    pub cursor_line: u32,
    /// Current 1-based cursor column, if known.
    #[serde(default)]
    pub cursor_col: Option<u32>,
    /// Active visual selection range, if any.
    pub selection: Option<EditorSelection>,
    /// Selected text snippet when a visual selection is active.
    pub selected_text: Option<String>,
    /// Relevant LSP diagnostics scoped near the cursor or active file.
    #[serde(default)]
    pub diagnostics: Vec<EditorDiagnostic>,
}

/// Hunk-level edit proposal sent to an IDE adapter for review/application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    /// Target file path.
    pub file: String,
    /// 1-based starting line in the original file.
    pub start_line: u32,
    /// Original lines expected at the anchor.
    pub old_lines: Vec<String>,
    /// Replacement lines proposed by the agent.
    pub new_lines: Vec<String>,
    /// Short explanation shown in the diff header.
    pub rationale: String,
}

/// Live status of a warm or managed orchestrator child worker inside `wispd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildStatus {
    /// Unique logical child identifier (e.g., `fast_sidecar`, `role:reviewer`).
    pub child_id: String,
    /// Role handled by this child worker.
    pub role: String,
    /// Active model identifier.
    pub model: String,
    /// Endpoint URL (`http://...` or `unix:///...`).
    pub endpoint: String,
    /// Configured resource lifeline policy.
    pub lifeline: ChildLifelinePolicy,
    /// OS process ID if spawned and managed directly by `wisp`.
    pub managed_pid: Option<u32>,
    /// Whether the child is currently retained waiting for user input/next turn.
    pub waiting_for_user: bool,
    /// Seconds elapsed since this child last completed a turn.
    pub idle_secs: u64,
}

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
    /// Logical CPU IDs reserved for concurrent `Fast` subagent workers (e.g., 1 core + sibling).
    #[serde(default)]
    pub subagent_cpu_ids: Vec<usize>,
    /// Logical CPU IDs assigned to `wispd`, Neovim RPC, and spawned build/search tools.
    #[serde(default)]
    pub harness_cpu_ids: Vec<usize>,
    /// Logical CPU IDs strictly reserved for desktop OS, Neovim UI, and LSP (`daily_driver` / `eco`).
    #[serde(default)]
    pub os_cpu_ids: Vec<usize>,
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
    /// Thread count allocated to a co-resident `Fast` subagent server.
    #[serde(default)]
    pub subagent_threads: usize,
    /// Scheduling policy governing `Fast` subagent vs `Think` core allocation.
    #[serde(default)]
    pub subagent_mode: SubagentSchedulingMode,
    /// Maximum parallel jobs allowed for background build/check commands.
    pub max_build_jobs: usize,
    /// Maximum active `num_ctx` requested from the backend.
    pub max_num_ctx: u32,
    /// Maximum number of tool schemas exposed in a single step.
    pub max_tools_exposed: usize,
    /// Model residency policy derived from live RAM headroom.
    pub residency_policy: ResidencyPolicy,
    /// Build-vs-inference concurrency gate.
    pub concurrency_gate: ConcurrencyGate,
    /// Active prompt section token budget.
    pub token_budget: TokenBudget,
    /// Auto-selected model for the `Fast` tier, if any local model is available.
    pub selected_fast_model: Option<String>,
    /// Auto-selected model for the `Think` tier, if any local model is available.
    pub selected_think_model: Option<String>,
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
}

/// Parameters for a single-turn streaming `ask` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskRequest {
    /// User prompt text.
    pub prompt: String,
    /// Optional piped stdin context (e.g., git diff or compiler output).
    pub stdin_context: Option<String>,
    /// Requested routing tier.
    pub tier: ModelTier,
    /// Explicit model override bypassing tier routing.
    pub model_override: Option<String>,
    /// Working directory where the request originated.
    pub cwd: String,
}

/// Parameters for a multi-turn, tool-using `wisp run` agent request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRequest {
    /// User goal or coding instruction.
    pub prompt: String,
    /// Optional piped stdin context.
    pub stdin_context: Option<String>,
    /// Working directory where the request originated.
    pub cwd: String,
    /// Optional Neovim RPC listen socket (`$NVIM` or `--nvim-socket`).
    pub nvim_socket: Option<String>,
    /// Optional generic IDE RPC socket overriding `nvim_socket` when set.
    #[serde(default)]
    pub ide_socket: Option<String>,
    /// Optional explicit tier override (`fast` or `think`).
    pub tier: Option<ModelTier>,
    /// Explicit model override bypassing orchestrator tier routing.
    pub model_override: Option<String>,
    /// Optional reasoning effort override.
    pub reasoning_override: Option<ReasoningEffort>,
    /// Optional explicit orchestration mode (`auto`, `single_model`, `orchestrator`).
    #[serde(default)]
    pub orchestration_mode: Option<OrchestrationMode>,
    /// Optional child lifeline override (`free_immediately`, `idle_ttl`, `wait_for_user`).
    #[serde(default)]
    pub child_lifeline: Option<ChildLifelinePolicy>,
    /// Optional custom Lua harness name or script path (`--harness`).
    #[serde(default)]
    pub harness: Option<String>,
    /// Automatically apply edits and safe commands without confirmation prompts.
    pub auto_approve: bool,
    /// Maximum agent tool-loop steps before terminating.
    pub max_steps: u32,
}

/// Summary metadata for a stored session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    /// Unique session ID (UUIDv4).
    pub id: String,
    /// Working directory associated with the session.
    pub cwd: String,
    /// Model tier used when starting the session.
    pub tier: ModelTier,
    /// Resolved model name.
    pub model: String,
    /// Short session title derived from the initial prompt.
    pub title: String,
    /// Unix epoch timestamp in seconds.
    pub created_at: i64,
}

/// Diagnostic snapshot returned by `wisp doctor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    /// Live probed hardware capabilities.
    pub host: HostCapabilities,
    /// Configured backend kind.
    pub backend: BackendKind,
    /// Configured backend base URL.
    pub backend_url: String,
    /// Whether the backend responded to discovery.
    pub backend_reachable: bool,
    /// Optional diagnostic message if backend is unreachable.
    pub backend_error: Option<String>,
    /// Discovered local models sorted from smallest to largest.
    pub models: Vec<ModelProfile>,
    /// Computed hardware- and model-adaptive profile.
    pub profile: AdaptiveProfile,
}

/// Daemon status snapshot returned by `wisp ping`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    /// Daemon process ID.
    pub pid: u32,
    /// Resident set size of the daemon in MiB (`0.0` if unavailable on OS).
    pub rss_mib: f64,
    /// Socket path where the daemon is listening.
    pub socket_path: String,
    /// Protocol version supported by the daemon.
    pub protocol_version: u32,
    /// Daemon uptime in seconds.
    pub uptime_secs: u64,
    /// Latest host probe snapshot.
    pub host: HostCapabilities,
    /// Active adaptive profile.
    pub profile: AdaptiveProfile,
}

/// Structured event emitted into the session stream and persisted for deterministic replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    /// Emitted when a new session starts.
    SessionStarted {
        /// Unique session ID.
        session_id: String,
        /// Active routing tier.
        tier: ModelTier,
        /// Selected model identifier.
        model: String,
        /// Working directory.
        cwd: String,
    },
    /// Emitted once adaptive hardware/model constraints have been resolved for the turn.
    ProfileComputed {
        /// Unique session ID.
        session_id: String,
        /// Computed adaptive profile used for execution.
        profile: AdaptiveProfile,
    },
    /// Emitted when the orchestrator routes a turn or subtask to `Fast` vs `Think`.
    Delegated {
        /// Unique session ID.
        session_id: String,
        /// Target worker role.
        role: DelegationRole,
        /// Selected model identifier.
        model: String,
        /// Selected reasoning effort level.
        reasoning: ReasoningEffort,
        /// Short routing rationale.
        reason: String,
    },
    /// Streamed internal reasoning/thinking token delta.
    ReasoningDelta {
        /// Unique session ID.
        session_id: String,
        /// Incremental UTF-8 reasoning text.
        text: String,
    },
    /// Streamed text token delta produced by the inference backend.
    TokenDelta {
        /// Unique session ID.
        session_id: String,
        /// Incremental UTF-8 token text.
        text: String,
    },
    /// Emitted when a structured tool call has been parsed from the model stream.
    ToolCallObserved {
        /// Unique session ID.
        session_id: String,
        /// Backend tool call ID.
        call_id: String,
        /// Tool function name.
        name: String,
        /// Raw JSON arguments string.
        arguments_json: String,
    },
    /// Emitted when a diff-first edit proposal is prepared or applied.
    EditProposed {
        /// Unique session ID.
        session_id: String,
        /// Target file path.
        file: String,
        /// Number of `SEARCH`/`REPLACE` hunks.
        hunks: usize,
        /// Whether the hunks were applied (`true`) or pending/rejected (`false`).
        applied: bool,
        /// Concise diff summary.
        summary: String,
    },
    /// Emitted after executing a tool and compacting/truncating its output.
    ToolResult {
        /// Unique session ID.
        session_id: String,
        /// Matching tool call ID.
        call_id: String,
        /// Tool name.
        name: String,
        /// Whether output was truncated by the compactor.
        truncated: bool,
        /// Concise tool result summary.
        summary: String,
    },
    /// Emitted when rolling context compaction summarizes older turns.
    ContextCompacted {
        /// Unique session ID.
        session_id: String,
        /// Estimated token count before compaction.
        before_tokens: u32,
        /// Estimated token count after compaction.
        after_tokens: u32,
        /// Number of historical messages compacted.
        dropped_turns: usize,
        /// Whether summarization was offloaded to the `Fast` sidecar model.
        delegated_to_fast: bool,
    },
    /// Emitted when the memory watchdog detects low `MemAvailable` and trims context/slots.
    MemoryPressure {
        /// Active session ID if applicable.
        session_id: Option<String>,
        /// Live available RAM in MiB.
        available_ram_mib: u64,
        /// Configured minimum reserve threshold in MiB.
        threshold_mib: u64,
        /// Remediation action taken.
        action_taken: String,
    },
    /// Emitted when an orchestrator child model or server is acquired/started.
    ChildSpawned {
        /// Unique session ID.
        session_id: String,
        /// Logical child identifier.
        child_id: String,
        /// Role assigned to this child.
        role: String,
        /// Model served by this child.
        model: String,
        /// OS PID if `wisp` spawned and manages the child server process.
        managed_pid: Option<u32>,
    },
    /// Emitted when a finished child stays resident (`idle_ttl` or `wait_for_user`).
    ChildWaiting {
        /// Unique session ID.
        session_id: String,
        /// Logical child identifier.
        child_id: String,
        /// Model served by this child.
        model: String,
        /// Active lifeline policy retaining the child.
        lifeline: ChildLifelinePolicy,
    },
    /// Emitted when child model/server resources are released back to the OS.
    ChildReleased {
        /// Unique session ID.
        session_id: String,
        /// Logical child identifier.
        child_id: String,
        /// Model that was unloaded or stopped.
        model: String,
        /// Human-readable release trigger (`free_immediately`, `idle_ttl`, `user_released`, `memory_pressure`).
        reason: String,
    },
    /// Emitted when inference finishes for a turn.
    InferenceCompleted {
        /// Unique session ID.
        session_id: String,
        /// Token and timing statistics.
        stats: InferenceStats,
    },
    /// Emitted cleanly at session completion.
    SessionFinished {
        /// Unique session ID.
        session_id: String,
    },
    /// Emitted when a non-fatal or terminal error occurs.
    Error {
        /// Unique session ID if available.
        session_id: Option<String>,
        /// Human-readable error message.
        message: String,
    },
}

/// RPC method dispatched by `wisp` clients to `wispd`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", content = "params", rename_all = "snake_case")]
pub enum RpcMethod {
    /// Check daemon health, latency, and RSS.
    Ping,
    /// Run live host probe + backend model discovery + adaptive policy report.
    Doctor,
    /// Execute a streaming `ask` turn.
    Ask(AskRequest),
    /// Execute a multi-turn, tool-using agent loop (`wisp run`).
    Run(RunRequest),
    /// Hot-reload `wisp.conf` and Lua scripts inside the running daemon.
    ReloadLua,
    /// List or search recorded sessions.
    ListSessions {
        /// Optional full-text search query.
        query: Option<String>,
        /// Maximum number of rows to return.
        limit: usize,
    },
    /// List active or waiting orchestrator child workers managed by `wispd`.
    ListChildren,
    /// Explicitly unload/stop one or all warm orchestrator child workers.
    ReleaseChild {
        /// Optional specific child ID to release (`None` = release all).
        child_id: Option<String>,
    },
}

/// Client-to-daemon NDJSON request envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    /// Client-assigned correlation ID.
    pub id: String,
    /// Wire protocol version.
    pub version: u32,
    /// Method and typed parameters.
    #[serde(flatten)]
    pub call: RpcMethod,
}

impl RpcRequest {
    /// Construct a versioned RPC request envelope.
    #[must_use]
    pub fn new(id: impl Into<String>, call: RpcMethod) -> Self {
        Self {
            id: id.into(),
            version: PROTOCOL_VERSION,
            call,
        }
    }
}

/// Typed terminal response payload returned by an RPC call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum RpcPayload {
    /// Result of `Ping`.
    Pong(Box<DaemonStatus>),
    /// Result of `Doctor`.
    Doctor(Box<DoctorReport>),
    /// Result of `Ask` after streaming completes.
    AskDone {
        /// Persisted session ID.
        session_id: String,
        /// Final turn statistics if emitted by backend.
        stats: Option<InferenceStats>,
    },
    /// Result of `Run` after the agent loop finishes.
    RunDone {
        /// Persisted session ID.
        session_id: String,
        /// Number of inference steps executed.
        steps: u32,
        /// Final turn statistics if emitted by backend.
        stats: Option<InferenceStats>,
    },
    /// Result of `ReloadLua`.
    Reloaded {
        /// Number of registered Lua hook handlers.
        hooks: usize,
        /// Number of registered custom Lua tools.
        tools: usize,
        /// Names of registered custom Lua harnesses.
        harnesses: Vec<String>,
    },
    /// Result of `ListSessions`.
    Sessions(Vec<SessionSummary>),
    /// Result of `ListChildren` or `ReleaseChild`.
    Children(Vec<ChildStatus>),
}

/// Daemon-to-client NDJSON response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "frame", rename_all = "snake_case")]
pub enum RpcResponse {
    /// Intermediate streaming event associated with an active request.
    Event {
        /// Correlation ID matching the request.
        id: String,
        /// Event payload.
        event: AgentEvent,
    },
    /// Final successful response terminating the request stream.
    Result {
        /// Correlation ID matching the request.
        id: String,
        /// Terminal typed payload.
        payload: RpcPayload,
    },
    /// Terminal error response.
    Error {
        /// Correlation ID matching the request.
        id: String,
        /// Stable machine-readable error code.
        code: String,
        /// Human-readable error message.
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_class_thresholds_map_consistently() {
        assert_eq!(ModelClass::from_params_billions(1.5), ModelClass::Micro);
        assert_eq!(ModelClass::from_params_billions(4.0), ModelClass::Small);
        assert_eq!(ModelClass::from_params_billions(8.0), ModelClass::Medium);
        assert_eq!(ModelClass::from_params_billions(32.0), ModelClass::Large);
    }

    #[test]
    fn rpc_request_and_event_roundtrip_json() -> Result<(), Box<dyn std::error::Error>> {
        let req = RpcRequest::new(
            "req-1",
            RpcMethod::Ask(AskRequest {
                prompt: "explain diff".to_string(),
                stdin_context: Some("+fn main() {}".to_string()),
                tier: ModelTier::Fast,
                model_override: None,
                cwd: "/tmp/project".to_string(),
            }),
        );
        let json = serde_json::to_string(&req)?;
        let decoded: RpcRequest = serde_json::from_str(&json)?;
        assert_eq!(decoded, req);

        let event = AgentEvent::TokenDelta {
            session_id: "sess-1".to_string(),
            text: "hello".to_string(),
        };
        let frame = RpcResponse::Event {
            id: "req-1".to_string(),
            event,
        };
        let frame_json = serde_json::to_string(&frame)?;
        let decoded_frame: RpcResponse = serde_json::from_str(&frame_json)?;
        assert_eq!(decoded_frame, frame);
        Ok(())
    }

    #[test]
    fn inference_stats_throughput_handles_zero_durations() {
        let zero = InferenceStats {
            model: "test".to_string(),
            backend: BackendKind::Mock,
            ttft_ms: 0,
            prompt_tokens: 0,
            prompt_eval_ms: 0,
            decode_tokens: 0,
            decode_ms: 0,
            cache_hit_tokens: None,
        };
        assert_eq!(zero.decode_tok_per_sec(), 0.0);
        assert_eq!(zero.prefill_tok_per_sec(), 0.0);

        let nonzero = InferenceStats {
            prompt_tokens: 500,
            prompt_eval_ms: 250,
            decode_tokens: 100,
            decode_ms: 2000,
            ..zero
        };
        assert!((nonzero.prefill_tok_per_sec() - 2000.0).abs() < f64::EPSILON);
        assert!((nonzero.decode_tok_per_sec() - 50.0).abs() < f64::EPSILON);
    }

    #[test]
    fn orchestration_child_lifeline_and_editor_dto_roundtrip()
    -> Result<(), Box<dyn std::error::Error>> {
        let modes = [
            OrchestrationMode::Auto,
            OrchestrationMode::SingleModel,
            OrchestrationMode::Orchestrator,
        ];
        for m in modes {
            let encoded = serde_json::to_string(&m)?;
            let decoded: OrchestrationMode = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, m);
        }

        let policies = [
            ChildLifelinePolicy::FreeImmediately,
            ChildLifelinePolicy::IdleTtl { secs: 45 },
            ChildLifelinePolicy::WaitForUser,
        ];
        for p in policies {
            let encoded = serde_json::to_string(&p)?;
            let decoded: ChildLifelinePolicy = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, p);
        }

        let snap = EditorSnapshot {
            ide_name: "nvim".to_string(),
            cwd: "/tmp/repo".to_string(),
            active_file: Some("src/lib.rs".to_string()),
            language_id: Some("rust".to_string()),
            cursor_line: 10,
            cursor_col: Some(4),
            selection: None,
            selected_text: None,
            diagnostics: vec![EditorDiagnostic {
                file: "src/lib.rs".to_string(),
                line: 10,
                col: 1,
                severity: EditorDiagnosticSeverity::Error,
                message: "type mismatch".to_string(),
                source: Some("rust-analyzer".to_string()),
            }],
        };
        let snap_json = serde_json::to_string(&snap)?;
        assert_eq!(serde_json::from_str::<EditorSnapshot>(&snap_json)?, snap);

        let release = RpcRequest::new(
            "rel-1",
            RpcMethod::ReleaseChild {
                child_id: Some("fast_sidecar".to_string()),
            },
        );
        let rel_json = serde_json::to_string(&release)?;
        assert_eq!(serde_json::from_str::<RpcRequest>(&rel_json)?, release);
        Ok(())
    }
}
