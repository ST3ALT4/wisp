//! Sub-structures for server, orchestrator, tool policy, verify, prompt, sampling, and IDE configuration.

use std::collections::BTreeMap;

use wisp_proto::{ChildLifelinePolicy, ModelTier, OrchestrationMode, ReasoningEffort};

use super::paths::default_llama_unix_socket;

/// User-configurable `llama-server` process launch settings (from `wisp.conf` or `init.lua`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaServerConfig {
    /// Binary path or name (`llama-server`).
    pub bin: String,
    /// Optional GGUF model file path.
    pub model: Option<String>,
    /// Bind host address.
    pub host: String,
    /// Bind TCP port.
    pub port: u16,
    /// Optional context size (`-c`); uses `AdaptiveProfile.max_num_ctx` when `None`.
    pub ctx_size: Option<u32>,
    /// Optional thread count (`-t`); uses `sysprobe` core count when `None`.
    pub threads: Option<usize>,
    /// Parallel KV slots (`-np`); `1` avoids duplicating KV buffers.
    pub parallel: u32,
    /// Enable Flash Attention (`-fa on`).
    pub flash_attn: bool,
    /// KV cache K quantization (`-ctk q8_0`).
    pub cache_type_k: Option<String>,
    /// KV cache V quantization (`-ctv q8_0`).
    pub cache_type_v: Option<String>,
    /// Logical batch size (`-b`).
    pub batch_size: Option<u32>,
    /// Physical ubatch size (`-ub`).
    pub ubatch_size: Option<u32>,
    /// Enable `--lazy-mode on` for mmap'd n-gram / sparse tables.
    pub lazy_mode: bool,
    /// Arbitrary extra flags passed to `llama-server`.
    pub extra_args: Vec<String>,
    /// Automatically launch `llama-server` when unreachable if `model` is set.
    pub auto_start: bool,
}

impl LlamaServerConfig {
    /// Return the effective HTTP or Unix socket endpoint URL for this server configuration.
    #[must_use]
    pub fn endpoint_url(&self) -> String {
        let host = self.host.trim();
        if host.starts_with("unix://") || host.starts_with("http+unix://") {
            host.to_string()
        } else if host.starts_with('/') {
            format!("unix://{host}")
        } else if host == "0.0.0.0" {
            format!("http://127.0.0.1:{}", self.port)
        } else if host == "::" || host == "[::]" {
            format!("http://[::1]:{}", self.port)
        } else {
            format!("http://{host}:{}", self.port)
        }
    }

    /// Default configuration for the primary `Think` `llama-server`.
    #[must_use]
    pub fn primary_default() -> Self {
        let host = if cfg!(target_os = "linux") {
            default_llama_unix_socket("wisp-llama.sock")
                .display()
                .to_string()
        } else {
            "127.0.0.1".to_string()
        };
        Self {
            bin: "llama-server".to_string(),
            model: None,
            host,
            port: 8080,
            ctx_size: None,
            threads: None,
            parallel: 1,
            flash_attn: true,
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            batch_size: Some(512),
            ubatch_size: Some(256),
            lazy_mode: false,
            extra_args: Vec::new(),
            auto_start: false,
        }
    }

    /// Default configuration for an optional `0.5B-1B` `Fast` sidecar `llama-server`.
    #[must_use]
    pub fn fast_default() -> Self {
        let host = if cfg!(target_os = "linux") {
            default_llama_unix_socket("wisp-fast-llama.sock")
                .display()
                .to_string()
        } else {
            "127.0.0.1".to_string()
        };
        Self {
            bin: "llama-server".to_string(),
            model: None,
            host,
            port: 8081,
            ctx_size: Some(2048),
            threads: None,
            parallel: 1,
            flash_attn: true,
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            batch_size: Some(256),
            ubatch_size: Some(128),
            lazy_mode: false,
            extra_args: Vec::new(),
            auto_start: false,
        }
    }
}

/// Custom or overridden machine mode specification (configured via Lua `wisp.register_mode` / `wisp.setup({ modes = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModeSpec {
    /// Physical cores reserved for OS/desktop/editor.
    pub os_reserved_cores: Option<usize>,
    /// Minimum available RAM reserve (MiB) protecting OS and page cache.
    pub min_avail_ram_mib: Option<u64>,
    /// Maximum percentage (`10..=95`) of available RAM allocated to model budgets.
    pub max_ram_pct: Option<u64>,
    /// Maximum inference threads cap for this mode.
    pub max_threads: Option<usize>,
    /// Maximum context window (`num_ctx`) cap for this mode.
    pub max_ctx_cap: Option<u32>,
    /// OS `nice` priority applied to tool/build child processes (`-20..=19`).
    pub nice_level: Option<i8>,
    /// Tokio daemon worker thread count (`1..=4`).
    pub daemon_worker_threads: Option<usize>,
}

/// Custom named role specification configurable via `wisp.setup({ orchestrator = { roles = ... } })` or `wisp.register_role`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoleConfig {
    /// Target model identifier override.
    pub model: Option<String>,
    /// Base routing tier override.
    pub tier: Option<ModelTier>,
    /// CPU inference thread override.
    pub threads: Option<usize>,
    /// Context window override.
    pub num_ctx: Option<u32>,
    /// Optional explicit lifeline override for this role.
    pub lifeline: Option<ChildLifelinePolicy>,
    /// Optional role-specific system prompt.
    pub system_prompt: Option<String>,
    /// Reasoning effort level for this role.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Optional maximum generation tokens.
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
}

/// Orchestration topology and child model lifeline configuration (`[orchestrator]` / Lua).
#[derive(Debug, Clone, PartialEq)]
pub struct OrchestratorConfig {
    /// Active orchestration mode (`auto`, `single_model`, `orchestrator`).
    pub mode: OrchestrationMode,
    /// Resource lifetime policy applied once a child finishes a turn.
    pub child_lifeline: ChildLifelinePolicy,
    /// KV cache slot ID assigned to child turns (`0`).
    pub child_slot: i32,
    /// Automatically spawn/manage `[fast_llama]` on demand and reap per `child_lifeline`.
    pub spawn_child_server: bool,
    /// Custom named agent/child roles declared in Lua.
    pub roles: BTreeMap<String, RoleConfig>,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            mode: OrchestrationMode::Auto,
            child_lifeline: ChildLifelinePolicy::FreeImmediately,
            child_slot: 0,
            spawn_child_server: false,
            roles: BTreeMap::new(),
        }
    }
}

/// Tool filtering and execution timeouts (configured via Lua `wisp.setup({ tools = ... })`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPolicyConfig {
    /// Optional explicit cap on built-in tools exposed to the model.
    pub max_tools: Option<usize>,
    /// Optional explicit allowlist of built-in tools.
    pub enabled: Option<Vec<String>>,
    /// Built-in tool names excluded from schemas and execution.
    pub disabled: Vec<String>,
    /// Default shell command timeout in seconds.
    pub command_timeout_secs: u64,
    /// Directory/file names ignored by `find_files`.
    pub find_ignore: Vec<String>,
    /// Unified context lines returned by `git_diff`.
    pub git_diff_context: u32,
}

impl Default for ToolPolicyConfig {
    fn default() -> Self {
        Self {
            max_tools: None,
            enabled: None,
            disabled: Vec::new(),
            command_timeout_secs: 30,
            find_ignore: vec![
                ".git".to_string(),
                "target".to_string(),
                "node_modules".to_string(),
            ],
            git_diff_context: 3,
        }
    }
}

/// Post-edit verification pipeline configuration (configured via Lua `wisp.setup({ verify = ... })`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyConfig {
    /// Run verification automatically after file edits.
    pub auto_verify: bool,
    /// Poll active IDE LSP diagnostics when available.
    pub lsp_diagnostics: bool,
    /// Optional verification shell command executed after edits (e.g., `cargo check`).
    pub command: Option<String>,
    /// Verification timeout in seconds.
    pub timeout_secs: u64,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            auto_verify: true,
            lsp_diagnostics: true,
            command: None,
            timeout_secs: 30,
        }
    }
}

/// Custom backend launch and readiness probe configuration (Lua `wisp.setup({ backend_exec = ... })`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendExecConfig {
    /// Executable command or path (e.g., `"llama-server"`, `"ollama"`, `"vllm"`).
    pub cmd: Option<String>,
    /// CLI arguments passed to `cmd`.
    pub args: Vec<String>,
    /// Extra environment variables passed to the launched backend process.
    pub env: BTreeMap<String, String>,
    /// Optional working directory for the launched backend process.
    pub cwd: Option<String>,
    /// Health check path appended to `active_backend_url()` (e.g., `"/health"` or `"/api/tags"`).
    pub health_path: String,
    /// Readiness probe timeout in seconds.
    pub ready_timeout_secs: u64,
    /// Automatically spawn the backend on `wispd` startup when unreachable.
    pub auto_start: bool,
}

impl Default for BackendExecConfig {
    fn default() -> Self {
        Self {
            cmd: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            health_path: "/health".to_string(),
            ready_timeout_secs: 20,
            auto_start: false,
        }
    }
}

/// Prompt formatting and backend template settings (Lua `wisp.setup({ prompt = ... })`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptConfig {
    /// Optional prefix prepended to each user prompt turn.
    pub user_prefix: Option<String>,
    /// Optional suffix appended to each user prompt turn.
    pub user_suffix: Option<String>,
    /// Arbitrary `chat_template_kwargs` forwarded to `llama-server`.
    pub chat_template_kwargs: BTreeMap<String, serde_json::Value>,
    /// Default stop sequences passed to inference backends.
    pub stop: Vec<String>,
}

impl PromptConfig {
    /// Format `prompt` with configured `user_prefix` and `user_suffix`.
    #[must_use]
    pub fn format_user_prompt(&self, prompt: &str) -> String {
        let mut out = String::new();
        if let Some(prefix) = self.user_prefix.as_deref()
            && !prefix.is_empty()
        {
            out.push_str(prefix);
        }
        out.push_str(prompt);
        if let Some(suffix) = self.user_suffix.as_deref()
            && !suffix.is_empty()
        {
            out.push_str(suffix);
        }
        out
    }
}

/// Sampling overrides for a single reasoning effort tier.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingOverride {
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling `top_p`.
    pub top_p: Option<f32>,
    /// Top-K cutoff.
    pub top_k: Option<u32>,
    /// Optional `min_p` cutoff.
    pub min_p: Option<f32>,
    /// Presence penalty.
    pub presence_penalty: Option<f32>,
    /// Optional repetition penalty.
    pub repeat_penalty: Option<f32>,
    /// Maximum generated tokens per turn.
    pub max_tokens: Option<u32>,
}

/// Per-reasoning-effort sampling overrides (Lua `wisp.setup({ sampling = ... })`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingProfilesConfig {
    /// Overrides for `ReasoningEffort::Off`.
    pub off: SamplingOverride,
    /// Overrides for `ReasoningEffort::Low`.
    pub low: SamplingOverride,
    /// Overrides for `ReasoningEffort::High`.
    pub high: SamplingOverride,
}

impl SamplingProfilesConfig {
    /// Apply configured overrides for `effort` onto a baseline [`wisp_proto::SamplingParams`].
    #[must_use]
    pub fn apply(
        &self,
        effort: ReasoningEffort,
        mut base: wisp_proto::SamplingParams,
    ) -> wisp_proto::SamplingParams {
        let ov = match effort {
            ReasoningEffort::Off => &self.off,
            ReasoningEffort::Low => &self.low,
            ReasoningEffort::High => &self.high,
        };
        if let Some(v) = ov.temperature {
            base.temperature = v;
        }
        if let Some(v) = ov.top_p {
            base.top_p = v;
        }
        if let Some(v) = ov.top_k {
            base.top_k = v;
        }
        if let Some(v) = ov.min_p {
            base.min_p = Some(v);
        }
        if let Some(v) = ov.presence_penalty {
            base.presence_penalty = v;
        }
        if let Some(v) = ov.repeat_penalty {
            base.repeat_penalty = Some(v);
        }
        if base.max_tokens.is_none() {
            base.max_tokens = ov.max_tokens;
        }
        base
    }
}

/// Active IDE adapter configuration (configured via Lua `wisp.setup({ ide = ... })`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdeConfig {
    /// Adapter selection (`auto`, `none`).
    pub adapter: String,
    /// Optional generic IDE RPC socket path.
    pub socket: Option<String>,
    /// Maximum diagnostics captured per snapshot.
    pub max_diagnostics: usize,
    /// Prompt the connected IDE interactively before edits/commands when `!auto_approve`.
    pub interactive_approval: bool,
}

impl Default for IdeConfig {
    fn default() -> Self {
        Self {
            adapter: "auto".to_string(),
            socket: None,
            max_diagnostics: 15,
            interactive_approval: true,
        }
    }
}
