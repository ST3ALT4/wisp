//! Configuration sub-structures for unified backends, models, resources, agent, orchestrator, tools, verify, prompt, sampling, IDE, and sandbox.

use std::collections::BTreeMap;
use std::path::PathBuf;

use wisp_proto::{
    BackendKind, ChildLifelinePolicy, ConcurrencyGate, ModelTier, OrchestrationMode,
    ReasoningEffort, SubagentSchedulingMode, WarmupMode,
};

use super::paths::default_llama_unix_socket;
use super::{DEFAULT_MAX_SWAP_USED_MIB, DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL};
use crate::error::CoreError;

/// User-configurable `llama-server` process launch settings nested under `backend.llama`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaServerConfig {
    /// Binary path or name (`llama-server`).
    pub bin: String,
    /// Optional GGUF model file path.
    pub model: Option<String>,
    /// Bind host address or Unix socket path.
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

/// Optional endpoint path overrides for custom or OpenAI-compatible backends.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BackendPathsConfig {
    /// Chat completion endpoint path override.
    pub chat: Option<String>,
    /// Model discovery endpoint path override.
    pub models: Option<String>,
    /// Readiness/health check endpoint path override.
    pub health: Option<String>,
}

/// Protocol dialect and capability flags for any inference backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilitiesConfig {
    /// Whether this backend/model supports OpenAI tool calling (default `true`).
    pub supports_tools: bool,
    /// Optional override for `llama.cpp`-specific fields (`None` = true only for `LlamaCpp`).
    pub send_llama_fields: Option<bool>,
    /// Optional override for forwarding `reasoning_effort` (`None` = auto).
    pub send_reasoning_effort: Option<bool>,
}

impl Default for BackendCapabilitiesConfig {
    fn default() -> Self {
        Self {
            supports_tools: true,
            send_llama_fields: None,
            send_reasoning_effort: None,
        }
    }
}

/// Custom backend launch specification (`backend.exec` / `fast_backend.exec`).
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
            ready_timeout_secs: 20,
            auto_start: false,
        }
    }
}

/// Unified primary or fast/sidecar inference backend configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendConfig {
    /// Active protocol kind (`LlamaCpp`, `Ollama`, `OpenAi`, `Mock`).
    pub kind: BackendKind,
    /// Optional explicit endpoint URL (`unix://...`, `http://...`, `https://...`).
    pub url: Option<String>,
    /// Optional default model identifier served by this backend.
    pub model: Option<String>,
    /// Optional literal Bearer API key (prefer `api_key_env`).
    pub api_key: Option<String>,
    /// Optional environment variable name storing the Bearer API key.
    pub api_key_env: Option<String>,
    /// Arbitrary extra HTTP headers sent on every backend request.
    pub headers: BTreeMap<String, String>,
    /// Endpoint path overrides.
    pub paths: BackendPathsConfig,
    /// Protocol dialect capabilities.
    pub capabilities: BackendCapabilitiesConfig,
    /// Managed `llama-server` configuration (used when `kind == LlamaCpp`).
    pub llama: LlamaServerConfig,
    /// Generic backend process launcher (works with any backend kind).
    pub exec: BackendExecConfig,
}

impl BackendConfig {
    /// Baseline primary backend defaults (`llama_cpp` over Unix socket on Linux).
    #[must_use]
    pub fn primary_default() -> Self {
        Self {
            kind: BackendKind::LlamaCpp,
            url: None,
            model: None,
            api_key: None,
            api_key_env: None,
            headers: BTreeMap::new(),
            paths: BackendPathsConfig::default(),
            capabilities: BackendCapabilitiesConfig::default(),
            llama: LlamaServerConfig::primary_default(),
            exec: BackendExecConfig::default(),
        }
    }

    /// Baseline optional fast sidecar backend defaults (`llama_cpp` sidecar defaults).
    #[must_use]
    pub fn fast_default() -> Self {
        Self {
            kind: BackendKind::LlamaCpp,
            url: None,
            model: None,
            api_key: None,
            api_key_env: None,
            headers: BTreeMap::new(),
            paths: BackendPathsConfig::default(),
            capabilities: BackendCapabilitiesConfig::default(),
            llama: LlamaServerConfig::fast_default(),
            exec: BackendExecConfig::default(),
        }
    }

    /// Resolve the active endpoint URL for this backend (`url` if set, otherwise derived from `kind`).
    #[must_use]
    pub fn effective_url(&self) -> String {
        if let Some(u) = self.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return u.to_string();
        }
        match self.kind {
            BackendKind::LlamaCpp => self.llama.endpoint_url(),
            BackendKind::Ollama => DEFAULT_OLLAMA_URL.to_string(),
            BackendKind::OpenAi => DEFAULT_OPENAI_URL.to_string(),
            BackendKind::Mock => "mock://localhost".to_string(),
        }
    }

    /// Return `true` when the configured HTTP(S) URL already carries a non-empty base path (e.g., `/v1` or `/v1beta/openai`).
    #[must_use]
    pub fn url_has_base_path(&self) -> bool {
        let url = self.effective_url();
        let Some(rest) = url
            .strip_prefix("https://")
            .or_else(|| url.strip_prefix("http://"))
        else {
            return false;
        };
        let Some((_, path)) = rest.split_once('/') else {
            return false;
        };
        !path.trim_end_matches('/').is_empty()
    }

    /// Resolve the effective chat completion relative path for this backend.
    #[must_use]
    pub fn effective_chat_path(&self) -> String {
        if let Some(p) = self
            .paths
            .chat
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return normalize_rel_path(p);
        }
        match self.kind {
            BackendKind::Ollama => "/api/chat".to_string(),
            BackendKind::LlamaCpp | BackendKind::OpenAi | BackendKind::Mock => {
                if self.url_has_base_path() {
                    "/chat/completions".to_string()
                } else {
                    "/v1/chat/completions".to_string()
                }
            }
        }
    }

    /// Resolve the effective model discovery relative path for this backend.
    #[must_use]
    pub fn effective_models_path(&self) -> String {
        if let Some(p) = self
            .paths
            .models
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return normalize_rel_path(p);
        }
        match self.kind {
            BackendKind::Ollama => "/api/tags".to_string(),
            BackendKind::LlamaCpp | BackendKind::OpenAi | BackendKind::Mock => {
                if self.url_has_base_path() {
                    "/models".to_string()
                } else {
                    "/v1/models".to_string()
                }
            }
        }
    }

    /// Resolve the effective readiness probe path for this backend.
    #[must_use]
    pub fn effective_health_path(&self) -> String {
        if let Some(p) = self
            .paths
            .health
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return normalize_rel_path(p);
        }
        match self.kind {
            BackendKind::LlamaCpp => "/health".to_string(),
            BackendKind::Ollama => "/api/tags".to_string(),
            BackendKind::OpenAi | BackendKind::Mock => self.effective_models_path(),
        }
    }

    /// Resolve whether a fast sidecar backend has actionable target settings.
    #[must_use]
    pub fn is_configured_sidecar(&self) -> bool {
        self.url.is_some()
            || self.model.is_some()
            || self.llama.model.is_some()
            || self.exec.cmd.is_some()
            || self.kind != BackendKind::LlamaCpp
    }

    /// Resolve final HTTP headers including optional `Authorization: Bearer ...` from `api_key` or `api_key_env`.
    pub fn resolved_headers(&self) -> Result<BTreeMap<String, String>, CoreError> {
        let mut headers = self.headers.clone();
        let has_auth = headers
            .keys()
            .any(|k| k.eq_ignore_ascii_case("authorization"));
        if !has_auth {
            let token = if let Some(raw) = self
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(raw.to_string())
            } else if let Some(env_name) = self
                .api_key_env
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let val = std::env::var(env_name).map_err(|_| {
                    CoreError::Config(format!(
                        "backend api_key_env '{env_name}' is not set in environment"
                    ))
                })?;
                let trimmed = val.trim().to_string();
                if trimmed.is_empty() {
                    return Err(CoreError::Config(format!(
                        "backend api_key_env '{env_name}' is empty"
                    )));
                }
                Some(trimmed)
            } else {
                None
            };
            if let Some(tok) = token {
                headers.insert("Authorization".to_string(), format!("Bearer {tok}"));
            }
        }
        Ok(headers)
    }

    /// Return a safe, secret-redacted description of API key status for UI/JSON output.
    #[must_use]
    pub fn auth_summary(&self) -> String {
        if let Some(env_name) = self.api_key_env.as_deref().filter(|s| !s.trim().is_empty()) {
            let state = if std::env::var(env_name)
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
            {
                "set"
            } else {
                "unset"
            };
            format!("env:{env_name} ({state})")
        } else if self
            .api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
        {
            "literal (redacted)".to_string()
        } else {
            "none".to_string()
        }
    }
}

fn normalize_rel_path(raw: &str) -> String {
    if raw.starts_with('/') {
        raw.to_string()
    } else {
        format!("/{raw}")
    }
}

/// Model tier, routing, thread/context override, and warmup configuration (`models` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsConfig {
    /// Default model tier when `--tier` is omitted.
    pub default_tier: ModelTier,
    /// Explicit model override for the `Think` tier.
    pub think: Option<String>,
    /// Explicit model override for the `Fast` tier.
    pub fast: Option<String>,
    /// Explicit CPU inference thread count override.
    pub threads: Option<usize>,
    /// Explicit context window (`num_ctx`) override.
    pub num_ctx: Option<u32>,
    /// Startup warm-up mode (`prefix`, `ping`, `off`).
    pub warmup: WarmupMode,
    /// Primary KV cache slot pinned for the active agent loop.
    pub primary_slot: i32,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            default_tier: ModelTier::Think,
            think: None,
            fast: None,
            threads: None,
            num_ctx: None,
            warmup: WarmupMode::Prefix,
            primary_slot: 0,
        }
    }
}

/// Hardware and OS resource safety overrides (`resources` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourcePolicyConfig {
    /// Optional explicit physical core reserve for OS/editor/LSP (`None` = from active profile/mode).
    pub os_reserved_cores: Option<usize>,
    /// Optional explicit minimum available RAM floor (MiB) (`None` = from active profile/mode).
    pub min_avail_ram_mib: Option<u64>,
    /// Optional explicit percentage cap (`10..=95`) of available RAM for model budgets.
    pub max_ram_pct: Option<u64>,
    /// Maximum swap usage (MiB) allowed before memory pressure trimming triggers.
    pub max_swap_used_mib: u64,
    /// Optional explicit list of logical CPU IDs for `wispd` + tools (`WISP_HARNESS_CPUS`).
    pub harness_cpus: Option<Vec<usize>>,
    /// Subagent CPU core allocation policy (`reserved_core` vs `serialized`).
    pub subagent_mode: SubagentSchedulingMode,
}

impl Default for ResourcePolicyConfig {
    fn default() -> Self {
        Self {
            os_reserved_cores: None,
            min_avail_ram_mib: None,
            max_ram_pct: None,
            max_swap_used_mib: DEFAULT_MAX_SWAP_USED_MIB,
            harness_cpus: None,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
        }
    }
}

/// Multi-turn agent execution defaults (`agent` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentPolicyConfig {
    /// Default max steps for `wisp run`.
    pub max_steps: u32,
    /// Default auto-approval setting when `--auto-approve` is omitted.
    pub auto_approve: bool,
    /// Optional token threshold triggering rolling history compaction (`WISP_COMPACT_AT_TOKENS`).
    pub compaction_trigger_tokens: Option<u32>,
    /// Optional default custom Lua harness name or path (`WISP_HARNESS`).
    pub default_harness: Option<String>,
}

impl Default for AgentPolicyConfig {
    fn default() -> Self {
        Self {
            max_steps: 8,
            auto_approve: false,
            compaction_trigger_tokens: None,
            default_harness: None,
        }
    }
}

/// LuaJIT sandbox script paths, permissions, and quotas (`sandbox` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxConfig {
    /// Optional explicit path to user `init.lua` (`WISP_LUA_INIT`).
    pub init_path: Option<PathBuf>,
    /// Optional explicit capability list granted to Lua scripts (`sandbox.capabilities` or `WISP_LUA_CAPS`).
    pub capabilities: Option<Vec<String>>,
    /// Maximum Lua VM instructions allowed per hook/tool execution.
    pub max_instructions_per_hook: u32,
    /// Maximum Lua worker heap memory in KiB before quota error.
    pub max_memory_kib: usize,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            init_path: None,
            capabilities: None,
            max_instructions_per_hook: 250_000,
            max_memory_kib: 16 * 1024,
        }
    }
}

/// Custom or built-in machine mode specification (configured via Lua `lua/profiles.lua`, `wisp.register_mode`, or `wisp.setup({ modes = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModeSpec {
    /// Human-readable description of what this mode configures and protects.
    pub description: Option<String>,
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
    /// Build-vs-inference concurrency gate for this mode.
    pub concurrency_gate: Option<ConcurrencyGate>,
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

/// Orchestration topology and child model lifeline configuration (`orchestrator` in Lua).
#[derive(Debug, Clone, PartialEq)]
pub struct OrchestratorConfig {
    /// Active orchestration mode (`auto`, `single_model`, `orchestrator`).
    pub mode: OrchestrationMode,
    /// Resource lifetime policy applied once a child finishes a turn.
    pub child_lifeline: ChildLifelinePolicy,
    /// KV cache slot ID assigned to child turns (`0`).
    pub child_slot: i32,
    /// Automatically spawn/manage `fast_backend` on demand and reap per `child_lifeline`.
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

/// Prompt formatting and backend template settings (Lua `wisp.setup({ prompt = ... })`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptConfig {
    /// Optional full replacement for the static system prompt.
    pub system: Option<String>,
    /// Optional static addendum appended once at session start to the immutable system prompt.
    pub append: Option<String>,
    /// Optional prefix prepended to each user prompt turn.
    pub user_prefix: Option<String>,
    /// Optional suffix appended to each user prompt turn.
    pub user_suffix: Option<String>,
    /// Arbitrary `chat_template_kwargs` forwarded when supported.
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
    /// Adapter selection (`auto`, `socket`, `none`).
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
