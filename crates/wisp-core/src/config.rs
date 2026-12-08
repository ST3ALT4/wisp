//! Runtime configuration, `llama-server` launch specs, and XDG path resolution for `wisp`.

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;

use wisp_proto::{
    BackendKind, ChildLifelinePolicy, MachineProfile, ModelTier, OrchestrationMode,
    ReasoningEffort, SubagentSchedulingMode, WarmupMode,
};

use crate::conf::load_conf_file;
use crate::error::CoreError;

/// Default Ollama HTTP endpoint.
pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";

/// Default `llama-server` HTTP endpoint for the primary `Think` model.
pub const DEFAULT_LLAMACPP_URL: &str = "http://127.0.0.1:8080";

/// Fallback minimum available RAM reserve (MiB) when total RAM is unknown.
pub const DEFAULT_MIN_AVAIL_RAM_MIB: u64 = 1536;

/// Default maximum swap usage (MiB) before triggering swap-thrashing memory pressure.
pub const DEFAULT_MAX_SWAP_USED_MIB: u64 = 512;

/// Maximum stdin context bytes read by one-shot CLI requests (256 KiB).
pub const MAX_STDIN_CONTEXT_BYTES: usize = 256 * 1024;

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

/// Runtime configuration layered from defaults, `wisp.conf`, environment variables, and Lua.
#[derive(Debug, Clone)]
pub struct WispConfig {
    /// Active inference backend kind (defaults to `LlamaCpp`).
    pub backend: BackendKind,
    /// Machine workload preset (`daily_driver`, `pure_ai`, `eco`).
    pub machine_profile: MachineProfile,
    /// Optional active custom/named mode key (`wisp.register_mode` / `WISP_PROFILE`).
    pub active_mode: Option<String>,
    /// Custom or overridden machine mode specifications populated from Lua.
    pub modes: BTreeMap<String, ModeSpec>,
    /// Optional explicit physical core reserve for OS/editor/LSP (`None` = auto from `machine_profile` or active mode).
    pub os_reserved_cores: Option<usize>,
    /// Base URL for the Ollama backend.
    pub ollama_url: String,
    /// Base URL for the primary `Think` `llama-server` backend.
    pub llamacpp_url: String,
    /// Whether `llamacpp_url` was explicitly set by user config or env.
    pub llamacpp_url_explicit: bool,
    /// Optional base URL for a co-resident `0.5B-1B` `Fast` sidecar `llama-server`.
    pub fast_llamacpp_url: Option<String>,
    /// Unix domain socket path for `wispd`.
    pub socket_path: PathBuf,
    /// Directory for plain-text session index (`index.tsv`) and `<id>.log` transcripts.
    pub db_path: PathBuf,
    /// Default model tier when `--tier` is omitted.
    pub default_tier: ModelTier,
    /// Optional explicit model override for the `Fast` tier.
    pub fast_model_override: Option<String>,
    /// Optional explicit model override for the `Think` tier.
    pub think_model_override: Option<String>,
    /// Optional override for CPU inference thread count.
    pub inference_threads_override: Option<usize>,
    /// Optional override for active context window (`num_ctx`).
    pub num_ctx_override: Option<u32>,
    /// Optional explicit list of logical CPU IDs for `wispd` + tools (`WISP_HARNESS_CPUS`).
    pub harness_cpus_override: Option<Vec<usize>>,
    /// Subagent CPU core allocation policy (`reserved_core` vs `serialized`).
    pub subagent_mode: SubagentSchedulingMode,
    /// Primary KV cache slot pinned for the active agent loop (`WISP_PRIMARY_SLOT`).
    pub primary_slot: i32,
    /// Startup warm-up mode (`prefix`, `ping`, `off`).
    pub warmup_mode: WarmupMode,
    /// Optional explicit available RAM reserve (MiB) (`None` = auto from `machine_profile`).
    pub min_avail_ram_mib: Option<u64>,
    /// Maximum swap usage (MiB) allowed before memory pressure trimming triggers.
    pub max_swap_used_mib: u64,
    /// Optional token threshold triggering rolling history compaction (`WISP_COMPACT_AT_TOKENS`).
    pub compaction_trigger_tokens: Option<u32>,
    /// Optional default custom Lua harness name or path (`WISP_HARNESS`).
    pub default_harness: Option<String>,
    /// Optional full replacement for the static system prompt.
    pub system_prompt_override: Option<String>,
    /// Optional static addendum appended once at session start to the immutable system prompt.
    pub system_prompt_append: Option<String>,
    /// Enable LuaJIT customization layer when `init.lua` or custom harnesses exist.
    pub lua_enabled: bool,
    /// Optional explicit path to user `init.lua` (`WISP_LUA_INIT`).
    pub lua_init_path: Option<PathBuf>,
    /// Optional explicit capability list granted to Lua scripts (`[lua].capabilities` or `WISP_LUA_CAPS`).
    pub lua_capabilities: Option<Vec<String>>,
    /// Maximum Lua VM instructions allowed per hook/tool execution.
    pub lua_max_instructions: u32,
    /// Maximum Lua worker heap memory in KiB before quota error.
    pub lua_max_memory_kib: usize,
    /// Default max steps for `wisp run`.
    pub max_steps_default: u32,
    /// Default auto-approval setting when `--auto-approve` is omitted.
    pub auto_approve_default: bool,
    /// Primary `llama-server` launch specification.
    pub llama: LlamaServerConfig,
    /// Sidecar `Fast` `llama-server` launch specification.
    pub fast_llama: LlamaServerConfig,
    /// Single-model vs orchestrator routing and child lifeline configuration.
    pub orchestrator: OrchestratorConfig,
    /// Built-in tool filter and timeout policy.
    pub tools: ToolPolicyConfig,
    /// Post-edit verification pipeline settings.
    pub verify: VerifyConfig,
    /// Connected IDE bridge preferences (`wisp-ide`).
    pub ide: IdeConfig,
    /// Custom backend launch and readiness probe specification.
    pub backend_exec: BackendExecConfig,
    /// Prompt formatting, template kwargs, and stop overrides.
    pub prompt: PromptConfig,
    /// Per-reasoning-effort sampling overrides.
    pub sampling: SamplingProfilesConfig,
}

impl Default for WispConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl WispConfig {
    /// Baseline defaults (preferring `llama.cpp` over Unix socket on Linux and `daily_driver` OS safety).
    #[must_use]
    pub fn baseline() -> Self {
        let llama = LlamaServerConfig::primary_default();
        let llamacpp_url = llama.endpoint_url();
        Self {
            backend: BackendKind::LlamaCpp,
            machine_profile: MachineProfile::DailyDriver,
            active_mode: None,
            modes: BTreeMap::new(),
            os_reserved_cores: None,
            ollama_url: DEFAULT_OLLAMA_URL.to_string(),
            llamacpp_url,
            llamacpp_url_explicit: false,
            fast_llamacpp_url: None,
            socket_path: default_socket_path(),
            db_path: default_sessions_dir(),
            default_tier: ModelTier::Think,
            fast_model_override: None,
            think_model_override: None,
            inference_threads_override: None,
            num_ctx_override: None,
            harness_cpus_override: None,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
            primary_slot: 0,
            warmup_mode: WarmupMode::Prefix,
            min_avail_ram_mib: None,
            max_swap_used_mib: DEFAULT_MAX_SWAP_USED_MIB,
            compaction_trigger_tokens: None,
            default_harness: None,
            system_prompt_override: None,
            system_prompt_append: None,
            lua_enabled: true,
            lua_init_path: None,
            lua_capabilities: None,
            lua_max_instructions: 250_000,
            lua_max_memory_kib: 16 * 1024,
            max_steps_default: 8,
            auto_approve_default: false,
            llama,
            fast_llama: LlamaServerConfig::fast_default(),
            orchestrator: OrchestratorConfig::default(),
            tools: ToolPolicyConfig::default(),
            verify: VerifyConfig::default(),
            ide: IdeConfig::default(),
            backend_exec: BackendExecConfig::default(),
            prompt: PromptConfig::default(),
            sampling: SamplingProfilesConfig::default(),
        }
    }

    /// Build deterministic configuration from defaults + environment variables (isolated from disk `wisp.conf`).
    #[must_use]
    pub fn from_env() -> Self {
        let mut cfg = Self::baseline();
        cfg.apply_env_overrides();
        cfg
    }

    /// Load layered configuration: `defaults -> wisp.conf (if present) -> env overrides`.
    pub fn load() -> Result<Self, CoreError> {
        let mut cfg = Self::baseline();
        let conf_path = env::var_os("WISP_CONF")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(default_conf_path);
        if conf_path.is_file() {
            load_conf_file(&conf_path, &mut cfg)?;
        }
        cfg.apply_env_overrides();
        Ok(cfg)
    }

    /// Return the canonical active mode name (`active_mode` if set, otherwise `machine_profile` slug).
    #[must_use]
    pub fn active_mode_name(&self) -> String {
        self.active_mode
            .clone()
            .unwrap_or_else(|| self.machine_profile.to_string())
    }

    /// Return the Lua [`ModeSpec`] matching the active mode or built-in profile name, if registered.
    #[must_use]
    pub fn active_mode_spec(&self) -> Option<&ModeSpec> {
        let key = self.active_mode_name().to_ascii_lowercase();
        self.modes.get(&key)
    }

    /// Compute the number of physical cores reserved strictly for the OS/desktop/editor.
    #[must_use]
    pub fn effective_os_reserved_cores(&self, preferred_cores: usize) -> usize {
        if let Some(explicit) = self.os_reserved_cores {
            return explicit.min(preferred_cores.saturating_sub(1));
        }
        if let Some(mode_cores) = self.active_mode_spec().and_then(|m| m.os_reserved_cores) {
            return mode_cores.min(preferred_cores.saturating_sub(1));
        }
        match self.machine_profile {
            MachineProfile::PureAi => 0,
            MachineProfile::DailyDriver => usize::from(preferred_cores >= 6),
            MachineProfile::Eco => {
                if preferred_cores >= 6 {
                    2
                } else if preferred_cores >= 4 {
                    1
                } else {
                    0
                }
            }
        }
    }

    /// Compute the effective minimum available RAM reserve (MiB) protecting OS and page cache.
    #[must_use]
    pub fn effective_min_avail_ram_mib(&self, total_ram_mib: u64) -> u64 {
        if let Some(explicit) = self.min_avail_ram_mib {
            return explicit;
        }
        if let Some(mode_ram) = self.active_mode_spec().and_then(|m| m.min_avail_ram_mib) {
            return mode_ram;
        }
        match self.machine_profile {
            MachineProfile::PureAi => 1024,
            MachineProfile::DailyDriver => {
                if total_ram_mib > 0 {
                    (total_ram_mib / 12).clamp(DEFAULT_MIN_AVAIL_RAM_MIB, 4096)
                } else {
                    2048
                }
            }
            MachineProfile::Eco => {
                if total_ram_mib > 0 {
                    (total_ram_mib / 8).clamp(2048, 6144)
                } else {
                    3072
                }
            }
        }
    }

    /// Return whether a co-resident `Fast` sidecar endpoint or model is configured and enabled.
    #[must_use]
    pub fn has_fast_sidecar(&self) -> bool {
        self.orchestrator.mode != OrchestrationMode::SingleModel
            && (self.fast_llamacpp_url.is_some() || self.fast_llama.model.is_some())
    }

    /// Resolve effective orchestration mode given configured settings and available fast sidecar.
    #[must_use]
    pub fn effective_orchestration_mode(&self, has_sidecar: bool) -> OrchestrationMode {
        match self.orchestrator.mode {
            OrchestrationMode::SingleModel => OrchestrationMode::SingleModel,
            OrchestrationMode::Orchestrator => OrchestrationMode::Orchestrator,
            OrchestrationMode::Auto => {
                if has_sidecar {
                    OrchestrationMode::Orchestrator
                } else {
                    OrchestrationMode::SingleModel
                }
            }
        }
    }

    /// Return Tokio daemon worker thread count matched to active mode or `machine_profile`.
    #[must_use]
    pub fn daemon_worker_threads(&self) -> usize {
        if let Some(n) = self
            .active_mode_spec()
            .and_then(|m| m.daemon_worker_threads)
        {
            return n.clamp(1, 4);
        }
        match self.machine_profile {
            MachineProfile::PureAi => 2,
            MachineProfile::DailyDriver | MachineProfile::Eco => 1,
        }
    }

    /// Return the OS `nice` priority for tool/build child processes.
    #[must_use]
    pub fn effective_nice_level(&self) -> Option<i8> {
        if let Some(nice) = self.active_mode_spec().and_then(|m| m.nice_level) {
            return if nice == 0 {
                None
            } else {
                Some(nice.clamp(-20, 19))
            };
        }
        match self.machine_profile {
            MachineProfile::PureAi => None,
            MachineProfile::DailyDriver | MachineProfile::Eco => Some(10),
        }
    }

    /// Apply `WISP_*` environment variable overrides on top of loaded config.
    pub fn apply_env_overrides(&mut self) {
        if let Some(raw) = non_empty_env("WISP_BACKEND") {
            self.backend = match raw.as_str() {
                "ollama" => BackendKind::Ollama,
                "mock" => BackendKind::Mock,
                _ => BackendKind::LlamaCpp,
            };
        }
        if let Some(raw) = non_empty_env("WISP_PROFILE") {
            let norm = raw.to_ascii_lowercase();
            match norm.as_str() {
                "pure_ai" | "pure-ai" | "ai" => {
                    self.machine_profile = MachineProfile::PureAi;
                    self.active_mode = None;
                }
                "eco" | "low_power" => {
                    self.machine_profile = MachineProfile::Eco;
                    self.active_mode = None;
                }
                "daily_driver" | "daily-driver" | "desktop" => {
                    self.machine_profile = MachineProfile::DailyDriver;
                    self.active_mode = None;
                }
                other => {
                    self.active_mode = Some(other.to_string());
                }
            }
        }
        if let Some(raw) = non_empty_env("WISP_OS_CORES") {
            if raw.eq_ignore_ascii_case("auto") {
                self.os_reserved_cores = None;
            } else if let Ok(n) = raw.parse::<usize>() {
                self.os_reserved_cores = Some(n);
            }
        }
        if let Some(raw) = non_empty_env("OLLAMA_HOST") {
            self.ollama_url = normalize_http_url(&raw);
        }
        if let Some(raw) = non_empty_env("WISP_LLAMACPP_URL") {
            self.llamacpp_url = normalize_http_url(&raw);
            self.llamacpp_url_explicit = true;
        }
        if let Some(raw) = non_empty_env("WISP_FAST_LLAMACPP_URL") {
            self.fast_llamacpp_url = Some(normalize_http_url(&raw));
        }

        if let Some(v) = env::var_os("WISP_SOCKET").filter(|v| !v.is_empty()) {
            self.socket_path = PathBuf::from(v);
        }
        if let Some(v) = env::var_os("WISP_SESSIONS_DIR")
            .or_else(|| env::var_os("WISP_DB_PATH"))
            .filter(|v| !v.is_empty())
        {
            self.db_path = PathBuf::from(v);
        }
        if let Some(raw) = non_empty_env("WISP_DEFAULT_TIER") {
            self.default_tier = match raw.as_str() {
                "fast" => ModelTier::Fast,
                _ => ModelTier::Think,
            };
        }
        if let Some(v) = non_empty_env("WISP_FAST_MODEL") {
            self.fast_model_override = Some(v);
        }
        if let Some(v) = non_empty_env("WISP_THINK_MODEL") {
            self.think_model_override = Some(v);
        }
        if let Some(n) = non_empty_env("WISP_THREADS").and_then(|s| s.parse::<usize>().ok())
            && n > 0
        {
            self.inference_threads_override = Some(n);
        }
        if let Some(n) = non_empty_env("WISP_NUM_CTX").and_then(|s| s.parse::<u32>().ok())
            && n >= 256
        {
            self.num_ctx_override = Some(n);
        }
        if let Some(s) = non_empty_env("WISP_HARNESS_CPUS") {
            self.harness_cpus_override = Some(parse_cpu_list(&s));
        }
        if let Some(raw) = non_empty_env("WISP_SUBAGENT_MODE") {
            self.subagent_mode = match raw.as_str() {
                "serialized" | "shared" => SubagentSchedulingMode::SerializedCompute,
                _ => SubagentSchedulingMode::ReservedCoreConcurrent,
            };
        }
        if let Some(n) = non_empty_env("WISP_PRIMARY_SLOT").and_then(|s| s.parse::<i32>().ok())
            && n >= 0
        {
            self.primary_slot = n;
        }
        if let Some(raw) = non_empty_env("WISP_WARMUP") {
            self.warmup_mode = match raw.as_str() {
                "ping" => WarmupMode::Ping,
                "off" | "none" | "false" | "0" => WarmupMode::Off,
                _ => WarmupMode::Prefix,
            };
        }
        if let Some(raw) = non_empty_env("WISP_MIN_AVAIL_RAM_MIB") {
            if raw.eq_ignore_ascii_case("auto") {
                self.min_avail_ram_mib = None;
            } else if let Ok(n) = raw.parse::<u64>()
                && n >= 256
            {
                self.min_avail_ram_mib = Some(n);
            }
        }
        if let Some(n) = non_empty_env("WISP_MAX_SWAP_MIB").and_then(|s| s.parse::<u64>().ok()) {
            self.max_swap_used_mib = n;
        }
        if let Some(n) = non_empty_env("WISP_COMPACT_AT_TOKENS").and_then(|s| s.parse::<u32>().ok())
            && n >= 512
        {
            self.compaction_trigger_tokens = Some(n);
        }
        if let Some(v) = non_empty_env("WISP_HARNESS") {
            self.default_harness = Some(v);
        }
        if let Some(v) = env::var_os("WISP_LUA_INIT").filter(|v| !v.is_empty()) {
            self.lua_init_path = Some(PathBuf::from(v));
        }
        if let Some(v) = non_empty_env("WISP_LUA_ENABLED") {
            self.lua_enabled = !matches!(v.as_str(), "0" | "false" | "off" | "no");
        }
        if let Some(v) = non_empty_env("WISP_LUA_CAPS") {
            self.lua_capabilities = Some(
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect(),
            );
        }
        if let Some(raw) = non_empty_env("WISP_ORCHESTRATOR_MODE") {
            self.orchestrator.mode = parse_orchestration_mode(&raw);
        }
        if let Some(raw) = non_empty_env("WISP_CHILD_LIFELINE") {
            self.orchestrator.child_lifeline = parse_child_lifeline(&raw, None);
        }
        if let Some(v) = non_empty_env("WISP_IDE_ADAPTER") {
            self.ide.adapter = v.to_ascii_lowercase();
        }
        if let Some(v) = non_empty_env("WISP_IDE_SOCKET") {
            self.ide.socket = Some(v);
        }
    }

    /// Return the configured base URL for the active backend.
    #[must_use]
    pub fn active_backend_url(&self) -> &str {
        match self.backend {
            BackendKind::Ollama => &self.ollama_url,
            BackendKind::LlamaCpp => &self.llamacpp_url,
            BackendKind::Mock => "mock://localhost",
        }
    }
}

/// Default path to user-editable `wisp.conf` (`~/.config/wisp/wisp.conf`).
#[must_use]
pub fn default_conf_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("wisp.conf")
}

/// Default path to user `init.lua` (`~/.config/wisp/init.lua`).
#[must_use]
pub fn default_lua_init_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("init.lua")
}

/// Default path to trusted workspace scripts index (`~/.local/share/wisp/trusted_scripts.tsv`).
#[must_use]
pub fn default_trust_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("trusted_scripts.tsv")
}

/// Parse comma- and dash-separated CPU lists such as `"6-10"` or `"6,7,8,9,10"`.
#[must_use]
pub fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((a, b)) = trimmed.split_once('-')
            && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
            && start <= end
            && end - start <= 1024
        {
            for id in start..=end {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            continue;
        }
        if let Ok(id) = trimmed.parse::<usize>()
            && !out.contains(&id)
        {
            out.push(id);
        }
    }
    out.sort_unstable();
    out
}

/// Format CPU IDs as a compact `taskset -c` argument (e.g., `[6, 7, 8]` -> `"6,7,8"`).
#[must_use]
pub fn format_cpu_list(cpus: &[usize]) -> String {
    cpus.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Parse orchestration mode text (`auto`, `single_model`, `orchestrator`).
#[must_use]
pub fn parse_orchestration_mode(raw: &str) -> OrchestrationMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "single" | "single_model" | "single-model" => OrchestrationMode::SingleModel,
        "orchestrator" | "multi" => OrchestrationMode::Orchestrator,
        _ => OrchestrationMode::Auto,
    }
}

/// Parse child lifeline text (`free_immediately`, `idle_ttl[:secs]`, `wait_for_user`).
#[must_use]
pub fn parse_child_lifeline(raw: &str, idle_ttl_secs: Option<u64>) -> ChildLifelinePolicy {
    let lower = raw.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "wait" | "wait_for_user" | "wait-for-user" | "keep" | "keep_alive" | "persistent"
    ) {
        return ChildLifelinePolicy::WaitForUser;
    }
    if let Some(secs_str) = lower.strip_prefix("idle_ttl:")
        && let Ok(secs) = secs_str.trim().parse::<u64>()
    {
        return ChildLifelinePolicy::IdleTtl { secs: secs.max(1) };
    }
    if matches!(
        lower.as_str(),
        "idle_ttl" | "idle-ttl" | "ttl" | "keep_warm"
    ) {
        return ChildLifelinePolicy::IdleTtl {
            secs: idle_ttl_secs.unwrap_or(30).max(1),
        };
    }
    if let Some(secs) = idle_ttl_secs
        && secs > 0
        && lower.is_empty()
    {
        return ChildLifelinePolicy::IdleTtl { secs };
    }
    ChildLifelinePolicy::FreeImmediately
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn normalize_http_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("unix://")
        || trimmed.starts_with("http+unix://")
    {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn default_socket_path() -> PathBuf {
    default_runtime_socket_path("wisp.sock", "wisp")
}

/// Default Unix Domain Socket path for managed `llama-server` instances on Linux.
#[must_use]
pub fn default_llama_unix_socket(file_name: &str) -> PathBuf {
    let prefix = file_name.trim_end_matches(".sock");
    default_runtime_socket_path(file_name, prefix)
}

fn default_runtime_socket_path(file_name: &str, fallback_prefix: &str) -> PathBuf {
    if let Some(runtime_dir) = dirs::runtime_dir() {
        return runtime_dir.join(file_name);
    }
    let user = env::var("USER")
        .or_else(|_| env::var("LOGNAME"))
        .unwrap_or_else(|_| "user".to_string());
    let safe_user: String = user
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    env::temp_dir().join(format!("{fallback_prefix}-{safe_user}.sock"))
}

fn default_sessions_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("sessions")
}
