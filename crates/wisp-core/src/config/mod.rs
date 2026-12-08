//! Runtime configuration, `llama-server` launch specs, and XDG path resolution for `wisp`.

mod env;
pub mod parsers;
pub mod paths;
pub mod types;

use std::collections::BTreeMap;
use std::path::PathBuf;

use wisp_proto::{
    BackendKind, MachineProfile, ModelTier, OrchestrationMode, SubagentSchedulingMode, WarmupMode,
};

use crate::conf::load_conf_file;
use crate::error::CoreError;

pub use parsers::{
    apply_profile_or_mode, format_cpu_list, normalize_http_url, parse_backend_kind,
    parse_backend_kind_strict, parse_child_lifeline, parse_cpu_list, parse_machine_profile_strict,
    parse_model_tier, parse_orchestration_mode, parse_reasoning_effort, parse_subagent_mode,
    parse_warmup_mode,
};
pub use paths::{
    default_conf_path, default_llama_unix_socket, default_lua_init_path, default_trust_path,
};
pub use types::{
    BackendExecConfig, IdeConfig, LlamaServerConfig, ModeSpec, OrchestratorConfig, PromptConfig,
    RoleConfig, SamplingOverride, SamplingProfilesConfig, ToolPolicyConfig, VerifyConfig,
};

use self::paths::{default_sessions_dir, default_socket_path};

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
        let conf_path = std::env::var_os("WISP_CONF")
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
