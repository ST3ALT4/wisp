//! Configuration sub-structures for unified backends, models, resources, agent, roles, tools, verify, prompt, sampling, IDE, and sandbox.

use std::collections::BTreeMap;
use std::path::PathBuf;

use wisp_proto::{BackendKind, ChildLifelinePolicy, ReasoningEffort, WorksAs};

use super::paths::default_llama_unix_socket;
use super::{
    DEFAULT_MAX_MEM_STALL_PCT, DEFAULT_MAX_SWAP_USED_MIB, DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL,
};
use crate::ConfigError;

/// Speculative decoding flags for a managed `llama-server` (`models.<key>.speculative`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeculativeConfig {
    /// `--spec-type` value (`ngram-mod`, `draft-simple`, ...); `None` with `draft` set means `draft-simple`.
    pub kind: Option<String>,
    /// Draft model GGUF path (`--spec-draft-model`).
    pub draft: Option<String>,
    /// `--spec-draft-n-max`.
    pub max: Option<u32>,
    /// `--spec-draft-n-min`.
    pub min: Option<u32>,
    /// `--spec-draft-p-min`.
    pub p_min: Option<f32>,
    /// Draft model threads (`-td`).
    pub threads: Option<usize>,
    /// Draft placement: `None`/`"auto"` = where its model runs, `"cpu"`,
    /// or a device id from `llama-server --list-devices`.
    pub device: Option<String>,
}

/// Default KV cache quantization for wisp-run servers (`-ctk`/`-ctv`; needs flash attention).
pub const DEFAULT_KV_CACHE_TYPE: &str = "q8_0";
/// Default logical batch size (`-b`).
pub const DEFAULT_BATCH_SIZE: u32 = 512;
/// Default physical ubatch size (`-ub`).
pub const DEFAULT_UBATCH_SIZE: u32 = 256;
/// Default minimum chunk reused from the KV cache after an edit (`--cache-reuse`).
pub const DEFAULT_CACHE_REUSE: u32 = 256;

/// Managed `llama-server` launch settings for one model (`models.<key>` in Lua).
#[derive(Debug, Clone, PartialEq)]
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
    /// Optional prompt-processing thread count (`-tb`); derived from topology when `None`.
    pub threads_batch: Option<usize>,
    /// Optional speculative decoding settings.
    pub speculative: Option<SpeculativeConfig>,
    /// `--cache-reuse` chunk size (`0` = off).
    pub cache_reuse: u32,
    /// Optional weight loading mode (`-lm`).
    pub load_mode: Option<String>,
    /// Optional busy-poll level (`--poll`).
    pub poll: Option<u32>,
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
    /// Run on the reserved side cores (`placement = "side"`) instead of the main compute cores.
    pub side: bool,
    /// Where this model runs: `None`/`"auto"` = the first that holds it: dedicated GPU, integrated GPU, CPU,
    /// `"cpu"` = the CPU, anything else = that device id.
    pub device: Option<String>,
    /// Layers to put on the GPU (`-ngl`); `None` = as many as fit.
    pub gpu_layers: Option<u32>,
    /// Lua names of the fields the model's own config sets; `on_server_start` leaves them alone.
    pub set_by_user: Vec<String>,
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

    /// Default configuration for a wisp-run `llama-server`: flash attention, q8_0 KV cache,
    /// batch 512 / ubatch 256 and `--cache-reuse 256`. Lua `models.<key>.llama` overrides each
    /// field (`flash_attn = false`, `cache_type_k = "f16"`, `cache_reuse = 0`, ...).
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
            threads_batch: None,
            speculative: None,
            cache_reuse: DEFAULT_CACHE_REUSE,
            load_mode: None,
            poll: None,
            parallel: 1,
            flash_attn: true,
            cache_type_k: Some(DEFAULT_KV_CACHE_TYPE.to_string()),
            cache_type_v: Some(DEFAULT_KV_CACHE_TYPE.to_string()),
            batch_size: Some(DEFAULT_BATCH_SIZE),
            ubatch_size: Some(DEFAULT_UBATCH_SIZE),
            lazy_mode: false,
            extra_args: Vec::new(),
            auto_start: false,
            side: false,
            device: None,
            gpu_layers: None,
            set_by_user: Vec::new(),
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

/// Whether `url` names this machine. Told by its host alone; no name is looked up.
#[must_use]
pub fn url_is_local(url: &str) -> bool {
    let own_name = std::fs::read_to_string("/proc/sys/kernel/hostname");
    is_local_url(url, own_name.unwrap_or_default().trim())
}

/// Whether `url` names this machine, which is called `own_name` (empty = not known).
fn is_local_url(url: &str, own_name: &str) -> bool {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.starts_with("unix:");
    };
    if !matches!(scheme.to_ascii_lowercase().as_str(), "http" | "https") {
        return true;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority.rsplit('@').next().unwrap_or_default();
    let host = match host_port.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => host_port.split(':').next().unwrap_or_default(),
    };
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        let ip = ip.to_canonical();
        // A server on all interfaces is written as 0.0.0.0.
        return ip.is_loopback() || ip.is_unspecified();
    }
    let host = host.trim_end_matches('.');
    host.eq_ignore_ascii_case("localhost")
        || (!own_name.is_empty() && host.eq_ignore_ascii_case(own_name))
}

/// One resolved model endpoint: backend protocol/auth plus its served model and managed server flags.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendConfig {
    /// Active protocol kind (`LlamaCpp`, `Ollama`, `OpenAi`, `Mock`).
    pub kind: BackendKind,
    /// Optional explicit endpoint URL (`unix://...`, `http://...`, `https://...`).
    pub url: Option<String>,
    /// Whether the server runs on another machine (`None` = [`Self::is_remote`] tells by the URL).
    pub remote: Option<bool>,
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
            remote: None,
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

    /// Whether the server runs on another machine, so that this one's cores and memory say
    /// nothing about it: `remote` if set, else by the host in the URL. No name is looked up.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        self.remote
            .unwrap_or_else(|| !url_is_local(&self.effective_url()))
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

    /// Whether wisp launches this model's server itself (`file = ...` GGUF or `exec.cmd`).
    #[must_use]
    pub fn is_wisp_managed(&self) -> bool {
        self.exec.cmd.is_some()
            || (self.kind == BackendKind::LlamaCpp && self.llama.model.is_some())
    }

    /// Whether two endpoints reach the same server (same kind and URL).
    #[must_use]
    pub fn same_server(&self, other: &Self) -> bool {
        self.kind == other.kind && self.effective_url() == other.effective_url()
    }

    /// Resolve final HTTP headers including optional `Authorization: Bearer ...` from `api_key` or `api_key_env`.
    pub fn resolved_headers(&self) -> Result<BTreeMap<String, String>, ConfigError> {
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
                    ConfigError::Invalid(format!(
                        "backend api_key_env '{env_name}' is not set in environment"
                    ))
                })?;
                let trimmed = val.trim().to_string();
                if trimmed.is_empty() {
                    return Err(ConfigError::Invalid(format!(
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

/// Main model name, thread/context override, and warmup, derived from `roles.main`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsConfig {
    /// Served model name of `roles.main` (`None` = whatever the backend serves).
    pub main: Option<String>,
    /// Explicit CPU inference thread count override.
    pub threads: Option<usize>,
    /// Explicit context window (`num_ctx`) override.
    pub num_ctx: Option<u32>,
    /// Prefill main's KV prefix (system prompt + tools) at daemon start and on `wisp warm`.
    /// On exactly when main's model has `preload = true`.
    pub warmup: bool,
    /// Primary KV cache slot pinned for the active agent loop.
    pub primary_slot: i32,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            main: None,
            threads: None,
            num_ctx: None,
            warmup: true,
            primary_slot: 0,
        }
    }
}

/// Hardware and OS resource safety overrides (`machine` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourcePolicyConfig {
    /// Optional explicit physical core reserve for OS/editor/LSP (`None` = from active profile/mode).
    pub reserve_cores: Option<usize>,
    /// Optional explicit minimum available RAM floor (MiB) (`None` = from active profile/mode).
    pub keep_free_ram_mib: Option<u64>,
    /// Optional explicit percentage cap (`10..=95`) of available RAM for model budgets.
    pub max_ram_pct: Option<u64>,
    /// Optional inference thread cap on top of the active mode (`machine.max_threads`).
    pub max_threads: Option<usize>,
    /// Optional context window cap on top of the active mode (`machine.max_ctx`).
    pub max_ctx: Option<u32>,
    /// Maximum swap usage (MiB) allowed before memory pressure trimming triggers.
    pub max_swap_used_mib: u64,
    /// Memory-stall share (PSI `some avg10`, percent) that counts as pressure (`0` = PSI off).
    pub max_mem_stall_pct: u8,
    /// Seconds without any run or ask after which wisp stops its managed model servers and frees
    /// their RAM (`0` = never). The next request starts them again.
    pub idle_unload_secs: u64,
    /// Optional explicit list of logical CPU IDs for `wispd` + tools (`WISP_HARNESS_CPUS`).
    pub harness_cpus: Option<Vec<usize>>,
}

impl Default for ResourcePolicyConfig {
    fn default() -> Self {
        Self {
            reserve_cores: None,
            keep_free_ram_mib: None,
            max_ram_pct: None,
            max_threads: None,
            max_ctx: None,
            max_swap_used_mib: DEFAULT_MAX_SWAP_USED_MIB,
            max_mem_stall_pct: DEFAULT_MAX_MEM_STALL_PCT,
            idle_unload_secs: 0,
            harness_cpus: None,
        }
    }
}

/// What `--continue` sends back to the model (`agent.continue_with`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ContinueWith {
    /// Prompts and final answers: a small context, but the model must read files again.
    #[default]
    Answers,
    /// Everything as it was sent, tool results and thinking included: keeps what the model has
    /// read, at the cost of context. Whether the KV cache still matches is up to the chat template.
    Full,
}

impl ContinueWith {
    /// The name used in Lua.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Answers => "answers",
            Self::Full => "full",
        }
    }
}

/// Multi-turn agent execution defaults (`agent` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentPolicyConfig {
    /// Steps after which a run stops (`None` = no limit).
    pub max_steps: Option<u32>,
    /// Apply edits and run commands without asking (edits inside `.git` are always asked about).
    pub auto_approve: bool,
    /// Stop an answer when the model only repeats itself.
    pub stop_repeats: bool,
    /// Optional token threshold triggering rolling history compaction (`WISP_COMPACT_AT_TOKENS`).
    pub compaction_trigger_tokens: Option<u32>,
    /// Share of the context window, in percent, that triggers it when no token count is set.
    pub compaction_trigger_pct: u32,
    /// Role whose model adds short notes (decisions, plan) to the deterministic compaction
    /// digest. `None` (default) = deterministic digest only.
    pub compaction_summarizer: Option<String>,
    /// Longest wait for `compaction_summarizer` before falling back to the digest.
    pub compaction_timeout_secs: u64,
    /// Newest messages compaction keeps word for word.
    pub compaction_keep_recent: usize,
    /// Run `compaction_summarizer` even on main's server, where it replaces main's KV cache.
    pub compaction_summarizer_on_main: bool,
    /// Replaces the built-in system prompt of `compaction_summarizer`.
    pub compaction_system_prompt: Option<String>,
    /// What a continued chat sends back to the model.
    pub continue_with: ContinueWith,
    /// Optional default custom Lua harness name or path (`WISP_HARNESS`).
    pub default_harness: Option<String>,
}

impl Default for AgentPolicyConfig {
    fn default() -> Self {
        Self {
            max_steps: None,
            auto_approve: false,
            stop_repeats: true,
            compaction_trigger_tokens: None,
            compaction_trigger_pct: 75,
            compaction_summarizer: None,
            compaction_timeout_secs: 120,
            compaction_keep_recent: 4,
            compaction_summarizer_on_main: false,
            compaction_system_prompt: None,
            continue_with: ContinueWith::Answers,
            default_harness: None,
        }
    }
}

/// LuaJIT sandbox script paths, permissions, and quotas (`lua` in Lua).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxConfig {
    /// Optional explicit path to user `init.lua` (`WISP_LUA_INIT`).
    pub init_path: Option<PathBuf>,
    /// Optional explicit capability list granted to Lua scripts (`lua.capabilities` or `WISP_LUA_CAPS`).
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
            max_instructions_per_hook: wisp_lua::DEFAULT_MAX_INSTRUCTIONS_PER_HOOK,
            max_memory_kib: wisp_lua::DEFAULT_MAX_MEMORY_KIB,
        }
    }
}

/// Custom or built-in machine mode specification (configured via Lua `wisp.register_mode` or `wisp.setup({ modes = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModeSpec {
    /// Human-readable description of what this mode configures and protects.
    pub description: Option<String>,
    /// Physical cores reserved for OS/desktop/editor.
    pub reserve_cores: Option<usize>,
    /// Minimum available RAM reserve (MiB) protecting OS and page cache.
    pub keep_free_ram_mib: Option<u64>,
    /// Maximum percentage (`10..=95`) of available RAM allocated to model budgets.
    pub max_ram_pct: Option<u64>,
    /// Maximum inference threads cap for this mode.
    pub max_threads: Option<usize>,
    /// Largest context window (`num_ctx`) wisp picks in this mode (32768 when unset).
    pub max_ctx: Option<u32>,
    /// Smallest context window wisp picks in this mode, even if memory looks too small for it
    /// (never above `max_ctx` or the model's trained context).
    pub min_ctx: Option<u32>,
    /// Let llama-server prefill also use efficiency cores (hybrid CPUs).
    pub prefill_e_cores: Option<bool>,
    /// OS `nice` priority applied to tool/build child processes (`-20..=19`).
    pub nice_level: Option<i8>,
    /// Tokio daemon worker thread count (`1..=4`).
    pub daemon_worker_threads: Option<usize>,
    /// Parallel jobs for build tools (`None` = from the host; 1 while it is overloaded).
    pub build_jobs: Option<usize>,
}

/// A custom role (`roles.<name>`), resolved to its model's endpoint.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoleConfig {
    /// `models` key this role runs (`None` = main's model).
    pub model_key: Option<String>,
    /// Endpoint of that model (`None` = main's endpoint).
    pub backend: Option<BackendConfig>,
    /// Served model name (`None` = main's).
    pub model: Option<String>,
    /// What happens to an on-demand server after a turn (`None` = unload).
    pub lifeline: Option<ChildLifelinePolicy>,
    /// Keep the server per `lifeline` even after a failed turn (default: free it so the next
    /// task starts on a clean server and KV slot).
    pub keep_on_error: bool,
    /// Optional role-specific system prompt.
    pub system_prompt: Option<String>,
    /// Put `system_prompt` after the newest message instead of after the shared system prompt.
    pub system_prompt_at_end: bool,
    /// Reasoning effort level for this role.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Optional maximum generation tokens.
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
    /// Send thinking back within a run (`None` = yes).
    pub keep_thinking: Option<bool>,
}

/// Least RAM (MiB) a config may ask to keep free.
pub const MIN_FREE_RAM_MIB: u64 = 256;

/// Assistant role (`roles.assistant`): a second model next to main,
/// as a thinker (main asks it) or a worker (main hands it tasks).
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantConfig {
    /// `models` key of the assistant.
    pub model_key: String,
    /// Resolved endpoint of the assistant model.
    pub backend: BackendConfig,
    /// Expose the `ask_assistant` tool to the main model.
    pub on_ask: bool,
    /// Consult automatically after repeated verify failures.
    pub on_stuck: bool,
    /// Maximum consultations per run.
    pub max_calls: u32,
    /// Advice length cap in tokens.
    pub max_tokens: u32,
    /// Assistant reasoning effort.
    pub reasoning: ReasoningEffort,
    /// Transcript token budget per consultation.
    pub context_tokens: u32,
    /// What happens to a wisp-managed assistant server after each consultation. `None` (the
    /// default) keeps it loaded. It starts at its first call, or with the daemon when it is
    /// preloaded and this is `None`.
    pub after: Option<ChildLifelinePolicy>,
    /// Keep the server per `after` even after a failed consultation (default: free it).
    pub keep_on_error: bool,
    /// `thinker` (main asks it) or `worker` (main hands it tasks).
    pub works_as: WorksAs,
    /// Step cap for one delegated task (`worker` only; `None` = the run's own limit).
    pub max_steps: Option<u32>,
    /// Replaces the built-in brief of a thinker or worker.
    pub system_prompt: Option<String>,
}

impl AssistantConfig {
    /// An assistant on `backend` with the documented defaults (`when = { "ask", "stuck" }`,
    /// 3 calls, 512 tokens, high reasoning, 4096 context tokens, kept loaded).
    #[must_use]
    pub fn with_defaults(model_key: &str, backend: BackendConfig) -> Self {
        Self {
            model_key: model_key.to_string(),
            backend,
            on_ask: false,
            on_stuck: false,
            max_calls: 3,
            max_tokens: 512,
            reasoning: ReasoningEffort::High,
            context_tokens: 4096,
            after: None,
            keep_on_error: false,
            works_as: WorksAs::Thinker,
            max_steps: None,
            system_prompt: None,
        }
    }
}

/// `models` keys bound to the built-in roles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoleKeys {
    /// Key of `roles.main`.
    pub main: Option<String>,
    /// Key of `roles.assistant`.
    pub assistant: Option<String>,
}

/// Custom roles, derived from `roles`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RolesConfig {
    /// `roles.main.reasoning_effort`: default thinking level for main's turns (`None` = `low`,
    /// `high` after repeated failed repairs).
    pub main_reasoning_effort: Option<ReasoningEffort>,
    /// `roles.main.max_tokens`: generation cap for main's turns (`None` = no cap).
    pub main_max_tokens: Option<u32>,
    /// `roles.main.keep_thinking`: send main's thinking back within a run (`None` = yes).
    pub main_keep_thinking: Option<bool>,
    /// Custom roles by name (`main` and `assistant` live elsewhere).
    pub custom: BTreeMap<String, RoleConfig>,
}

/// When shell commands run in the OS sandbox (`tools.sandbox` in Lua).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SandboxMode {
    /// Sandbox when `bwrap` works here, otherwise run without one.
    #[default]
    Auto,
    /// Refuse to run commands when they cannot be sandboxed.
    Required,
    /// Never sandbox.
    Off,
}

/// Environment and sandbox limits for every command wisp runs in the workspace.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShellPolicy {
    /// Secret-looking environment variables still passed to shell commands (e.g. `GITHUB_TOKEN`).
    pub keep_env: Vec<String>,
    /// When commands are sandboxed.
    pub sandbox: SandboxMode,
    /// Let sandboxed commands use the network.
    pub sandbox_network: bool,
    /// Paths outside the workspace sandboxed commands may write (absolute or `~/...`).
    pub sandbox_write: Vec<String>,
    /// More paths sandboxed commands cannot read (absolute or `~/...`).
    pub sandbox_hide: Vec<String>,
}

/// How much of the context window one tool result may fill (`tools.output` in Lua).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolOutputLimits {
    /// Share of the context window in percent.
    pub max_pct: f64,
    /// Upper limit in KiB, however big the window is.
    pub max_kib: usize,
    /// The same for `read_file`, so a model with a big context reads files in fewer calls.
    pub read_max_kib: usize,
}

impl Default for ToolOutputLimits {
    fn default() -> Self {
        Self {
            max_pct: 12.5,
            max_kib: 8,
            read_max_kib: 48,
        }
    }
}

/// Tool filtering and execution timeouts (configured via Lua `wisp.setup({ tools = ... })`).
#[derive(Debug, Clone, PartialEq)]
pub struct ToolPolicyConfig {
    /// Size limits of tool results.
    pub output: ToolOutputLimits,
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
    /// Let file tools reach paths outside the workspace (absolute paths, `..`, symlinks out).
    pub allow_outside_workspace: bool,
    /// What shell commands may see and touch.
    pub shell: ShellPolicy,
    /// Command globs that run without asking (simple commands only: no `;`, `|`, `&`, `>`, ...).
    pub allow_commands: Vec<String>,
    /// Command globs that are always refused, even with auto-approve.
    pub deny_commands: Vec<String>,
}

impl Default for ToolPolicyConfig {
    fn default() -> Self {
        Self {
            output: ToolOutputLimits::default(),
            max_tools: None,
            enabled: None,
            disabled: Vec::new(),
            command_timeout_secs: 30,
            find_ignore: Vec::new(),
            git_diff_context: 3,
            allow_outside_workspace: false,
            shell: ShellPolicy::default(),
            allow_commands: Vec::new(),
            deny_commands: Vec::new(),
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
    /// Project instruction file names tried per directory (`None` or
    /// empty = off).
    pub instruction_files: Option<Vec<String>>,
    /// Byte cap for project instructions in the system prompt (`None` = 32 KiB).
    pub instructions_max_bytes: Option<usize>,
}

impl PromptConfig {
    /// Instruction file names to look for, with defaults applied.
    #[must_use]
    pub fn instruction_file_names(&self) -> Vec<String> {
        self.instruction_files.clone().unwrap_or_default()
    }

    /// Byte cap for project instructions, with the default applied.
    #[must_use]
    pub fn instructions_byte_cap(&self) -> usize {
        self.instructions_max_bytes
            .unwrap_or(crate::paths::DEFAULT_INSTRUCTIONS_MAX_BYTES)
    }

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

/// Sampling overrides for a single reasoning effort tier (the same type Lua `sampling` decodes to).
pub type SamplingOverride = wisp_lua::LuaSamplingOverrides;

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
        // A per-call `max_tokens` (role or request) wins over the tier default.
        let max_tokens = base.max_tokens;
        ov.apply_to(&mut base);
        if max_tokens.is_some() {
            base.max_tokens = max_tokens;
        }
        base
    }
}

/// Editor connection settings (configured via Lua `wisp.setup({ ide = ... })`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdeConfig {
    /// Connect to an editor when there is one.
    pub enabled: bool,
    /// Optional generic IDE RPC socket path.
    pub socket: Option<String>,
    /// Maximum diagnostics captured per snapshot.
    pub max_diagnostics: usize,
    /// Ask in the connected editor (not the terminal) before running a command when
    /// `!auto_approve`. Edits are always shown there.
    pub interactive_approval: bool,
}

impl Default for IdeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            socket: None,
            max_diagnostics: 15,
            interactive_approval: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_is_told_by_the_url_unless_set() {
        for url in [
            "unix:///run/user/1000/wisp.sock",
            "http://localhost:11434",
            "http://LOCALHOST.:11434/v1",
            "http://127.0.0.1:8080",
            "http://127.1.2.3",
            "http://[::1]:8080/v1",
            "http://[::ffff:127.0.0.1]:8080",
            "http://0.0.0.0:8080",
            "https://user:pw@localhost/v1",
            "http://Laptop:8080",
            "mock://localhost",
        ] {
            assert!(is_local_url(url, "laptop"), "{url}");
        }
        for url in [
            "http://100.64.0.12:8080",
            "http://192.168.1.5",
            "https://api.openai.com/v1",
            "HTTPS://api.openai.com/v1",
            "http://localhost.example.com",
            "http://localhost@tower:8080",
            "http://[fd7a::1]:8080",
            "http://tower:11434",
        ] {
            assert!(!is_local_url(url, "laptop"), "{url}");
            assert!(!is_local_url(url, ""), "{url}");
        }

        let mut ep = BackendConfig::primary_default();
        assert!(!ep.is_remote(), "wisp's own server");
        ep.kind = BackendKind::Ollama;
        assert!(!ep.is_remote(), "the default address");
        ep.remote = Some(true);
        assert!(ep.is_remote(), "an SSH tunnel");
        ep.url = Some("http://192.168.1.5:11434".to_string());
        ep.remote = Some(false);
        assert!(!ep.is_remote(), "this machine by its own address");
    }
}
