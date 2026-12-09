//! Declarative `wisp.setup(...)` override contracts and Lua extension descriptors.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Deserializer, Serialize};

use crate::capabilities::{Capability, CapabilitySet};

/// Configuration for the LuaJIT runtime and resource quotas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaRuntimeConfig {
    /// Global user configuration script path (`~/.config/wisp/init.lua`).
    pub user_init_path: Option<PathBuf>,
    /// Project-local configuration script path (`.wisp/init.lua`, trust-gated).
    pub workspace_init_path: Option<PathBuf>,
    /// Path to trusted workspace script SHA-256 registry TSV.
    pub trust_path: Option<PathBuf>,
    /// Maximum Lua VM instructions allowed per hook call.
    pub max_instructions_per_hook: u32,
    /// Maximum Lua heap memory allowed in KiB.
    pub max_memory_kib: usize,
    /// Granted sandbox permissions.
    pub capabilities: CapabilitySet,
    /// Logical CPU IDs assigned to pin the LuaJIT worker (`harness_cpu_ids`).
    pub harness_cpus: Vec<usize>,
}

impl Default for LuaRuntimeConfig {
    fn default() -> Self {
        Self {
            user_init_path: None,
            workspace_init_path: None,
            trust_path: None,
            max_instructions_per_hook: 250_000,
            max_memory_kib: 16 * 1024,
            capabilities: CapabilitySet::from_iter_caps([
                Capability::FsRead,
                Capability::IdeRpc,
                Capability::Infer,
            ]),
            harness_cpus: Vec::new(),
        }
    }
}

/// Endpoint path overrides for custom or OpenAI-compatible backends.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaBackendPathsOverrides {
    /// Chat completion endpoint path override.
    pub chat: Option<String>,
    /// Model discovery endpoint path override.
    pub models: Option<String>,
    /// Readiness/health check endpoint path override.
    pub health: Option<String>,
}

/// Protocol dialect and capability flags for any inference backend.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaBackendCapabilitiesOverrides {
    /// Whether the backend/model supports OpenAI tool calling (default `true`).
    pub supports_tools: Option<bool>,
    /// Forward `llama.cpp`-specific fields (`id_slot`, `cache_prompt`, `min_p`, `repeat_penalty`, `grammar`, `chat_template_kwargs`).
    pub send_llama_fields: Option<bool>,
    /// Forward `reasoning_effort` in OpenAI-compatible chat payloads (`None` = auto).
    pub send_reasoning_effort: Option<bool>,
}

/// `llama-server` process flags nested inside `backend.llama` / `fast_backend.llama`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlamaOverrides {
    /// Binary path or name.
    pub bin: Option<String>,
    /// GGUF model file path.
    pub model: Option<String>,
    /// Bind host address or Unix socket path.
    pub host: Option<String>,
    /// Bind TCP port.
    pub port: Option<u16>,
    /// Context size (`-c`).
    pub ctx_size: Option<u32>,
    /// Thread count (`-t`).
    pub threads: Option<usize>,
    /// Parallel slots (`-np`).
    pub parallel: Option<u32>,
    /// Enable Flash Attention (`-fa`).
    pub flash_attn: Option<bool>,
    /// KV cache K quantization (`-ctk`).
    pub cache_type_k: Option<String>,
    /// KV cache V quantization (`-ctv`).
    pub cache_type_v: Option<String>,
    /// Logical batch size (`-b`).
    pub batch_size: Option<u32>,
    /// Physical ubatch size (`-ub`).
    pub ubatch_size: Option<u32>,
    /// Enable `--lazy-mode on`.
    pub lazy_mode: Option<bool>,
    /// Arbitrary extra flags passed to `llama-server`.
    #[serde(default, deserialize_with = "deserialize_lua_list")]
    pub extra_args: Vec<String>,
    /// Auto-launch `llama-server` when unreachable.
    pub auto_start: Option<bool>,
}

/// Generic local backend process launcher (`backend.exec` / `fast_backend.exec`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaBackendExecOverrides {
    /// Executable command or path (e.g., `"llama-server"`, `"ollama"`, `"vllm"`).
    pub cmd: Option<String>,
    /// CLI arguments passed to `cmd`.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub args: Option<Vec<String>>,
    /// Extra environment variables passed to the launched backend process.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional working directory for the launched backend process.
    pub cwd: Option<String>,
    /// Readiness probe timeout in seconds (default `20`).
    pub ready_timeout_secs: Option<u64>,
    /// Automatically start this backend on `wispd` startup when unreachable.
    pub auto_start: Option<bool>,
}

/// Unified primary or fast/sidecar backend configuration (`wisp.setup({ backend = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaBackendConfig {
    /// Protocol kind (`"llama_cpp"`, `"ollama"`, `"openai"`, `"mock"`, or aliases like `"vllm"`, `"lmstudio"`, `"openrouter"`, `"custom"`).
    pub kind: Option<String>,
    /// Endpoint URL (`unix:///...`, `http://...`, `https://...`).
    pub url: Option<String>,
    /// Default model identifier served by this backend.
    pub model: Option<String>,
    /// Optional literal Bearer API key (prefer `api_key_env`).
    pub api_key: Option<String>,
    /// Environment variable name holding the Bearer API key.
    pub api_key_env: Option<String>,
    /// Extra HTTP headers attached to every request.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Endpoint path overrides.
    pub paths: Option<LuaBackendPathsOverrides>,
    /// Protocol capability flags.
    pub capabilities: Option<LuaBackendCapabilitiesOverrides>,
    /// Managed `llama-server` flags (when `kind == "llama_cpp"`).
    pub llama: Option<LlamaOverrides>,
    /// Generic backend process launcher (works with any backend kind).
    pub exec: Option<LuaBackendExecOverrides>,
}

/// Model routing, threading, context, and warmup overrides (`wisp.setup({ models = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaModelsOverrides {
    /// Default model tier (`"think"` or `"fast"`).
    pub default_tier: Option<String>,
    /// Explicit `Think` tier model identifier override.
    pub think: Option<String>,
    /// Explicit `Fast` tier model identifier override.
    pub fast: Option<String>,
    /// Primary inference CPU thread count override.
    pub threads: Option<usize>,
    /// Context window (`num_ctx`) override.
    pub num_ctx: Option<u32>,
    /// Startup warm-up mode (`"prefix"`, `"ping"`, `"off"`).
    pub warmup: Option<String>,
    /// Primary KV cache slot ID (`0`).
    pub primary_slot: Option<i32>,
}

/// Hardware and OS safety overrides layered over `profile` (`wisp.setup({ resources = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaResourcesOverrides {
    /// Dedicated physical cores reserved for OS/editor/LSP.
    pub os_reserved_cores: Option<usize>,
    /// Minimum available RAM reserve (MiB).
    pub min_avail_ram_mib: Option<u64>,
    /// Maximum percentage (`10..=95`) of available RAM allocated to model budgets.
    pub max_ram_pct: Option<u64>,
    /// Maximum swap usage (MiB) before triggering pressure trim.
    pub max_swap_used_mib: Option<u64>,
    /// Explicit logical CPU list pinned to `wispd` + tools.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub harness_cpus: Option<Vec<usize>>,
    /// Subagent core policy (`"reserved_core"` or `"serialized"`).
    pub subagent_mode: Option<String>,
}

/// Multi-turn agent execution defaults (`wisp.setup({ agent = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaAgentOverrides {
    /// Default max steps per `wisp run` session.
    pub max_steps: Option<u32>,
    /// Auto-approve edits and commands by default.
    pub auto_approve: Option<bool>,
    /// Rolling compaction token threshold.
    pub compaction_trigger_tokens: Option<u32>,
    /// Default custom harness name or script path.
    pub default_harness: Option<String>,
}

/// Custom named agent/child role declared from Lua (`wisp.setup` or `wisp.register_role`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaRoleSpec {
    /// Target model identifier override.
    pub model: Option<String>,
    /// Base tier (`"fast"` or `"think"`).
    pub tier: Option<String>,
    /// CPU thread count override.
    pub threads: Option<usize>,
    /// Context window override.
    pub num_ctx: Option<u32>,
    /// Lifeline after completion (`"free_immediately"`, `"idle_ttl"`, `"wait_for_user"`).
    pub lifeline: Option<String>,
    /// Idle TTL in seconds when `lifeline == "idle_ttl"`.
    pub idle_ttl_secs: Option<u64>,
    /// Optional role-specific system prompt.
    pub system_prompt: Option<String>,
    /// Reasoning effort (`"off"`, `"low"`, `"high"`).
    pub reasoning_effort: Option<String>,
    /// Generation cap in tokens.
    pub max_tokens: Option<u32>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
}

/// Orchestrator and child-lifeline overrides declared inside `wisp.setup({ orchestrator = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaOrchestratorOverrides {
    /// Orchestration mode (`"auto"`, `"single_model"`, `"orchestrator"`).
    pub mode: Option<String>,
    /// Default child lifeline policy (`"free_immediately"`, `"idle_ttl"`, `"wait_for_user"`).
    pub child_lifeline: Option<String>,
    /// Idle timeout in seconds when `child_lifeline == "idle_ttl"`.
    pub idle_ttl_secs: Option<u64>,
    /// KV slot ID assigned to child turns (`0`).
    pub child_slot: Option<i32>,
    /// Auto-start and manage a dedicated child server from `fast_backend` on demand.
    pub spawn_child_server: Option<bool>,
    /// Named custom child/subagent role definitions.
    #[serde(default)]
    pub roles: BTreeMap<String, LuaRoleSpec>,
}

/// Tool exposure and execution policy overrides declared in `wisp.setup({ tools = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaToolsOverrides {
    /// Hard cap on built-in tools exposed to the model.
    pub max_tools: Option<usize>,
    /// Optional explicit allowlist of tool names.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub enabled: Option<Vec<String>>,
    /// Built-in tool names excluded from schemas and execution.
    #[serde(default, deserialize_with = "deserialize_lua_list")]
    pub disabled: Vec<String>,
    /// Default shell command timeout in seconds.
    pub command_timeout_secs: Option<u64>,
    /// Directory/file names ignored by `find_files`.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub find_ignore: Option<Vec<String>>,
    /// Unified context lines returned by `git_diff` (default 3).
    pub git_diff_context: Option<u32>,
}

/// Verification pipeline overrides declared in `wisp.setup({ verify = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaVerifyOverrides {
    /// Run verification automatically after file edits.
    pub auto_verify: Option<bool>,
    /// Query IDE LSP diagnostics during verification.
    pub lsp_diagnostics: Option<bool>,
    /// Optional shell verification command (e.g., `"cargo check"`).
    pub command: Option<String>,
    /// Verification timeout in seconds.
    pub timeout_secs: Option<u64>,
}

/// IDE integration overrides declared in `wisp.setup({ ide = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaIdeOverrides {
    /// Active IDE adapter (`"auto"`, `"socket"`, `"none"`).
    pub adapter: Option<String>,
    /// Explicit IDE RPC socket (`--ide-socket`).
    pub socket: Option<String>,
    /// Maximum LSP diagnostics included per prompt turn.
    pub max_diagnostics: Option<usize>,
    /// Prompt the IDE interactively before edits/commands when `!auto_approve`.
    pub interactive_approval: Option<bool>,
}

/// Sandbox resource quota overrides declared in `wisp.setup({ sandbox = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaSandboxOverrides {
    /// Granted sandbox capability names (`fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `infer`).
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub capabilities: Option<Vec<String>>,
    /// Maximum Lua VM instructions per hook/tool call.
    pub max_instructions_per_hook: Option<u32>,
    /// Maximum Lua heap memory in KiB.
    pub max_memory_kib: Option<usize>,
}

/// Prompt formatting and backend template overrides declared in `wisp.setup({ prompt = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaPromptOverrides {
    /// Replacement static system prompt.
    pub system: Option<String>,
    /// Static addendum appended once to the system prompt.
    pub append: Option<String>,
    /// Optional prefix prepended to each user prompt turn.
    pub user_prefix: Option<String>,
    /// Optional suffix appended to each user prompt turn.
    pub user_suffix: Option<String>,
    /// Arbitrary `chat_template_kwargs` forwarded when supported.
    #[serde(default)]
    pub chat_template_kwargs: BTreeMap<String, serde_json::Value>,
    /// Default stop sequences passed to inference backends.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub stop: Option<Vec<String>>,
}

/// Sampling parameters overriding defaults for one reasoning effort tier.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaSamplingOverrides {
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling `top_p`.
    pub top_p: Option<f32>,
    /// Top-K sampling cutoff.
    pub top_k: Option<u32>,
    /// Optional `min_p` threshold.
    pub min_p: Option<f32>,
    /// Presence penalty.
    pub presence_penalty: Option<f32>,
    /// Optional repetition penalty.
    pub repeat_penalty: Option<f32>,
    /// Maximum output tokens per generation turn.
    pub max_tokens: Option<u32>,
}

/// Sampling overrides grouped by reasoning effort (`off`, `low`, `high`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaSamplingProfiles {
    /// Overrides applied when `reasoning_effort == Off`.
    pub off: Option<LuaSamplingOverrides>,
    /// Overrides applied when `reasoning_effort == Low`.
    pub low: Option<LuaSamplingOverrides>,
    /// Overrides applied when `reasoning_effort == High`.
    pub high: Option<LuaSamplingOverrides>,
}

/// Minimal raw numeric hardware snapshot exposed to Lua (`wisp.sys.info()`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LuaSysInfo {
    /// Physical CPU cores.
    pub physical_cores: usize,
    /// Preferred high-throughput compute cores (P-cores on hybrid CPUs).
    pub preferred_cores: usize,
    /// Logical CPU threads.
    pub logical_cpus: usize,
    /// Total installed RAM in MiB.
    pub total_ram_mib: u64,
    /// Currently available RAM in MiB.
    pub available_ram_mib: u64,
    /// Currently used swap space in MiB.
    pub swap_used_mib: u64,
    /// 1-minute system load average.
    pub load_avg_1m: f32,
}

/// Declarative or dynamically computed machine mode policy (`wisp.register_mode`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaModeSpec {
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
    /// Concurrency gate policy (`"mutual_exclusion"`, `"throttled_concurrent"`, `"parallel_budgeted"`).
    pub concurrency_gate: Option<String>,
}

/// Streamlined, strict `wisp.setup({...})` declaration decoded from `init.lua`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaConfigOverrides {
    /// Active machine profile preset (`"daily_driver"`, `"pure_ai"`, `"eco"`) or custom mode name.
    pub profile: Option<String>,
    /// Primary inference backend configuration (`kind`, `url`, `model`, auth, `llama`, `exec`).
    pub backend: Option<LuaBackendConfig>,
    /// Optional co-resident fast/sidecar backend configuration.
    pub fast_backend: Option<LuaBackendConfig>,
    /// Model selection, threading, context window, and warmup defaults.
    pub models: Option<LuaModelsOverrides>,
    /// Hardware and OS safety overrides layered over `profile`.
    pub resources: Option<LuaResourcesOverrides>,
    /// Multi-turn agent execution defaults (`max_steps`, `auto_approve`, compaction, default harness).
    pub agent: Option<LuaAgentOverrides>,
    /// Orchestration and child-lifeline overrides.
    pub orchestrator: Option<LuaOrchestratorOverrides>,
    /// Tool allowlist/denylist overrides.
    pub tools: Option<LuaToolsOverrides>,
    /// Verification pipeline overrides.
    pub verify: Option<LuaVerifyOverrides>,
    /// IDE adapter and diagnostic limits.
    pub ide: Option<LuaIdeOverrides>,
    /// Prompt formatting, template kwargs, and stop overrides.
    pub prompt: Option<LuaPromptOverrides>,
    /// Per-reasoning-effort sampling overrides.
    pub sampling: Option<LuaSamplingProfiles>,
    /// Lua sandbox capability and quota overrides.
    pub sandbox: Option<LuaSandboxOverrides>,
    /// Custom or overridden machine mode specs (`wisp.setup({ modes = ... })`).
    #[serde(default)]
    pub modes: BTreeMap<String, LuaModeSpec>,
}

fn deserialize_lua_list<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(deserialize_opt_lua_list(deserializer)?.unwrap_or_default())
}

fn deserialize_opt_lua_list<'de, D, T>(deserializer: D) -> Result<Option<Vec<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum SeqOrEmptyMap<T> {
        List(Vec<T>),
        Map(serde_json::Map<String, serde_json::Value>),
    }

    let opt = Option::<SeqOrEmptyMap<T>>::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(SeqOrEmptyMap::List(v)) => Ok(Some(v)),
        Some(SeqOrEmptyMap::Map(m)) if m.is_empty() => Ok(Some(Vec::new())),
        Some(SeqOrEmptyMap::Map(_)) => Err(serde::de::Error::custom(
            "expected list or empty `{}` table",
        )),
    }
}

/// Custom tool registered from Lua (`wisp.register_tool`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LuaToolDescriptor {
    /// Tool function name.
    pub name: String,
    /// Concise description exposed to the model.
    pub description: String,
    /// JSON Schema for tool arguments.
    pub parameters: serde_json::Value,
    /// Capability required to execute this tool.
    #[serde(default = "default_fs_read_cap")]
    pub capability: Capability,
}

const fn default_fs_read_cap() -> Capability {
    Capability::FsRead
}

/// Custom harness registered from Lua (`wisp.register_harness`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessDescriptor {
    /// Harness name.
    pub name: String,
    /// Short description shown in diagnostics/help.
    pub description: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sandbox_denies_shell_and_net_while_allowing_read_and_ide() {
        let cfg = LuaRuntimeConfig::default();
        assert!(cfg.capabilities.allows(Capability::FsRead));
        assert!(cfg.capabilities.allows(Capability::IdeRpc));
        assert!(cfg.capabilities.allows(Capability::Infer));
        assert!(!cfg.capabilities.allows(Capability::Shell));
        assert!(!cfg.capabilities.allows(Capability::Net));
        assert!(!cfg.capabilities.allows(Capability::FsWrite));
    }

    #[test]
    fn setup_config_decodes_streamlined_nested_schema_and_rejects_legacy_keys()
    -> Result<(), Box<dyn std::error::Error>> {
        let val = serde_json::json!({
            "profile": "daily_driver",
            "backend": {
                "kind": "openai",
                "url": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
                "model": "gpt-4o-mini",
                "headers": { "X-Custom": "1" },
                "paths": { "chat": "/chat/completions", "models": "/models" },
                "capabilities": { "supports_tools": true, "send_llama_fields": false },
                "exec": { "cmd": "vllm", "args": {}, "auto_start": false }
            },
            "models": { "threads": 6, "warmup": "ping" },
            "resources": { "harness_cpus": {} },
            "agent": { "max_steps": 10, "auto_approve": false },
            "orchestrator": {
                "mode": "orchestrator",
                "child_lifeline": "wait_for_user",
                "idle_ttl_secs": 45,
                "spawn_child_server": true,
                "roles": {
                    "triage": { "model": "qwen:0.6b", "lifeline": "free_immediately" }
                }
            },
            "tools": { "max_tools": 4, "disabled": {}, "find_ignore": [".git", "target"] },
            "verify": { "auto_verify": true, "command": "cargo check" },
            "ide": { "adapter": "auto", "interactive_approval": true },
            "prompt": { "system": "custom sys", "append": "keep minimal", "stop": {} },
            "sandbox": { "capabilities": ["fs_read", "ide_rpc", "infer"] },
            "modes": {
                "daily_driver": {
                    "description": "Balanced workstation default",
                    "concurrency_gate": "throttled_concurrent"
                }
            }
        });
        let parsed: LuaConfigOverrides = serde_json::from_value(val)?;
        assert_eq!(parsed.profile.as_deref(), Some("daily_driver"));
        assert_eq!(
            parsed.backend.as_ref().and_then(|b| b.kind.as_deref()),
            Some("openai")
        );
        assert_eq!(parsed.models.as_ref().and_then(|m| m.threads), Some(6));
        assert_eq!(
            parsed
                .resources
                .as_ref()
                .and_then(|r| r.harness_cpus.as_ref())
                .map(Vec::len),
            Some(0)
        );
        assert_eq!(parsed.tools.as_ref().map(|t| t.disabled.len()), Some(0));
        assert_eq!(
            parsed
                .modes
                .get("daily_driver")
                .and_then(|m| m.description.as_deref()),
            Some("Balanced workstation default")
        );

        let legacy = serde_json::json!({ "llamacpp_url": "http://127.0.0.1:8080" });
        assert!(serde_json::from_value::<LuaConfigOverrides>(legacy).is_err());
        Ok(())
    }
}
