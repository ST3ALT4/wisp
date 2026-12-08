//! LuaJIT extension contracts, capability sandbox, trust registry, and pure safe worker runtime.

pub mod runtime;
pub mod trust;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

pub use crate::trust::TrustRegistry;

/// Lifecycle hook points exposed to LuaJIT plugins in `init.lua`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    /// Runs once when an agent session initializes.
    OnSessionStart,
    /// Runs once when an agent session finishes.
    OnSessionEnd,
    /// Runs before building the prompt payload for a turn.
    PrePrompt,
    /// Runs after context gathering to customize or trim context slices.
    OnContextPack,
    /// Runs before turn routing to customize `role`, `model`, `reasoning_effort`, or `sampling`.
    OnRoute,
    /// Runs right before an orchestrator child model/server executes a subtask.
    OnChildStart,
    /// Runs right after a child completes; can override `"free"`, `"keep"`, or `"idle_ttl"`.
    OnChildDone,
    /// Runs before executing any tool call; can approve, transform, or deny.
    PreToolCall,
    /// Runs after applying a verified file edit batch.
    PostEdit,
    /// Runs post-edit verification steps cleanly from Lua.
    OnVerify,
    /// Runs when a syntax/compiler/LSP check fails after an edit.
    OnVerifyFail,
    /// Runs before asking the user for interactive diff or command approval.
    OnApproval,
    /// Runs before history compaction to produce a custom digest.
    OnCompact,
    /// Runs after `sysprobe` computes the hardware- and model-adaptive profile.
    OnAdaptiveProfile,
    /// Marks custom harness execution entrypoint.
    OnHarnessRun,
}

impl HookEvent {
    /// Canonical snake_case event name used in `wisp.on(name, fn)` and JSON frames.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnSessionStart => "on_session_start",
            Self::OnSessionEnd => "on_session_end",
            Self::PrePrompt => "pre_prompt",
            Self::OnContextPack => "on_context_pack",
            Self::OnRoute => "on_route",
            Self::OnChildStart => "on_child_start",
            Self::OnChildDone => "on_child_done",
            Self::PreToolCall => "pre_tool_call",
            Self::PostEdit => "post_edit",
            Self::OnVerify => "on_verify",
            Self::OnVerifyFail => "on_verify_fail",
            Self::OnApproval => "on_approval",
            Self::OnCompact => "on_compact",
            Self::OnAdaptiveProfile => "on_adaptive_profile",
            Self::OnHarnessRun => "on_harness_run",
        }
    }

    /// Parse a canonical snake_case event name into [`HookEvent`].
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "on_session_start" => Some(Self::OnSessionStart),
            "on_session_end" => Some(Self::OnSessionEnd),
            "pre_prompt" => Some(Self::PrePrompt),
            "on_context_pack" => Some(Self::OnContextPack),
            "on_route" => Some(Self::OnRoute),
            "on_child_start" => Some(Self::OnChildStart),
            "on_child_done" => Some(Self::OnChildDone),
            "pre_tool_call" => Some(Self::PreToolCall),
            "post_edit" => Some(Self::PostEdit),
            "on_verify" => Some(Self::OnVerify),
            "on_verify_fail" => Some(Self::OnVerifyFail),
            "on_approval" => Some(Self::OnApproval),
            "on_compact" => Some(Self::OnCompact),
            "on_adaptive_profile" => Some(Self::OnAdaptiveProfile),
            "on_harness_run" => Some(Self::OnHarnessRun),
            _ => None,
        }
    }

    /// Single-bit flag for lock-free zero-allocation hook dispatch checks.
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::OnSessionStart => 1 << 0,
            Self::OnSessionEnd => 1 << 1,
            Self::PrePrompt => 1 << 2,
            Self::OnContextPack => 1 << 3,
            Self::OnRoute => 1 << 4,
            Self::OnChildStart => 1 << 5,
            Self::OnChildDone => 1 << 6,
            Self::PreToolCall => 1 << 7,
            Self::PostEdit => 1 << 8,
            Self::OnVerify => 1 << 9,
            Self::OnVerifyFail => 1 << 10,
            Self::OnApproval => 1 << 11,
            Self::OnCompact => 1 << 12,
            Self::OnAdaptiveProfile => 1 << 13,
            Self::OnHarnessRun => 1 << 14,
        }
    }
}

/// Explicit host capability permissions granted to sandboxed Lua extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Read files inside the workspace root.
    FsRead,
    /// Write files inside the workspace root via patch verification.
    FsWrite,
    /// Spawn bounded verification or custom commands.
    Shell,
    /// Perform outbound HTTP/MCP network requests.
    Net,
    /// Interact with the active IDE bridge (`wisp-ide`).
    IdeRpc,
    /// Invoke configured local inference backends and child lifelines (`wisp.infer`, `wisp.child`).
    Infer,
}

/// Immutable permission set enforced by the LuaJIT runtime sandbox.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilitySet {
    granted: BTreeSet<Capability>,
}

impl CapabilitySet {
    /// Create a capability set containing the specified permissions.
    #[must_use]
    pub fn from_iter_caps(caps: impl IntoIterator<Item = Capability>) -> Self {
        Self {
            granted: caps.into_iter().collect(),
        }
    }

    /// Return `true` if `cap` is explicitly allowed.
    #[must_use]
    pub fn allows(&self, cap: Capability) -> bool {
        self.granted.contains(&cap)
    }

    /// Return the number of granted capabilities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.granted.len()
    }

    /// Return `true` when zero host capabilities are granted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.granted.is_empty()
    }
}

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

/// `llama-server` configuration overrides passed from `wisp.setup({ llama = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaOverrides {
    /// Binary path or name.
    pub bin: Option<String>,
    /// GGUF model file path.
    pub model: Option<String>,
    /// Bind host address.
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
    #[serde(default, deserialize_with = "deserialize_lua_string_list")]
    pub extra_args: Vec<String>,
    /// Auto-launch `llama-server` when unreachable.
    pub auto_start: Option<bool>,
}

/// Custom named agent/child role declared from Lua (`wisp.setup` or `wisp.register_role`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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
pub struct LuaOrchestratorOverrides {
    /// Orchestration mode (`"auto"`, `"single_model"`, `"orchestrator"`).
    pub mode: Option<String>,
    /// Default child lifeline policy (`"free_immediately"`, `"idle_ttl"`, `"wait_for_user"`).
    pub child_lifeline: Option<String>,
    /// Idle timeout in seconds when `child_lifeline == "idle_ttl"`.
    pub idle_ttl_secs: Option<u64>,
    /// KV slot ID assigned to child turns (`0`).
    pub child_slot: Option<i32>,
    /// Auto-start and manage a dedicated child `llama-server` from `[fast_llama]` on demand.
    pub spawn_child_server: Option<bool>,
    /// Named custom child/subagent role definitions.
    #[serde(default)]
    pub roles: BTreeMap<String, LuaRoleSpec>,
}

/// Tool exposure and execution policy overrides declared in `wisp.setup({ tools = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaToolsOverrides {
    /// Hard cap on built-in tools exposed to the model.
    pub max_tools: Option<usize>,
    /// Optional explicit allowlist of tool names.
    #[serde(default, deserialize_with = "deserialize_opt_lua_string_list")]
    pub enabled: Option<Vec<String>>,
    /// Built-in tool names excluded from schemas and execution.
    #[serde(default, deserialize_with = "deserialize_lua_string_list")]
    pub disabled: Vec<String>,
    /// Default shell command timeout in seconds.
    pub command_timeout_secs: Option<u64>,
    /// Directory/file names ignored by `find_files`.
    #[serde(default, deserialize_with = "deserialize_opt_lua_string_list")]
    pub find_ignore: Option<Vec<String>>,
    /// Unified context lines returned by `git_diff` (default 3).
    pub git_diff_context: Option<u32>,
}

/// Verification pipeline overrides declared in `wisp.setup({ verify = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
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
pub struct LuaIdeOverrides {
    /// Active IDE adapter (`"auto"`, `"none"`).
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
pub struct LuaSandboxOverrides {
    /// Granted sandbox capability names (`fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `infer`).
    #[serde(default, deserialize_with = "deserialize_opt_lua_string_list")]
    pub capabilities: Option<Vec<String>>,
    /// Maximum Lua VM instructions per hook/tool call.
    pub max_instructions_per_hook: Option<u32>,
    /// Maximum Lua heap memory in KiB.
    pub max_memory_kib: Option<usize>,
}

/// Harness and `llama.cpp` overrides declared via `wisp.setup({...})` in `init.lua`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LuaConfigOverrides {
    /// Active backend (`llama_cpp`, `ollama`, `mock`).
    pub backend: Option<String>,
    /// Machine workload preset (`daily_driver`, `pure_ai`, `eco`).
    pub machine_profile: Option<String>,
    /// Dedicated physical cores reserved for OS/Neovim/LSP.
    pub os_reserved_cores: Option<usize>,
    /// Primary `Think` `llama-server` URL.
    pub llamacpp_url: Option<String>,
    /// Optional `Fast` sidecar `llama-server` URL.
    pub fast_llamacpp_url: Option<String>,
    /// Ollama endpoint URL.
    pub ollama_url: Option<String>,
    /// Default model tier (`fast`, `think`).
    pub default_tier: Option<String>,
    /// Explicit `Fast` tier model identifier.
    pub fast_model: Option<String>,
    /// Explicit `Think` tier model identifier.
    pub think_model: Option<String>,
    /// Primary inference CPU thread count override.
    pub threads: Option<usize>,
    /// Context window (`num_ctx`) override.
    pub num_ctx: Option<u32>,
    /// Explicit logical CPU list pinned to `wispd` + tools.
    #[serde(default)]
    pub harness_cpus: Option<Vec<usize>>,
    /// Startup warm-up mode (`prefix`, `ping`, `off`).
    pub warmup: Option<String>,
    /// Primary KV cache slot ID (`0`).
    pub primary_slot: Option<i32>,
    /// Minimum available RAM reserve (MiB).
    pub min_avail_ram_mib: Option<u64>,
    /// Maximum swap usage (MiB) before triggering pressure trim.
    pub max_swap_used_mib: Option<u64>,
    /// Subagent core policy (`reserved_core`, `serialized`).
    pub subagent_mode: Option<String>,
    /// Rolling compaction token threshold.
    pub compaction_trigger_tokens: Option<u32>,
    /// Default max steps per `run` session.
    pub max_steps: Option<u32>,
    /// Auto-approve edits and commands by default.
    pub auto_approve: Option<bool>,
    /// Replacement static system prompt.
    pub system_prompt: Option<String>,
    /// Static addendum appended to the system prompt.
    pub system_prompt_append: Option<String>,
    /// Default custom harness name or path.
    pub default_harness: Option<String>,
    /// Primary `llama-server` overrides.
    pub llama: Option<LlamaOverrides>,
    /// Sidecar `Fast` `llama-server` overrides.
    pub fast_llama: Option<LlamaOverrides>,
    /// Orchestration and child-lifeline overrides.
    pub orchestrator: Option<LuaOrchestratorOverrides>,
    /// Tool allowlist/denylist overrides.
    pub tools: Option<LuaToolsOverrides>,
    /// Verification pipeline overrides.
    pub verify: Option<LuaVerifyOverrides>,
    /// IDE adapter and diagnostic limits.
    pub ide: Option<LuaIdeOverrides>,
    /// Lua sandbox capability and quota overrides.
    pub sandbox: Option<LuaSandboxOverrides>,
    /// Custom or overridden machine mode specs (`wisp.setup({ modes = ... })`).
    #[serde(default)]
    pub modes: BTreeMap<String, LuaModeSpec>,
    /// Custom backend launch specification (`wisp.setup({ backend_exec = ... })`).
    pub backend_exec: Option<LuaBackendExecOverrides>,
    /// Prompt formatting, template kwargs, and stop overrides (`wisp.setup({ prompt = ... })`).
    pub prompt: Option<LuaPromptOverrides>,
    /// Per-reasoning-effort sampling overrides (`wisp.setup({ sampling = ... })`).
    pub sampling: Option<LuaSamplingProfiles>,
}

/// Custom backend launch and readiness probe specification declared in Lua.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaBackendExecOverrides {
    /// Executable command or path (e.g., `"llama-server"`, `"ollama"`, `"vllm"`).
    pub cmd: Option<String>,
    /// CLI arguments passed to `cmd`.
    #[serde(default, deserialize_with = "deserialize_opt_lua_string_list")]
    pub args: Option<Vec<String>>,
    /// Extra environment variables passed to the launched backend process.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional working directory for the launched backend process.
    pub cwd: Option<String>,
    /// Health probe path appended to `active_backend_url()` (default `"/health"`).
    pub health_path: Option<String>,
    /// Readiness probe timeout in seconds (default `20`).
    pub ready_timeout_secs: Option<u64>,
    /// Automatically start this backend on `wispd` startup when unreachable.
    pub auto_start: Option<bool>,
}

/// Prompt formatting and backend template overrides declared in Lua.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LuaPromptOverrides {
    /// Replacement static system prompt.
    pub system: Option<String>,
    /// Static addendum appended once to the system prompt.
    pub append: Option<String>,
    /// Optional prefix prepended to each user prompt turn.
    pub user_prefix: Option<String>,
    /// Optional suffix appended to each user prompt turn.
    pub user_suffix: Option<String>,
    /// Arbitrary `chat_template_kwargs` forwarded to `llama-server` (e.g., `enable_thinking`).
    #[serde(default)]
    pub chat_template_kwargs: BTreeMap<String, serde_json::Value>,
    /// Default stop sequences passed to inference backends.
    #[serde(default, deserialize_with = "deserialize_opt_lua_string_list")]
    pub stop: Option<Vec<String>>,
}

/// Sampling parameters overriding defaults for one [`ReasoningEffort`] tier.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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
pub struct LuaModeSpec {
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

fn deserialize_lua_string_list<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(deserialize_opt_lua_string_list(deserializer)?.unwrap_or_default())
}

fn deserialize_opt_lua_string_list<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringSeqOrEmptyMap {
        List(Vec<String>),
        Map(serde_json::Map<String, serde_json::Value>),
    }

    let opt = Option::<StringSeqOrEmptyMap>::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(StringSeqOrEmptyMap::List(v)) => Ok(Some(v)),
        Some(StringSeqOrEmptyMap::Map(m)) if m.is_empty() => Ok(Some(Vec::new())),
        Some(StringSeqOrEmptyMap::Map(_)) => Err(serde::de::Error::custom(
            "expected list of strings or empty `{}` table",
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

/// Errors produced when loading or enforcing sandboxed Lua extensions.
#[derive(Debug, Error)]
pub enum LuaRuntimeError {
    /// A hook or tool attempted to use an ungranted host capability.
    #[error("permission denied: capability '{0:?}' not granted to Lua extension")]
    PermissionDenied(Capability),

    /// Workspace Lua script has not been explicitly trusted by the user.
    #[error("untrusted workspace script at {0} (run `wisp trust {0}` to allow)")]
    UntrustedWorkspaceScript(String),

    /// I/O failure communicating with the Lua worker or reading scripts.
    #[error("lua I/O error: {0}")]
    Io(String),

    /// Script execution or protocol error inside the Lua worker.
    #[error("lua runtime error: {0}")]
    Runtime(String),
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
    fn setup_config_decodes_orchestrator_roles_tools_verify_ide_and_empty_lua_lists()
    -> Result<(), Box<dyn std::error::Error>> {
        let val = serde_json::json!({
            "backend": "llama_cpp",
            "threads": 6,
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
            "sandbox": { "capabilities": ["fs_read", "ide_rpc", "infer"] }
        });
        let parsed: LuaConfigOverrides = serde_json::from_value(val)?;
        assert_eq!(parsed.threads, Some(6));
        assert_eq!(
            parsed
                .orchestrator
                .as_ref()
                .and_then(|o| o.roles.get("triage"))
                .and_then(|r| r.lifeline.as_deref()),
            Some("free_immediately")
        );
        assert_eq!(parsed.tools.as_ref().map(|t| t.disabled.len()), Some(0));
        assert_eq!(
            parsed.verify.as_ref().and_then(|v| v.command.as_deref()),
            Some("cargo check")
        );
        assert_eq!(
            parsed.ide.as_ref().and_then(|i| i.adapter.as_deref()),
            Some("auto")
        );
        Ok(())
    }
}
