//! Declarative `wisp.setup(...)` override contracts and Lua extension descriptors.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Deserializer, Serialize};

use crate::capabilities::{Capability, CapabilitySet};

/// Default Lua VM instruction budget per hook or tool call.
pub const DEFAULT_MAX_INSTRUCTIONS_PER_HOOK: u32 = 250_000;

/// Default Lua worker heap limit in KiB.
pub const DEFAULT_MAX_MEMORY_KIB: usize = 16 * 1024;

/// Configuration for the LuaJIT runtime and resource quotas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaRuntimeConfig {
    /// Global user configuration script path (`~/.config/wisp/init.lua`).
    pub user_init_path: Option<PathBuf>,
    /// `user_init_path` is the default place, so a missing file is no error.
    pub user_init_optional: bool,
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
}

impl Default for LuaRuntimeConfig {
    fn default() -> Self {
        Self {
            user_init_path: None,
            user_init_optional: false,
            workspace_init_path: None,
            trust_path: None,
            max_instructions_per_hook: DEFAULT_MAX_INSTRUCTIONS_PER_HOOK,
            max_memory_kib: DEFAULT_MAX_MEMORY_KIB,
            capabilities: crate::runtime::default_worker_capabilities(),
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
    /// Forward `llama.cpp`-specific fields (`id_slot`, `cache_prompt`, `min_p`, `repeat_penalty`, `grammar`, `chat_template_kwargs`).
    pub send_llama_fields: Option<bool>,
    /// Forward `reasoning_effort` in OpenAI-compatible chat payloads (`None` = auto).
    pub send_reasoning_effort: Option<bool>,
}

/// Advanced `llama-server` flags for one managed model (`models.<key>.llama`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlamaOverrides {
    /// Binary path or name.
    pub bin: Option<String>,
    /// Bind host address or Unix socket path (default: per-model Unix socket).
    pub host: Option<String>,
    /// Bind TCP port.
    pub port: Option<u16>,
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
    /// Reuse KV chunks of at least this many tokens after edits (`--cache-reuse`, default 256, 0 = off).
    pub cache_reuse: Option<u32>,
    /// Weight loading mode (`-lm`: `"auto"`, `"mmap"`, `"mlock"`, `"mmap+mlock"`, ...).
    pub load_mode: Option<String>,
    /// Busy-poll level `0..=100` while waiting for work (`--poll`).
    pub poll: Option<u32>,
    /// Arbitrary extra flags passed to `llama-server`.
    #[serde(default, deserialize_with = "deserialize_lua_list")]
    pub extra_args: Vec<String>,
}

/// Generic local backend process launcher (`backends.<name>.exec`).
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

/// Where models run (`wisp.setup({ backends = { <name> = ... } })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaBackendSpec {
    /// Protocol kind (`"llama_cpp"`, `"ollama"`, `"openai"`, `"mock"`; anything else is an error, so vLLM, LM Studio, OpenRouter etc. use `"openai"`).
    pub kind: Option<String>,
    /// Endpoint URL (`unix:///...`, `http://...`, `https://...`); omit for wisp-managed `llama_cpp`.
    pub url: Option<String>,
    /// Whether the server runs on another machine (default: told by the host in `url`).
    pub remote: Option<bool>,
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
    /// Generic backend process launcher (works with any backend kind).
    pub exec: Option<LuaBackendExecOverrides>,
    /// Folders scanned for `*.gguf` files; each file becomes a model named after its file
    /// stem (wisp-managed `llama_cpp` backends only).
    #[serde(default, deserialize_with = "deserialize_lua_list")]
    pub dirs: Vec<String>,
}

/// Speculative decoding settings for one managed model (`models.<key>.speculative`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaSpeculativeSpec {
    /// `--spec-type` (`"ngram-mod"`, `"ngram-simple"`, `"ngram-cache"`, `"draft-simple"`, ...).
    #[serde(rename = "type")]
    pub kind: Option<String>,
    /// Draft model GGUF path (`--spec-draft-model`; implies `draft-simple`).
    pub draft: Option<String>,
    /// Maximum drafted tokens per step (`--spec-draft-n-max`).
    pub max: Option<u32>,
    /// Minimum drafted tokens per step (`--spec-draft-n-min`).
    pub min: Option<u32>,
    /// Minimum draft probability to keep drafting (`--spec-draft-p-min`).
    pub p_min: Option<f32>,
    /// Draft model thread count (`-td`).
    pub threads: Option<usize>,
    /// Where the draft model runs: `"auto"` (default: a detected GPU it fits on, else the CPU),
    /// `"cpu"`, or a device id from `llama-server --list-devices` (`"Vulkan0"`).
    pub device: Option<String>,
}

/// What to load (`wisp.setup({ models = { <key> = ... } })`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaModelSpec {
    /// Name of the `backends` entry this model runs on.
    pub backend: Option<String>,
    /// GGUF file wisp loads into a managed `llama-server` (`llama_cpp` backends without `url`).
    pub file: Option<String>,
    /// Model name served by the backend (remote/Ollama/OpenAI).
    pub name: Option<String>,
    /// Context window (`-c` / `num_ctx`); default from profile.
    pub ctx: Option<u32>,
    /// Decode threads (`-t`); default from profile and sysprobe.
    pub threads: Option<usize>,
    /// Prompt-processing threads (`-tb`); default from profile and sysprobe.
    pub threads_batch: Option<usize>,
    /// Speculative decoding (managed `llama_cpp` only).
    pub speculative: Option<LuaSpeculativeSpec>,
    /// Start this model's managed server when `wispd` starts (default `false`).
    pub preload: Option<bool>,
    /// Whether the model handles OpenAI tool calls (default `true`).
    pub supports_tools: Option<bool>,
    /// CPU placement of a wisp-managed server: `"main"` (compute cores, default) or `"side"`
    /// (one reserved core + SMT sibling, so it can run alongside main).
    pub placement: Option<String>,
    /// Where a wisp-managed model runs: `"auto"` (default), `"cpu"`, or a device id.
    pub device: Option<String>,
    /// Layers to put on the GPU (default: as many as fit).
    pub gpu_layers: Option<u32>,
    /// Advanced `llama-server` flags.
    pub llama: Option<LlamaOverrides>,
}

/// Multi-turn agent execution defaults (`wisp.setup({ agent = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaAgentOverrides {
    /// Default max steps per `wisp run` session.
    pub max_steps: Option<u32>,
    /// Apply edits and run commands without asking.
    pub auto_approve: Option<bool>,
    /// Stop an answer when the model only repeats itself.
    pub stop_repeats: Option<bool>,
    /// When and how older history is folded into a digest.
    pub compaction: Option<LuaCompaction>,
    /// What `--continue` sends back: `"answers"` (default) or `"full"`.
    pub continue_with: Option<String>,
    /// Default custom harness name or script path.
    pub default_harness: Option<String>,
}

/// History compaction (`agent.compaction`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaCompaction {
    /// History size in tokens that triggers it.
    pub trigger_tokens: Option<u32>,
    /// The same as a share of the context window, in percent; `trigger_tokens` wins.
    pub trigger_pct: Option<u32>,
    /// Role (e.g. `"fast"`) that writes notes on top of the deterministic digest.
    pub summarizer: Option<String>,
    /// Seconds to wait for `summarizer` before using the digest alone.
    pub timeout_secs: Option<u64>,
    /// Newest messages kept word for word (default 4).
    pub keep_recent: Option<usize>,
    /// Let `summarizer` run on main's server although that replaces main's KV cache.
    pub summarizer_on_main: Option<bool>,
    /// Replaces the built-in system prompt of `summarizer`.
    pub system_prompt: Option<String>,
}

/// Custom named role (`roles.<name> = {...}`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaRoleSpec {
    /// Key of the `models` entry this role uses (default: `roles.main`).
    pub model: Option<String>,
    /// What happens when this role's turn finishes: `"unload"` (default), `"keep_warm"`, or
    /// `"keep"`.
    pub after: Option<String>,
    /// Seconds to stay loaded when `after = "keep_warm"` (default 30).
    pub keep_warm_secs: Option<u64>,
    /// What happens to its server when a turn fails: `"unload"` (default: free it so the next task
    /// starts clean) or `"keep"` (follow `after`).
    pub on_error: Option<String>,
    /// Extra system prompt text for this role, added after the shared one.
    pub system_prompt: Option<String>,
    /// Where `system_prompt` goes: `"system"` (default) or `"end"` (after the newest message,
    /// so the cached history before it is reused).
    pub system_prompt_at: Option<String>,
    /// Reasoning effort (`"off"`, `"low"`, `"high"`).
    pub reasoning_effort: Option<String>,
    /// Generation cap in tokens.
    pub max_tokens: Option<u32>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Send this role's thinking back with later steps of the same run (default `true`).
    /// `false` drops it from history: less context per step, at some loss of continuity.
    pub keep_thinking: Option<bool>,
}

/// Second model next to main (`roles.assistant`): a thinker main asks or a worker it delegates to.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaAssistantRole {
    /// Key of the `models` entry.
    pub model: Option<String>,
    /// When to call it: `"ask"` (main gets an `ask_assistant` / `delegate` tool) and/or `"stuck"` (after
    /// repeated failed fixes). Required.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub when: Option<Vec<String>>,
    /// What happens to the assistant's model after each consultation: `"unload"`, `"keep_warm"`,
    /// or `"keep"`. Unset: starts at its first call and stays loaded.
    pub after: Option<String>,
    /// Seconds to stay loaded when `after = "keep_warm"` (default 30).
    pub keep_warm_secs: Option<u64>,
    /// What happens to its server when a turn fails: `"unload"` (default: free it so the next task
    /// starts clean) or `"keep"` (follow `after`).
    pub on_error: Option<String>,
    /// Maximum consultations per run (default 3).
    pub max_calls: Option<u32>,
    /// Advice length cap in tokens (default 512).
    pub max_tokens: Option<u32>,
    /// Assistant reasoning effort (`"off"`, `"low"`, `"high"`; default `"high"`).
    pub reasoning_effort: Option<String>,
    /// Transcript token budget sent per consultation (default 4096).
    pub context_tokens: Option<u32>,
    /// `"thinker"` (main asks it for advice; default) or `"worker"` (main hands it tasks with
    /// a `delegate` tool and it does them with the same tools).
    pub works_as: Option<String>,
    /// Step cap for one delegated task (`worker` only, default 8).
    pub max_steps: Option<u32>,
    /// Replaces the built-in brief of a thinker or worker.
    pub system_prompt: Option<String>,
}

/// Tool exposure and execution policy overrides declared in `wisp.setup({ tools = ... })`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaToolsOverrides {
    /// Size limits of tool results.
    pub output: Option<LuaToolOutput>,
    /// Hard cap on built-in tools exposed to the model.
    pub max_tools: Option<usize>,
    /// Optional explicit allowlist of tool names.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub enabled: Option<Vec<String>>,
    /// Built-in tool names excluded from schemas and execution.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub disabled: Option<Vec<String>>,
    /// Default shell command timeout in seconds.
    pub command_timeout_secs: Option<u64>,
    /// Directory/file names ignored by `find_files`.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub find_ignore: Option<Vec<String>>,
    /// Unified context lines returned by `git_diff` (default 3).
    pub git_diff_context: Option<u32>,
    /// Let file tools reach paths outside the workspace (default false).
    pub allow_outside_workspace: Option<bool>,
    /// Secret-looking environment variables still passed to shell commands.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub keep_env: Option<Vec<String>>,
    /// OS sandbox for shell commands; `"auto"` is short for `{ mode = "auto" }`.
    pub sandbox: Option<LuaCommandSandbox>,
    /// Command globs that run without asking (simple commands only).
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub allow_commands: Option<Vec<String>>,
    /// Command globs that are always refused.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub deny_commands: Option<Vec<String>>,
}

/// Size limits of one tool result (`tools.output`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaToolOutput {
    /// Share of the context window one result may fill, in percent.
    pub max_pct: Option<f64>,
    /// Upper limit in KiB, however big the window is.
    pub max_kib: Option<usize>,
    /// The same for `read_file`.
    pub read_max_kib: Option<usize>,
}

/// OS sandbox for shell commands (`tools.sandbox`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaCommandSandbox {
    /// `"auto"`, `"required"` or `"off"`.
    pub mode: Option<String>,
    /// Let sandboxed commands use the network (default false).
    pub network: Option<bool>,
    /// Paths outside the workspace that sandboxed commands may write.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub write: Option<Vec<String>>,
    /// More paths that sandboxed commands cannot read.
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub hide: Option<Vec<String>>,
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
    /// Connect to an editor when there is one (default `true`).
    pub enabled: Option<bool>,
    /// Explicit IDE RPC socket (`--ide-socket`).
    pub socket: Option<String>,
    /// Maximum LSP diagnostics included per prompt turn.
    pub max_diagnostics: Option<usize>,
    /// Ask in the editor (not the terminal) before running a command when `!auto_approve`.
    pub interactive_approval: Option<bool>,
}

/// What Lua scripts may do and use (`wisp.setup({ lua = ... })`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaScriptLimits {
    /// Granted capability names (`fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `infer`).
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
    /// Project instruction file names tried per directory, first match wins
    /// (default: none).
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub instruction_files: Option<Vec<String>>,
    /// Byte cap for project instructions in the system prompt (default 32768).
    pub instructions_max_bytes: Option<usize>,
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

impl LuaSamplingOverrides {
    /// Layer `other` on top: every field it sets replaces this one's.
    pub fn merge(&mut self, other: &Self) {
        let Self {
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            repeat_penalty,
            max_tokens,
        } = other;
        self.temperature = temperature.or(self.temperature);
        self.top_p = top_p.or(self.top_p);
        self.top_k = top_k.or(self.top_k);
        self.min_p = min_p.or(self.min_p);
        self.presence_penalty = presence_penalty.or(self.presence_penalty);
        self.repeat_penalty = repeat_penalty.or(self.repeat_penalty);
        self.max_tokens = max_tokens.or(self.max_tokens);
    }

    /// Overwrite the fields of `base` that this override sets.
    pub fn apply_to(&self, base: &mut wisp_proto::SamplingParams) {
        if let Some(v) = self.temperature {
            base.temperature = v;
        }
        if let Some(v) = self.top_p {
            base.top_p = v;
        }
        if let Some(v) = self.top_k {
            base.top_k = v;
        }
        if self.min_p.is_some() {
            base.min_p = self.min_p;
        }
        if let Some(v) = self.presence_penalty {
            base.presence_penalty = v;
        }
        if self.repeat_penalty.is_some() {
            base.repeat_penalty = self.repeat_penalty;
        }
        if self.max_tokens.is_some() {
            base.max_tokens = self.max_tokens;
        }
    }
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
    pub reserve_cores: Option<usize>,
    /// Minimum available RAM reserve (MiB) protecting OS and page cache.
    pub keep_free_ram_mib: Option<u64>,
    /// Maximum percentage (`10..=95`) of available RAM allocated to model budgets.
    pub max_ram_pct: Option<u64>,
    /// Maximum inference threads cap for this mode.
    pub max_threads: Option<usize>,
    /// Maximum context window (`num_ctx`) cap for this mode.
    pub max_ctx: Option<u32>,
    /// Smallest context window wisp picks in this mode, even if memory looks too small for it.
    pub min_ctx: Option<u32>,
    /// Let llama-server prefill also use efficiency cores (hybrid CPUs).
    pub prefill_e_cores: Option<bool>,
    /// OS `nice` priority applied to tool/build child processes (`-20..=19`).
    pub nice_level: Option<i8>,
    /// Tokio daemon worker thread count (`1..=4`).
    pub daemon_worker_threads: Option<usize>,
    /// Parallel jobs for build tools (`CARGO_BUILD_JOBS`, `make -j`); unset = from the host.
    pub build_jobs: Option<usize>,
}

/// What this machine is and how much of it wisp may use (`wisp.setup({ machine = ... })`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum LuaMachine {
    /// Just a preset name: `machine = "daily_driver"`.
    Preset(String),
    /// A preset plus overrides: `machine = { preset = "eco", max_ram_pct = 50 }`.
    Table(LuaMachineSpec),
}

impl<'de> Deserialize<'de> for LuaMachine {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Decoded by hand so a typo inside the table reports the field, not "no variant matched".
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(s) => Ok(Self::Preset(s)),
            v @ serde_json::Value::Object(_) => serde_json::from_value(v)
                .map(Self::Table)
                .map_err(serde::de::Error::custom),
            _ => Err(serde::de::Error::custom(
                "expected a preset name (\"daily_driver\") or a table ({ preset = ..., max_ram_pct = ... })",
            )),
        }
    }
}

impl LuaMachine {
    /// The preset name, if one was given.
    #[must_use]
    pub fn preset(&self) -> Option<&str> {
        match self {
            Self::Preset(p) => Some(p.as_str()),
            Self::Table(t) => t.preset.as_deref(),
        }
    }
}

/// Table form of [`LuaMachine`]; every field is optional and overrides the preset.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaMachineSpec {
    /// Preset to start from (a `wisp.register_mode` name, e.g. `"daily_driver"`, `"max"`, `"eco"`).
    pub preset: Option<String>,
    /// Physical cores kept free for the OS, editor and LSP.
    pub reserve_cores: Option<usize>,
    /// RAM (MiB) always left free for the OS and page cache.
    pub keep_free_ram_mib: Option<u64>,
    /// Largest share (`10..=95` %) of available RAM that models may use.
    pub max_ram_pct: Option<u64>,
    /// Swap in use (MiB) that counts as pressure only when PSI is unavailable and RAM is thin.
    pub max_swap_used_mib: Option<u64>,
    /// Memory-stall share (PSI `some avg10`, percent, `0..=100`) that counts as pressure.
    pub max_mem_stall_pct: Option<u8>,
    /// Idle seconds before wisp stops its model servers to free RAM (`0` = never).
    pub idle_unload_secs: Option<u64>,
    /// Upper bound on the inference threads wisp picks (a model's own `threads` wins).
    pub max_threads: Option<usize>,
    /// Upper bound on the context wisp picks (a model's own `ctx` wins).
    pub max_ctx: Option<u32>,
    /// Logical CPUs `wispd` and its tools are pinned to (default: those inference does not use).
    #[serde(default, deserialize_with = "deserialize_opt_lua_list")]
    pub harness_cpus: Option<Vec<usize>>,
}

/// Streamlined, strict `wisp.setup({...})` declaration decoded from `init.lua`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuaConfigOverrides {
    /// What this machine is and how much of it wisp may use.
    pub machine: Option<LuaMachine>,
    /// Where models run, by name.
    #[serde(default)]
    pub backends: BTreeMap<String, LuaBackendSpec>,
    /// What to load, by key. Kept raw so the mapper can give precise errors.
    #[serde(default)]
    pub models: BTreeMap<String, serde_json::Value>,
    /// Who does what: `main` (required), `assistant`, and any custom roles.
    /// Values are a model key string or a table; kept raw for precise errors.
    #[serde(default)]
    pub roles: BTreeMap<String, serde_json::Value>,
    /// Multi-turn agent execution defaults (`max_steps`, `auto_approve`, compaction, default harness).
    pub agent: Option<LuaAgentOverrides>,
    /// Tool allowlist/denylist overrides.
    pub tools: Option<LuaToolsOverrides>,
    /// Verification pipeline overrides.
    pub verify: Option<LuaVerifyOverrides>,
    /// Editor connection and diagnostic limits.
    pub ide: Option<LuaIdeOverrides>,
    /// Prompt formatting, template kwargs, and stop overrides.
    pub prompt: Option<LuaPromptOverrides>,
    /// Per-reasoning-effort sampling overrides.
    pub sampling: Option<LuaSamplingProfiles>,
    /// Capabilities and quotas of Lua scripts.
    pub lua: Option<LuaScriptLimits>,
    /// Turn `plugin/**/*.lua` files on or off by file name (`{ ui = false }`).
    /// Read by the Lua worker while loading; Rust only checks the shape.
    #[serde(default)]
    pub plugins: BTreeMap<String, bool>,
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
    #[serde(default)]
    pub description: String,
    /// JSON Schema for tool arguments (default: an object with no properties).
    #[serde(default = "default_tool_parameters")]
    pub parameters: serde_json::Value,
    /// Capability required to execute this tool.
    #[serde(default = "default_fs_read_cap")]
    pub capability: Capability,
}

const fn default_fs_read_cap() -> Capability {
    Capability::FsRead
}

fn default_tool_parameters() -> serde_json::Value {
    serde_json::json!({ "type": "object", "properties": {} })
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
    fn setup_config_decodes_backends_models_and_roles() -> Result<(), Box<dyn std::error::Error>> {
        let val = serde_json::json!({
            "machine": { "preset": "daily_driver", "harness_cpus": {} },
            "backends": {
                "laptop": { "kind": "llama_cpp" },
                "openai": {
                    "kind": "openai",
                    "url": "https://api.openai.com/v1",
                    "api_key_env": "OPENAI_API_KEY",
                    "headers": { "X-Custom": "1" },
                    "paths": { "chat": "/chat/completions" },
                    "capabilities": { "send_llama_fields": true },
                    "exec": { "cmd": "vllm", "args": {}, "auto_start": false }
                }
            },
            "models": {
                "small": { "backend": "laptop", "file": "/m/3b.gguf",
                           "speculative": { "type": "ngram-mod" } },
                "big": { "backend": "openai", "name": "gpt-4o" }
            },
            "roles": {
                "main": "small",
                "assistant": { "model": "big", "when": ["ask"] }
            },
            "tools": { "max_tools": 4, "disabled": {}, "find_ignore": [".git", "target"] },
            "prompt": { "system": "custom sys", "stop": {} }
        });
        let parsed: LuaConfigOverrides = serde_json::from_value(val)?;
        assert_eq!(parsed.backends.len(), 2);
        assert_eq!(parsed.models.len(), 2);
        assert_eq!(parsed.roles.get("main"), Some(&serde_json::json!("small")));
        let small: LuaModelSpec = serde_json::from_value(parsed.models["small"].clone())?;
        assert_eq!(
            small.speculative.and_then(|s| s.kind).as_deref(),
            Some("ngram-mod")
        );
        assert_eq!(parsed.tools.and_then(|t| t.disabled), Some(Vec::new()));

        for old in [
            serde_json::json!({ "backend": { "kind": "ollama" } }),
            serde_json::json!({ "fast_backend": { "kind": "ollama" } }),
            serde_json::json!({ "orchestrator": { "mode": "auto" } }),
            serde_json::json!({ "llamacpp_url": "http://127.0.0.1:8080" }),
            serde_json::json!({ "profile": "eco" }),
            serde_json::json!({ "resources": { "max_ram_pct": 50 } }),
        ] {
            assert!(serde_json::from_value::<LuaConfigOverrides>(old).is_err());
        }
        Ok(())
    }

    /// Fields serde accepts for `T`, read from its "unknown field" error.
    fn rust_fields<T: serde::de::DeserializeOwned>() -> std::collections::BTreeSet<String> {
        let err = serde_json::from_value::<T>(serde_json::json!({ "?": 0 }))
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        let expected = err.split_once("expected").map_or("", |(_, list)| list);
        let names = expected.split('`').skip(1).step_by(2);
        names.map(str::to_string).collect()
    }

    /// Fields the editor hints in `meta/wisp.lua` list for `class`.
    fn meta_fields(class: &str) -> std::collections::BTreeSet<String> {
        let head = format!("---@class {class}");
        let is_head = |l: &&str| l.split(' ').take(2).eq(head.split(' '));
        let body = crate::WISP_META_LUA.lines().skip_while(|l| !is_head(l));
        body.skip(1)
            .map_while(|l| l.strip_prefix("---@field "))
            .filter_map(|l| l.split([' ', '?']).next())
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn editor_hints_list_the_same_fields_as_rust() {
        let mut setup = rust_fields::<LuaConfigOverrides>();
        // Handled inside the Lua runtime, never sent to Rust with the rest.
        setup.insert("modes".to_string());
        for (class, rust) in [
            ("WispSetupConfig", setup),
            ("WispMachineSpec", rust_fields::<LuaMachineSpec>()),
            ("WispModeSpec", rust_fields::<LuaModeSpec>()),
            ("WispBackendSpec", rust_fields::<LuaBackendSpec>()),
            (
                "WispBackendPaths",
                rust_fields::<LuaBackendPathsOverrides>(),
            ),
            (
                "WispBackendCapabilities",
                rust_fields::<LuaBackendCapabilitiesOverrides>(),
            ),
            (
                "WispBackendExecConfig",
                rust_fields::<LuaBackendExecOverrides>(),
            ),
            ("WispModelSpec", rust_fields::<LuaModelSpec>()),
            ("WispSpeculative", rust_fields::<LuaSpeculativeSpec>()),
            ("WispLlamaConfig", rust_fields::<LlamaOverrides>()),
            ("WispRoleSpec", rust_fields::<LuaRoleSpec>()),
            ("WispAssistantRole", rust_fields::<LuaAssistantRole>()),
            ("WispAgentConfig", rust_fields::<LuaAgentOverrides>()),
            ("WispCompactionConfig", rust_fields::<LuaCompaction>()),
            ("WispToolsConfig", rust_fields::<LuaToolsOverrides>()),
            ("WispToolOutput", rust_fields::<LuaToolOutput>()),
            ("WispCommandSandbox", rust_fields::<LuaCommandSandbox>()),
            ("WispVerifyConfig", rust_fields::<LuaVerifyOverrides>()),
            ("WispIdeConfig", rust_fields::<LuaIdeOverrides>()),
            ("WispPromptConfig", rust_fields::<LuaPromptOverrides>()),
            ("WispSamplingProfiles", rust_fields::<LuaSamplingProfiles>()),
            (
                "WispSamplingOverride",
                rust_fields::<LuaSamplingOverrides>(),
            ),
            ("WispLuaConfig", rust_fields::<LuaScriptLimits>()),
        ] {
            assert!(!rust.is_empty(), "{class}: no Rust fields found");
            assert_eq!(meta_fields(class), rust, "{class}");
        }
        let hooks: Vec<&str> = crate::WISP_META_LUA
            .lines()
            .filter_map(|l| l.strip_prefix("---| \"on_"))
            .filter_map(|l| l.split('"').next())
            .collect();
        let known: Vec<&str> = crate::HookEvent::ALL
            .iter()
            .filter_map(|e| e.as_str().strip_prefix("on_"))
            .collect();
        assert_eq!(hooks, known);
    }
}
