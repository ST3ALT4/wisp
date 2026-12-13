//! Runtime configuration, unified backend specs, explicit profile resolution, and XDG path helpers for `wisp`.

mod env;
mod lua_init;
pub mod parsers;
pub mod paths;
pub mod types;

use std::collections::BTreeMap;
use std::path::PathBuf;

use wisp_proto::ConcurrencyGate;

pub use lua_init::{
    ConfigBundleWriteReport, InitLuaBootstrapSpec, STARTER_MODES, ensure_default_config_bundle,
    ensure_default_init_lua, ensure_support_files_for_init, refresh_luals_support,
    render_default_init_lua, render_luarc_json, render_minimal_init_lua, write_default_plugins,
};
pub use parsers::{
    apply_profile_or_mode, format_cpu_list, normalize_http_url, parse_backend_kind_strict,
    parse_child_lifeline, parse_concurrency_gate_strict, parse_cpu_list, parse_reasoning_effort,
    parse_warmup_mode,
};
pub use paths::{
    ConfigSupportPaths, default_config_dir, default_llama_unix_socket, default_lua_init_path,
    default_trust_path, support_paths_for_init,
};
pub use types::{
    AdvisorConfig, AgentPolicyConfig, BackendCapabilitiesConfig, BackendConfig, BackendExecConfig,
    BackendPathsConfig, DEFAULT_WORKER_STEPS, IdeConfig, LlamaServerConfig, ModeSpec, ModelsConfig,
    PromptConfig, ResourcePolicyConfig, RoleConfig, RoleKeys, RolesConfig, SamplingOverride,
    SamplingProfilesConfig, SandboxConfig, SpeculativeConfig, ToolPolicyConfig, VerifyConfig,
};

use self::paths::{default_sessions_dir, default_socket_path};

/// Default Ollama HTTP endpoint.
pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";

/// Default generic OpenAI-compatible HTTP endpoint when `backend.url` is omitted.
pub const DEFAULT_OPENAI_URL: &str = "http://127.0.0.1:8000";

/// Fallback minimum available RAM reserve (MiB) when total RAM is unknown.
pub const DEFAULT_MIN_AVAIL_RAM_MIB: u64 = 1536;

/// Mode used when `machine` is not set.
pub const DEFAULT_MODE: &str = "daily_driver";

/// Description of [`WispConfig::fallback_mode_spec`].
const FALLBACK_MODE_DESCRIPTION: &str = "Built-in fallback (no machine mode registered in Lua): reserves 1 physical core on >=6-core hosts, keeps >=1536-4096 MiB RAM free, caps model RAM at 65%, runs tools at nice 10, 1 daemon worker, throttles concurrent builds.";

/// Default maximum swap usage (MiB) before triggering swap-thrashing memory pressure.
pub const DEFAULT_MAX_SWAP_USED_MIB: u64 = 512;
/// Default memory-stall share (PSI `some avg10`, percent) that counts as pressure.
pub const DEFAULT_MAX_MEM_STALL_PCT: u8 = 10;

/// Maximum stdin context bytes read by one-shot CLI requests (256 KiB).
pub const MAX_STDIN_CONTEXT_BYTES: usize = 256 * 1024;

/// Runtime configuration layered from baseline defaults, `WISP_*` env vars, and Lua `wisp.setup`.
#[derive(Debug, Clone)]
pub struct WispConfig {
    /// Chosen machine mode (`machine = "<name>"` / `WISP_PROFILE`); `None` = [`DEFAULT_MODE`].
    pub mode: Option<String>,
    /// Machine modes registered in Lua (`wisp.register_mode`, `setup.modes`). Only these exist.
    pub modes: BTreeMap<String, ModeSpec>,
    /// Endpoint of `roles.main` (runs every agent step).
    pub backend: BackendConfig,
    /// Main model name, threads, context, and warmup, derived from `roles.main`.
    pub models: ModelsConfig,
    /// Hardware and OS safety overrides layered over the active `profile`.
    pub resources: ResourcePolicyConfig,
    /// Multi-turn agent defaults (`max_steps`, `auto_approve`, compaction, default harness).
    pub agent: AgentPolicyConfig,
    /// Custom roles and on-demand server lifelines, derived from `roles`.
    pub roles: RolesConfig,
    /// Every `models` entry resolved to an endpoint, by key.
    pub model_endpoints: BTreeMap<String, BackendConfig>,
    /// `models` keys bound to `roles.main` / `roles.advisor`.
    pub role_keys: RoleKeys,
    /// Optional advisor role.
    pub advisor: Option<AdvisorConfig>,
    /// Built-in tool filter and timeout policy.
    pub tools: ToolPolicyConfig,
    /// Post-edit verification pipeline settings.
    pub verify: VerifyConfig,
    /// Connected IDE bridge preferences (`wisp-ide`).
    pub ide: IdeConfig,
    /// Prompt formatting, system prompt, template kwargs, and stop overrides.
    pub prompt: PromptConfig,
    /// Per-reasoning-effort sampling overrides.
    pub sampling: SamplingProfilesConfig,
    /// LuaJIT sandbox paths, capabilities, and resource quotas.
    pub sandbox: SandboxConfig,
    /// Unix domain socket path for `wispd`.
    pub socket_path: PathBuf,
    /// Directory for plain-text session index (`index.tsv`) and `<id>.log` transcripts.
    pub db_path: PathBuf,
}

impl Default for WispConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl WispConfig {
    /// Baseline defaults (preferring `llama_cpp` over Unix socket on Linux and `daily_driver` OS safety).
    #[must_use]
    pub fn baseline() -> Self {
        Self {
            mode: None,
            modes: BTreeMap::new(),
            backend: BackendConfig::primary_default(),
            models: ModelsConfig::default(),
            resources: ResourcePolicyConfig::default(),
            agent: AgentPolicyConfig::default(),
            roles: RolesConfig::default(),
            model_endpoints: BTreeMap::new(),
            role_keys: RoleKeys::default(),
            advisor: None,
            tools: ToolPolicyConfig::default(),
            verify: VerifyConfig::default(),
            ide: IdeConfig::default(),
            prompt: PromptConfig::default(),
            sampling: SamplingProfilesConfig::default(),
            sandbox: SandboxConfig::default(),
            socket_path: default_socket_path(),
            db_path: default_sessions_dir(),
        }
    }

    /// Build configuration from adaptive defaults and `WISP_*` environment variables.
    #[must_use]
    pub fn from_env() -> Self {
        let mut cfg = Self::baseline();
        cfg.apply_env_overrides();
        cfg
    }

    /// Why no request can run: nothing in `init.lua` names a model and the built-in endpoint
    /// (wisp's own llama-server socket) has no model file to start. `None` when a model is
    /// configured, a backend URL is set, or something already listens on that socket.
    #[must_use]
    pub fn missing_model_message(&self) -> Option<String> {
        let default_host = BackendConfig::primary_default().llama.host;
        let unconfigured = self.model_endpoints.is_empty()
            && self.role_keys.main.is_none()
            && self.backend.kind == wisp_proto::BackendKind::LlamaCpp
            && !self.backend.is_wisp_managed()
            && self.backend.llama.host == default_host
            && !std::path::Path::new(&default_host).exists();
        unconfigured.then(|| {
            "no model configured: add one to ~/.config/wisp/init.lua, e.g.\n  \
             wisp.setup({ backends = { laptop = { dirs = { \"~/models\" } } } })\n\
             (`wisp config init` writes a starter file)"
                .to_string()
        })
    }

    /// Name of the active machine mode (`machine = "<name>"`, else [`DEFAULT_MODE`]).
    #[must_use]
    pub fn active_mode_name(&self) -> String {
        self.mode
            .clone()
            .unwrap_or_else(|| DEFAULT_MODE.to_string())
    }

    /// The Lua [`ModeSpec`] registered under the active mode name, if any.
    #[must_use]
    pub fn active_mode_spec(&self) -> Option<&ModeSpec> {
        let key = self.active_mode_name().to_ascii_lowercase();
        self.modes.get(&key)
    }

    /// Check that an explicitly chosen `machine` mode is registered in Lua.
    ///
    /// Modes exist only when Lua defines them (`wisp.register_mode`, normally from
    /// `~/.config/wisp/plugin/profiles.lua`). With no `machine` set and nothing registered,
    /// wisp runs on [`Self::fallback_mode_spec`].
    ///
    /// # Errors
    /// Returns [`crate::error::CoreError::Config`] naming the missing mode and the known ones.
    pub fn validate_mode(&self) -> Result<(), crate::error::CoreError> {
        let Some(name) = self.mode.as_deref() else {
            return Ok(());
        };
        if self.modes.contains_key(&name.to_ascii_lowercase()) {
            return Ok(());
        }
        let known = if self.modes.is_empty() {
            "none".to_string()
        } else {
            self.modes.keys().cloned().collect::<Vec<_>>().join(", ")
        };
        Err(crate::error::CoreError::Config(format!(
            "machine mode '{name}' is not defined (defined: {known}); add \
             wisp.register_mode(\"{name}\", ...) or restore the presets with `wisp config init`"
        )))
    }

    /// The one mode rule built into Rust, used when Lua defines no mode for the active name.
    /// Same numbers as the `daily_driver` preset in `plugin/profiles.lua`.
    #[must_use]
    pub fn fallback_mode_spec(
        preferred_cores: usize,
        physical_cores: usize,
        total_ram_mib: u64,
        available_ram_mib: u64,
    ) -> ModeSpec {
        let preferred = preferred_cores.max(1);
        let phys = physical_cores.max(1);
        let reserve_ram = if total_ram_mib > 0 {
            (total_ram_mib / 12).clamp(DEFAULT_MIN_AVAIL_RAM_MIB, 4096)
        } else {
            2048
        };
        let gate = if available_ram_mib <= 8192 || phys <= 4 {
            ConcurrencyGate::MutualExclusion
        } else {
            ConcurrencyGate::ThrottledConcurrent
        };
        ModeSpec {
            description: Some(FALLBACK_MODE_DESCRIPTION.to_string()),
            os_reserved_cores: Some(usize::from(preferred >= 6)),
            min_avail_ram_mib: Some(reserve_ram),
            max_ram_pct: Some(65),
            max_threads: Some(if preferred >= 10 {
                preferred.saturating_sub(2).max(1)
            } else {
                16
            }),
            max_ctx_cap: None,
            min_ctx: None,
            prefill_e_cores: None,
            nice_level: Some(10),
            daemon_worker_threads: Some(1),
            concurrency_gate: Some(gate),
        }
    }

    /// The effective [`ModeSpec`]: the registered Lua mode (or [`Self::fallback_mode_spec`] when
    /// none is registered under the active name), then `resources.*` overrides on top.
    #[must_use]
    pub fn resolved_active_mode_spec(
        &self,
        preferred_cores: usize,
        physical_cores: usize,
        total_ram_mib: u64,
        available_ram_mib: u64,
    ) -> ModeSpec {
        let mut spec = self.active_mode_spec().cloned().unwrap_or_else(|| {
            Self::fallback_mode_spec(
                preferred_cores,
                physical_cores,
                total_ram_mib,
                available_ram_mib,
            )
        });
        if let Some(c) = self.resources.os_reserved_cores {
            spec.os_reserved_cores = Some(c);
        }
        if let Some(r) = self.resources.min_avail_ram_mib {
            spec.min_avail_ram_mib = Some(r);
        }
        if let Some(p) = self.resources.max_ram_pct {
            spec.max_ram_pct = Some(p);
        }
        if let Some(t) = self.resources.max_threads {
            spec.max_threads = Some(t);
        }
        if let Some(c) = self.resources.max_ctx {
            spec.max_ctx_cap = Some(c);
        }
        spec
    }

    /// Human-readable description of the active mode.
    #[must_use]
    pub fn active_profile_description(&self) -> String {
        match self.active_mode_spec() {
            Some(spec) => spec
                .description
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "Machine mode registered in Lua".to_string()),
            None => FALLBACK_MODE_DESCRIPTION.to_string(),
        }
    }

    /// Compute the number of physical cores reserved strictly for the OS/desktop/editor.
    #[must_use]
    pub fn effective_os_reserved_cores(&self, preferred_cores: usize) -> usize {
        let cores = self
            .resources
            .os_reserved_cores
            .or_else(|| self.active_mode_spec().and_then(|m| m.os_reserved_cores))
            .unwrap_or_else(|| {
                Self::fallback_mode_spec(preferred_cores, preferred_cores, 0, 0)
                    .os_reserved_cores
                    .unwrap_or(0)
            });
        cores.min(preferred_cores.saturating_sub(1))
    }

    /// Memory-pressure thresholds for the live guard (step loop and daemon watchdog).
    #[must_use]
    pub fn pressure_policy(&self, total_ram_mib: u64) -> crate::sysprobe::PressurePolicy {
        crate::sysprobe::PressurePolicy {
            floor_mib: self.effective_min_avail_ram_mib(total_ram_mib),
            swap_ceiling_mib: self.resources.max_swap_used_mib,
            stall_pct: self.resources.max_mem_stall_pct,
        }
    }

    /// Compute the effective minimum available RAM reserve (MiB) protecting OS and page cache.
    #[must_use]
    pub fn effective_min_avail_ram_mib(&self, total_ram_mib: u64) -> u64 {
        self.resources
            .min_avail_ram_mib
            .or_else(|| self.active_mode_spec().and_then(|m| m.min_avail_ram_mib))
            .or_else(|| {
                Self::fallback_mode_spec(4, 4, total_ram_mib, total_ram_mib).min_avail_ram_mib
            })
            .unwrap_or(DEFAULT_MIN_AVAIL_RAM_MIB)
    }

    /// Compute the effective max percentage (`10..=95`) of available RAM allocated to model budgets.
    #[must_use]
    pub fn effective_max_ram_pct(&self) -> u64 {
        self.resources
            .max_ram_pct
            .or_else(|| self.active_mode_spec().and_then(|m| m.max_ram_pct))
            .unwrap_or(65)
            .clamp(10, 95)
    }

    /// Whether any model asks for `placement = "side"` (reserves side cores in topology).
    #[must_use]
    pub fn has_side_models(&self) -> bool {
        self.model_endpoints.values().any(|ep| ep.llama.side)
    }

    /// Return Tokio daemon worker thread count of the active mode (1 by default).
    #[must_use]
    pub fn daemon_worker_threads(&self) -> usize {
        self.active_mode_spec()
            .and_then(|m| m.daemon_worker_threads)
            .unwrap_or(1)
            .clamp(1, 4)
    }

    /// Return the OS `nice` priority for tool/build child processes (`None` = normal priority).
    #[must_use]
    pub fn effective_nice_level(&self) -> Option<i8> {
        let nice = self
            .active_mode_spec()
            .and_then(|m| m.nice_level)
            .unwrap_or(10);
        (nice != 0).then(|| nice.clamp(-20, 19))
    }

    /// Whether llama-server prefill may also use efficiency cores (active mode's `prefill_e_cores`).
    #[must_use]
    pub fn prefill_e_cores(&self) -> bool {
        self.active_mode_spec()
            .and_then(|m| m.prefill_e_cores)
            .unwrap_or(false)
    }

    /// Return the configured base URL for the active primary backend.
    #[must_use]
    pub fn active_backend_url(&self) -> String {
        self.backend.effective_url()
    }

    /// Resolve a `--model` argument: a `models` key served by main's server becomes its served
    /// model name; any other string is passed through as a served model name.
    ///
    /// # Errors
    /// Returns [`crate::error::CoreError::Config`] when the key names a model on a different server.
    pub fn resolve_model_arg(&self, raw: &str) -> Result<Option<String>, crate::error::CoreError> {
        let raw = raw.trim();
        let Some(ep) = self.model_endpoints.get(raw) else {
            return Ok(Some(raw.to_string()).filter(|s| !s.is_empty()));
        };
        let is_main = self.role_keys.main.as_deref() == Some(raw);
        let same_server = ep.llama.model.is_none()
            && self.backend.llama.model.is_none()
            && ep.kind == self.backend.kind
            && ep.effective_url() == self.backend.effective_url();
        if is_main || same_server {
            return Ok(ep.model.clone());
        }
        Err(crate::error::CoreError::Config(format!(
            "--model {raw}: models.{raw} runs on its own server; set roles.main = \"{raw}\" to use it"
        )))
    }

    /// Resolve a model reference from a client: the exact `models` key, else the one key that
    /// contains it (case-insensitive), e.g. `27b` for `qwen3.5-27b-q4_k_m`.
    ///
    /// # Errors
    /// Returns [`crate::error::CoreError::Config`] when nothing or more than one key matches.
    pub fn find_model_key(&self, raw: &str) -> Result<String, crate::error::CoreError> {
        let raw = raw.trim();
        if self.model_endpoints.contains_key(raw) {
            return Ok(raw.to_string());
        }
        let needle = raw.to_ascii_lowercase();
        let hits: Vec<&String> = self
            .model_endpoints
            .keys()
            .filter(|k| k.to_ascii_lowercase().contains(&needle))
            .collect();
        let have = || {
            self.model_endpoints
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        match hits.as_slice() {
            [one] => Ok((*one).clone()),
            [] => Err(crate::error::CoreError::Config(format!(
                "unknown model `{raw}` (have: {})",
                have()
            ))),
            many => Err(crate::error::CoreError::Config(format!(
                "model `{raw}` is ambiguous: {}",
                many.iter()
                    .map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    /// The `models` key currently configured for a switchable role (`main` or `assistant`).
    #[must_use]
    pub fn role_model_key(&self, role: &str) -> Option<&str> {
        match role {
            "main" => self.role_keys.main.as_deref(),
            _ => self.advisor.as_ref().map(|a| a.model_key.as_str()),
        }
    }

    /// Point a switchable role at another `models` key for one run (the daemon has already
    /// loaded its server). An assistant that `init.lua` does not define gets the defaults.
    ///
    /// # Errors
    /// Returns [`crate::error::CoreError::Config`] for an unknown key or role.
    pub fn bind_role_model(
        &mut self,
        role: &str,
        key: &str,
    ) -> Result<(), crate::error::CoreError> {
        let ep = self
            .model_endpoints
            .get(key)
            .cloned()
            .ok_or_else(|| crate::error::CoreError::Config(format!("unknown model `{key}`")))?;
        match role {
            "main" => {
                self.models.main = ep.model.clone();
                self.models.threads = ep.llama.threads;
                self.models.num_ctx = ep.llama.ctx_size;
                self.backend = ep;
                self.role_keys.main = Some(key.to_string());
            }
            "assistant" => {
                if let Some(main_key) = self.role_keys.main.as_deref() {
                    Self::check_assistant_server(main_key, &self.backend, key, &ep)?;
                }
                match self.advisor.as_mut() {
                    Some(a) => {
                        a.backend = ep;
                        a.model_key = key.to_string();
                        // The daemon keeps the switched model loaded; no per-call start/stop.
                        a.after = None;
                    }
                    None => self.advisor = Some(AdvisorConfig::with_defaults(key, ep)),
                }
                self.role_keys.advisor = Some(key.to_string());
            }
            other => {
                return Err(crate::error::CoreError::Config(format!(
                    "role `{other}` cannot be switched per run (use main or assistant; other roles switch from on_route)"
                )));
            }
        }
        Ok(())
    }

    /// Refuse an assistant that would run on main's own model server.
    ///
    /// One llama-server runs one model, and wisp keeps main on a single KV slot: an assistant
    /// there would overwrite main's cached prompt on every call, and the next main step would
    /// re-read the whole conversation. Give the assistant its own `models` entry and server.
    ///
    /// # Errors
    /// Returns [`crate::error::CoreError::Config`] when `assistant` (key `key`) shares main's server.
    pub fn check_assistant_server(
        main_key: &str,
        main: &BackendConfig,
        key: &str,
        assistant: &BackendConfig,
    ) -> Result<(), crate::error::CoreError> {
        let same_llama_server =
            main.kind == wisp_proto::BackendKind::LlamaCpp && assistant.same_server(main);
        if key == main_key || same_llama_server {
            return Err(crate::error::CoreError::Config(format!(
                "roles.assistant = \"{key}\" runs on main's server ({}); main keeps that server's \
                 KV cache to itself, so give the assistant a model on its own server",
                main.effective_url()
            )));
        }
        Ok(())
    }

    /// Served model name of `roles.main` (`models.<key>.name`), if configured.
    #[must_use]
    pub fn main_model_override(&self) -> Option<&str> {
        self.models
            .main
            .as_deref()
            .or(self.backend.model.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wisp_proto::BackendKind;

    #[test]
    fn missing_model_hint_only_when_nothing_names_a_model() {
        let base = WispConfig::baseline();
        let socket_up = std::path::Path::new(&base.backend.llama.host).exists();
        assert_eq!(base.missing_model_message().is_some(), !socket_up);

        let mut file = WispConfig::baseline();
        file.backend.llama.model = Some("/m/3b.gguf".to_string());
        assert!(file.missing_model_message().is_none());

        let mut remote = WispConfig::baseline();
        remote.backend.llama.host = "100.64.0.12".to_string();
        assert!(remote.missing_model_message().is_none());

        let mut ollama = WispConfig::baseline();
        ollama.backend.kind = BackendKind::Ollama;
        assert!(ollama.missing_model_message().is_none());
    }

    #[test]
    fn short_model_refs_resolve_and_roles_bind_per_run() -> Result<(), crate::error::CoreError> {
        let mut cfg = WispConfig::default();
        for key in ["qwen3.5-27b-q4", "qwen3.5-35b-a3b-q4", "qwen3.5-9b-q4"] {
            let mut ep = BackendConfig::primary_default();
            ep.url = Some(format!("http://127.0.0.1/{key}"));
            ep.llama.ctx_size = Some(8192);
            cfg.model_endpoints.insert(key.to_string(), ep);
        }
        assert_eq!(cfg.find_model_key("27b")?, "qwen3.5-27b-q4");
        assert_eq!(cfg.find_model_key("qwen3.5-9b-q4")?, "qwen3.5-9b-q4");
        assert!(cfg.find_model_key("qwen").is_err(), "ambiguous");
        assert!(cfg.find_model_key("70b").is_err(), "unknown");

        cfg.bind_role_model("main", "qwen3.5-27b-q4")?;
        assert_eq!(cfg.role_keys.main.as_deref(), Some("qwen3.5-27b-q4"));
        assert_eq!(cfg.models.num_ctx, Some(8192));
        assert_eq!(
            cfg.backend.url.as_deref(),
            Some("http://127.0.0.1/qwen3.5-27b-q4")
        );

        assert!(cfg.advisor.is_none());
        cfg.bind_role_model("assistant", "qwen3.5-9b-q4")?;
        assert_eq!(cfg.role_model_key("assistant"), Some("qwen3.5-9b-q4"));
        assert!(cfg.bind_role_model("fast", "qwen3.5-9b-q4").is_err());
        Ok(())
    }

    #[test]
    fn modes_come_from_lua_with_one_rust_fallback() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::default();
        // Nothing registered, nothing chosen: the Rust fallback.
        let fallback = cfg.resolved_active_mode_spec(6, 6, 16384, 8192);
        assert_eq!(fallback, WispConfig::fallback_mode_spec(6, 6, 16384, 8192));
        assert_eq!(fallback.max_ram_pct, Some(65));
        assert!(cfg.validate_mode().is_ok());

        // A registered mode is used as written (no merge with the fallback).
        cfg.modes.insert(
            "max".to_string(),
            ModeSpec {
                max_ram_pct: Some(80),
                ..Default::default()
            },
        );
        cfg.mode = Some("max".to_string());
        cfg.validate_mode()?;
        let resolved = cfg.resolved_active_mode_spec(6, 6, 16384, 8192);
        assert_eq!(resolved.max_ram_pct, Some(80));
        assert_eq!(resolved.concurrency_gate, None);
        assert_eq!(cfg.effective_max_ram_pct(), 80);

        // A chosen mode that Lua does not define is an error.
        cfg.mode = Some("eco".to_string());
        let err = cfg
            .validate_mode()
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(
            err.contains("'eco' is not defined") && err.contains("max"),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn backend_config_paths_handle_root_and_v1_prefixed_urls_and_redact_auth() {
        let mut root_backend = BackendConfig::primary_default();
        root_backend.kind = BackendKind::OpenAi;
        root_backend.url = Some("https://api.example.com".to_string());
        root_backend.api_key = Some("sk-secret-literal".to_string());
        assert_eq!(root_backend.effective_url(), "https://api.example.com");
        assert!(!root_backend.url_has_base_path());
        assert_eq!(root_backend.effective_chat_path(), "/v1/chat/completions");
        assert_eq!(root_backend.effective_models_path(), "/v1/models");
        assert_eq!(root_backend.effective_health_path(), "/v1/models");
        assert_eq!(root_backend.auth_summary(), "literal (redacted)");

        let mut prefixed_backend = BackendConfig::primary_default();
        prefixed_backend.kind = BackendKind::OpenAi;
        prefixed_backend.url = Some("https://openrouter.ai/api/v1".to_string());
        prefixed_backend.api_key_env = Some("OPENROUTER_API_KEY".to_string());
        assert!(prefixed_backend.url_has_base_path());
        assert_eq!(prefixed_backend.effective_chat_path(), "/chat/completions");
        assert_eq!(prefixed_backend.effective_models_path(), "/models");
        assert_eq!(
            prefixed_backend.auth_summary(),
            "env:OPENROUTER_API_KEY (unset)"
        );
    }
}
