//! Runtime configuration, unified backend specs, explicit profile resolution, and XDG path helpers for `wisp`.

mod env;
mod lua_init;
pub mod parsers;
pub mod paths;
pub mod types;

use std::collections::BTreeMap;
use std::path::PathBuf;

use wisp_proto::{ConcurrencyGate, MachineProfile};

pub use lua_init::{
    ConfigBundleWriteReport, InitLuaBootstrapSpec, ensure_default_config_bundle,
    ensure_default_init_lua, ensure_support_files_for_init, render_default_init_lua,
    render_default_profiles_lua, render_default_ui_lua, render_luarc_json, render_minimal_init_lua,
};
pub use parsers::{
    apply_profile_or_mode, format_cpu_list, normalize_http_url, parse_backend_kind,
    parse_backend_kind_strict, parse_child_lifeline, parse_concurrency_gate_strict, parse_cpu_list,
    parse_machine_profile_strict, parse_reasoning_effort, parse_warmup_mode,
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

/// Default maximum swap usage (MiB) before triggering swap-thrashing memory pressure.
pub const DEFAULT_MAX_SWAP_USED_MIB: u64 = 512;
/// Default memory-stall share (PSI `some avg10`, percent) that counts as pressure.
pub const DEFAULT_MAX_MEM_STALL_PCT: u8 = 10;

/// Maximum stdin context bytes read by one-shot CLI requests (256 KiB).
pub const MAX_STDIN_CONTEXT_BYTES: usize = 256 * 1024;

/// Runtime configuration layered from baseline defaults, `WISP_*` env vars, and Lua `wisp.setup`.
#[derive(Debug, Clone)]
pub struct WispConfig {
    /// Active built-in workload preset (`daily_driver`, `pure_ai`, `eco`).
    pub profile: MachineProfile,
    /// Optional active custom mode key (`wisp.register_mode` / `WISP_PROFILE`).
    pub active_mode: Option<String>,
    /// Explicit machine mode definitions populated from `lua/profiles.lua` and `wisp.register_mode`.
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
            profile: MachineProfile::DailyDriver,
            active_mode: None,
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

    /// Return the canonical active mode name (`active_mode` if set, otherwise `profile` slug).
    #[must_use]
    pub fn active_mode_name(&self) -> String {
        self.active_mode
            .clone()
            .unwrap_or_else(|| self.profile.to_string())
    }

    /// Return the Lua [`ModeSpec`] matching the active mode or built-in profile name, if registered.
    #[must_use]
    pub fn active_mode_spec(&self) -> Option<&ModeSpec> {
        let key = self.active_mode_name().to_ascii_lowercase();
        self.modes.get(&key)
    }

    /// Compute the canonical fallback [`ModeSpec`] for a built-in [`MachineProfile`] given live host hardware.
    #[must_use]
    pub fn baseline_mode_spec(
        profile: MachineProfile,
        preferred_cores: usize,
        physical_cores: usize,
        total_ram_mib: u64,
        available_ram_mib: u64,
    ) -> ModeSpec {
        let preferred = preferred_cores.max(1);
        let phys = physical_cores.max(1);
        match profile {
            MachineProfile::DailyDriver => {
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
                    description: Some(profile.description().to_string()),
                    os_reserved_cores: Some(usize::from(preferred >= 6)),
                    min_avail_ram_mib: Some(reserve_ram),
                    max_ram_pct: Some(65),
                    max_threads: Some(if preferred >= 10 {
                        preferred.saturating_sub(2).max(1)
                    } else {
                        16
                    }),
                    max_ctx_cap: None,
                    nice_level: Some(10),
                    daemon_worker_threads: Some(1),
                    concurrency_gate: Some(gate),
                }
            }
            MachineProfile::PureAi => {
                let gate = if available_ram_mib <= 8192 || phys <= 4 {
                    ConcurrencyGate::MutualExclusion
                } else if available_ram_mib <= 20480 || phys < 16 {
                    ConcurrencyGate::ThrottledConcurrent
                } else {
                    ConcurrencyGate::ParallelBudgeted
                };
                ModeSpec {
                    description: Some(profile.description().to_string()),
                    os_reserved_cores: Some(0),
                    min_avail_ram_mib: Some(1024),
                    max_ram_pct: Some(80),
                    max_threads: Some(16),
                    max_ctx_cap: None,
                    nice_level: Some(0),
                    daemon_worker_threads: Some(2),
                    concurrency_gate: Some(gate),
                }
            }
            MachineProfile::Eco => {
                let os_cores = if preferred >= 6 {
                    2
                } else if preferred >= 4 {
                    1
                } else {
                    0
                };
                let reserve_ram = if total_ram_mib > 0 {
                    (total_ram_mib / 8).clamp(2048, 6144)
                } else {
                    3072
                };
                ModeSpec {
                    description: Some(profile.description().to_string()),
                    os_reserved_cores: Some(os_cores),
                    min_avail_ram_mib: Some(reserve_ram),
                    max_ram_pct: Some(55),
                    max_threads: Some(16),
                    max_ctx_cap: Some(4096),
                    nice_level: Some(10),
                    daemon_worker_threads: Some(1),
                    concurrency_gate: Some(ConcurrencyGate::MutualExclusion),
                }
            }
        }
    }

    /// Resolve the complete effective [`ModeSpec`] combining Lua mode definitions, baseline preset rules, and `resources.*` overrides.
    #[must_use]
    pub fn resolved_active_mode_spec(
        &self,
        preferred_cores: usize,
        physical_cores: usize,
        total_ram_mib: u64,
        available_ram_mib: u64,
    ) -> ModeSpec {
        let mut spec = if self.active_mode.is_none() {
            Self::baseline_mode_spec(
                self.profile,
                preferred_cores,
                physical_cores,
                total_ram_mib,
                available_ram_mib,
            )
        } else {
            ModeSpec::default()
        };

        if let Some(lua_spec) = self.active_mode_spec() {
            if lua_spec.description.is_some() {
                spec.description = lua_spec.description.clone();
            }
            if lua_spec.os_reserved_cores.is_some() {
                spec.os_reserved_cores = lua_spec.os_reserved_cores;
            }
            if lua_spec.min_avail_ram_mib.is_some() {
                spec.min_avail_ram_mib = lua_spec.min_avail_ram_mib;
            }
            if lua_spec.max_ram_pct.is_some() {
                spec.max_ram_pct = lua_spec.max_ram_pct;
            }
            if lua_spec.max_threads.is_some() {
                spec.max_threads = lua_spec.max_threads;
            }
            if lua_spec.max_ctx_cap.is_some() {
                spec.max_ctx_cap = lua_spec.max_ctx_cap;
            }
            if lua_spec.nice_level.is_some() {
                spec.nice_level = lua_spec.nice_level;
            }
            if lua_spec.daemon_worker_threads.is_some() {
                spec.daemon_worker_threads = lua_spec.daemon_worker_threads;
            }
            if lua_spec.concurrency_gate.is_some() {
                spec.concurrency_gate = lua_spec.concurrency_gate;
            }
        }

        if let Some(c) = self.resources.os_reserved_cores {
            spec.os_reserved_cores = Some(c);
        }
        if let Some(r) = self.resources.min_avail_ram_mib {
            spec.min_avail_ram_mib = Some(r);
        }
        if let Some(p) = self.resources.max_ram_pct {
            spec.max_ram_pct = Some(p);
        }
        spec
    }

    /// Return the human-readable description for the active profile or custom mode.
    #[must_use]
    pub fn active_profile_description(&self) -> String {
        if let Some(desc) = self
            .active_mode_spec()
            .and_then(|m| m.description.as_deref())
            .filter(|s| !s.trim().is_empty())
        {
            return desc.to_string();
        }
        if self.active_mode.is_none() {
            return self.profile.description().to_string();
        }
        "Custom machine mode registered in Lua".to_string()
    }

    /// Compute the number of physical cores reserved strictly for the OS/desktop/editor.
    #[must_use]
    pub fn effective_os_reserved_cores(&self, preferred_cores: usize) -> usize {
        if let Some(explicit) = self.resources.os_reserved_cores {
            return explicit.min(preferred_cores.saturating_sub(1));
        }
        if let Some(mode_cores) = self.active_mode_spec().and_then(|m| m.os_reserved_cores) {
            return mode_cores.min(preferred_cores.saturating_sub(1));
        }
        let base = Self::baseline_mode_spec(self.profile, preferred_cores, preferred_cores, 0, 0)
            .os_reserved_cores
            .unwrap_or(0);
        base.min(preferred_cores.saturating_sub(1))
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
        if let Some(explicit) = self.resources.min_avail_ram_mib {
            return explicit;
        }
        if let Some(mode_ram) = self.active_mode_spec().and_then(|m| m.min_avail_ram_mib) {
            return mode_ram;
        }
        Self::baseline_mode_spec(self.profile, 4, 4, total_ram_mib, total_ram_mib)
            .min_avail_ram_mib
            .unwrap_or(DEFAULT_MIN_AVAIL_RAM_MIB)
    }

    /// Compute the effective max percentage (`10..=95`) of available RAM allocated to model budgets.
    #[must_use]
    pub fn effective_max_ram_pct(&self) -> u64 {
        let raw = self
            .resources
            .max_ram_pct
            .or_else(|| self.active_mode_spec().and_then(|m| m.max_ram_pct))
            .unwrap_or(match self.profile {
                MachineProfile::PureAi => 80,
                MachineProfile::DailyDriver => 65,
                MachineProfile::Eco => 55,
            });
        raw.clamp(10, 95)
    }

    /// Whether any model asks for `placement = "side"` (reserves side cores in topology).
    #[must_use]
    pub fn has_side_models(&self) -> bool {
        self.model_endpoints.values().any(|ep| ep.llama.side)
    }

    /// Return Tokio daemon worker thread count matched to active mode or `profile`.
    #[must_use]
    pub fn daemon_worker_threads(&self) -> usize {
        if let Some(n) = self
            .active_mode_spec()
            .and_then(|m| m.daemon_worker_threads)
        {
            return n.clamp(1, 4);
        }
        match self.profile {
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
        match self.profile {
            MachineProfile::PureAi => None,
            MachineProfile::DailyDriver | MachineProfile::Eco => Some(10),
        }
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
    fn baseline_mode_specs_and_resolved_active_mode_preserve_explicit_descriptions() {
        let mut cfg = WispConfig::default();
        let baseline =
            WispConfig::baseline_mode_spec(MachineProfile::DailyDriver, 6, 6, 16384, 8192);
        assert_eq!(
            baseline.description.as_deref(),
            Some(MachineProfile::DailyDriver.description())
        );
        assert_eq!(baseline.max_ram_pct, Some(65));
        assert!(baseline.concurrency_gate.is_some());

        // Custom mode override should merge on top of baseline and keep description if omitted
        cfg.modes.insert(
            "daily_driver".to_string(),
            ModeSpec {
                description: None,
                max_ram_pct: Some(72),
                ..Default::default()
            },
        );
        let resolved = cfg.resolved_active_mode_spec(6, 6, 16384, 8192);
        assert_eq!(resolved.max_ram_pct, Some(72));
        assert_eq!(
            resolved.description.as_deref(),
            Some(MachineProfile::DailyDriver.description())
        );
        assert_eq!(resolved.concurrency_gate, baseline.concurrency_gate);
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
