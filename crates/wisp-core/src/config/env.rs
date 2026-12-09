//! `WISP_*` environment variable override application.

use std::env;
use std::path::PathBuf;

use wisp_proto::BackendKind;

use super::WispConfig;
use super::parsers::{
    apply_profile_or_mode, normalize_http_url, parse_backend_kind, parse_child_lifeline,
    parse_cpu_list, parse_model_tier, parse_orchestration_mode, parse_subagent_mode,
    parse_warmup_mode,
};
use super::types::BackendConfig;

impl WispConfig {
    /// Apply `WISP_*` environment variable overrides on top of loaded config.
    pub fn apply_env_overrides(&mut self) {
        if let Some(raw) = non_empty_env("WISP_BACKEND") {
            self.backend.kind = parse_backend_kind(&raw);
        }
        if let Some(raw) =
            non_empty_env("WISP_BACKEND_URL").or_else(|| non_empty_env("WISP_LLAMACPP_URL"))
        {
            self.backend.url = Some(normalize_http_url(&raw));
        } else if self.backend.kind == BackendKind::Ollama
            && let Some(raw) = non_empty_env("OLLAMA_HOST")
        {
            self.backend.url = Some(normalize_http_url(&raw));
        }
        if let Some(raw) = non_empty_env("WISP_BACKEND_MODEL") {
            self.backend.model = Some(raw);
        }
        if let Some(raw) = non_empty_env("WISP_API_KEY") {
            self.backend.api_key = Some(raw);
        }
        if let Some(raw) = non_empty_env("WISP_API_KEY_ENV") {
            self.backend.api_key_env = Some(raw);
        }

        if let Some(raw) = non_empty_env("WISP_FAST_BACKEND") {
            let fb = self
                .fast_backend
                .get_or_insert_with(BackendConfig::fast_default);
            fb.kind = parse_backend_kind(&raw);
        }
        if let Some(raw) = non_empty_env("WISP_FAST_BACKEND_URL")
            .or_else(|| non_empty_env("WISP_FAST_LLAMACPP_URL"))
        {
            let fb = self
                .fast_backend
                .get_or_insert_with(BackendConfig::fast_default);
            fb.url = Some(normalize_http_url(&raw));
        }

        if let Some(raw) = non_empty_env("WISP_PROFILE") {
            apply_profile_or_mode(self, &raw);
        }
        if let Some(raw) = non_empty_env("WISP_OS_CORES") {
            if raw.eq_ignore_ascii_case("auto") {
                self.resources.os_reserved_cores = None;
            } else if let Ok(n) = raw.parse::<usize>() {
                self.resources.os_reserved_cores = Some(n);
            }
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
            self.models.default_tier = parse_model_tier(&raw);
        }
        if let Some(v) = non_empty_env("WISP_FAST_MODEL") {
            self.models.fast = Some(v);
        }
        if let Some(v) = non_empty_env("WISP_THINK_MODEL") {
            self.models.think = Some(v);
        }
        if let Some(n) = non_empty_env("WISP_THREADS").and_then(|s| s.parse::<usize>().ok())
            && n > 0
        {
            self.models.threads = Some(n);
        }
        if let Some(n) = non_empty_env("WISP_NUM_CTX").and_then(|s| s.parse::<u32>().ok())
            && n >= 256
        {
            self.models.num_ctx = Some(n);
        }
        if let Some(s) = non_empty_env("WISP_HARNESS_CPUS") {
            self.resources.harness_cpus = Some(parse_cpu_list(&s));
        }
        if let Some(raw) = non_empty_env("WISP_SUBAGENT_MODE") {
            self.resources.subagent_mode = parse_subagent_mode(&raw);
        }
        if let Some(n) = non_empty_env("WISP_PRIMARY_SLOT").and_then(|s| s.parse::<i32>().ok())
            && n >= 0
        {
            self.models.primary_slot = n;
        }
        if let Some(raw) = non_empty_env("WISP_WARMUP") {
            self.models.warmup = parse_warmup_mode(&raw);
        }
        if let Some(raw) = non_empty_env("WISP_MIN_AVAIL_RAM_MIB") {
            if raw.eq_ignore_ascii_case("auto") {
                self.resources.min_avail_ram_mib = None;
            } else if let Ok(n) = raw.parse::<u64>()
                && n >= 256
            {
                self.resources.min_avail_ram_mib = Some(n);
            }
        }
        if let Some(n) = non_empty_env("WISP_MAX_SWAP_MIB").and_then(|s| s.parse::<u64>().ok()) {
            self.resources.max_swap_used_mib = n;
        }
        if let Some(n) = non_empty_env("WISP_COMPACT_AT_TOKENS").and_then(|s| s.parse::<u32>().ok())
            && n >= 512
        {
            self.agent.compaction_trigger_tokens = Some(n);
        }
        if let Some(v) = non_empty_env("WISP_HARNESS") {
            self.agent.default_harness = Some(v);
        }
        if let Some(v) = env::var_os("WISP_LUA_INIT").filter(|v| !v.is_empty()) {
            self.sandbox.init_path = Some(PathBuf::from(v));
        }
        if let Some(v) = non_empty_env("WISP_LUA_CAPS") {
            self.sandbox.capabilities = Some(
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
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}
