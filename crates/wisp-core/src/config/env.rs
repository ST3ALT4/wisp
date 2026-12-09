//! `WISP_*` environment variable overrides (machine policy and paths only; models live in Lua).

use std::env;
use std::path::PathBuf;

use super::WispConfig;
use super::parsers::{apply_profile_or_mode, parse_cpu_list};

impl WispConfig {
    /// Apply `WISP_*` environment variable overrides on top of loaded config.
    pub fn apply_env_overrides(&mut self) {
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
        if let Some(s) = non_empty_env("WISP_HARNESS_CPUS") {
            self.resources.harness_cpus = Some(parse_cpu_list(&s));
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
