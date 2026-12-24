//! `WISP_*` environment variable overrides (machine policy and paths only; models live in Lua).

use std::env;
use std::path::PathBuf;

use super::WispConfig;
use super::parsers::{apply_profile_or_mode, parse_cpu_list};
use super::types::MIN_FREE_RAM_MIB;

impl WispConfig {
    /// Apply `WISP_*` environment variable overrides on top of loaded config.
    ///
    /// A value that cannot be used is kept in `env_errors` instead of being skipped silently.
    pub fn apply_env_overrides(&mut self) {
        self.apply_env_from(|name| {
            env::var(name)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
        for (name, target) in [
            ("WISP_SOCKET", &mut self.socket_path),
            ("WISP_SESSIONS_DIR", &mut self.db_path),
        ] {
            if let Some(v) = env::var_os(name).filter(|v| !v.is_empty()) {
                *target = PathBuf::from(v);
            }
        }
        if let Some(v) = env::var_os("WISP_LUA_INIT").filter(|v| !v.is_empty()) {
            self.sandbox.init_path = Some(PathBuf::from(v));
        }
    }

    /// Apply the text-valued variables, looked up through `get`.
    fn apply_env_from(&mut self, get: impl Fn(&str) -> Option<String>) {
        let mut errors = Vec::new();
        // An integer of at least `min`; `auto` gives `Some(None)`.
        let mut number = |name: &str, min: u64, auto_ok: bool| -> Option<Option<u64>> {
            let raw = get(name)?;
            if auto_ok && raw.eq_ignore_ascii_case("auto") {
                return Some(None);
            }
            match raw.parse::<u64>() {
                Ok(n) if n >= min => Some(Some(n)),
                _ => {
                    let auto = if auto_ok { " or `auto`" } else { "" };
                    errors.push(format!(
                        "{name} = `{raw}`: must be a whole number of at least {min}{auto}"
                    ));
                    None
                }
            }
        };
        if let Some(n) = number("WISP_OS_CORES", 0, true) {
            self.resources.reserve_cores = n.and_then(|n| usize::try_from(n).ok());
        }
        if let Some(n) = number("WISP_MIN_AVAIL_RAM_MIB", MIN_FREE_RAM_MIB, true) {
            self.resources.keep_free_ram_mib = n;
        }
        if let Some(Some(n)) = number("WISP_MAX_SWAP_MIB", 0, false) {
            self.resources.max_swap_used_mib = n;
        }
        if let Some(Some(n)) = number("WISP_COMPACT_AT_TOKENS", 512, false) {
            self.agent.compaction_trigger_tokens = Some(u32::try_from(n).unwrap_or(u32::MAX));
        }

        if let Some(raw) = get("WISP_PROFILE") {
            apply_profile_or_mode(self, &raw);
        }
        if let Some(raw) = get("WISP_HARNESS_CPUS") {
            let cpus = parse_cpu_list(&raw);
            if cpus.is_empty() {
                errors.push(format!(
                    "WISP_HARNESS_CPUS = `{raw}`: must be a CPU list such as `2,5,7-9`"
                ));
            } else {
                self.resources.harness_cpus = Some(cpus);
            }
        }
        if let Some(v) = get("WISP_HARNESS") {
            self.agent.default_harness = Some(v);
        }
        if let Some(v) = get("WISP_LUA_CAPS") {
            self.sandbox.capabilities = Some(
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect(),
            );
        }
        if let Some(raw) = get("WISP_IDE_ENABLED") {
            match raw.to_ascii_lowercase().as_str() {
                "true" | "1" => self.ide.enabled = true,
                "false" | "0" => self.ide.enabled = false,
                _ => errors.push(format!(
                    "WISP_IDE_ENABLED = `{raw}`: must be `true` or `false`"
                )),
            }
        }
        if get("WISP_IDE_ADAPTER").is_some() {
            errors.push(
                "WISP_IDE_ADAPTER is now called WISP_IDE_ENABLED (`true` or `false`)".to_string(),
            );
        }
        if let Some(v) = get("WISP_IDE_SOCKET") {
            self.ide.socket = Some(v);
        }
        self.env_errors = errors;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_values_are_reported_and_good_ones_applied() {
        let mut cfg = WispConfig::baseline();
        cfg.apply_env_from(|name| {
            let v = match name {
                "WISP_OS_CORES" => "abc",
                "WISP_MIN_AVAIL_RAM_MIB" => "1",
                "WISP_HARNESS_CPUS" => "x",
                "WISP_IDE_ENABLED" => "nvim",
                "WISP_MAX_SWAP_MIB" => "512",
                _ => return None,
            };
            Some(v.to_string())
        });
        assert_eq!(cfg.resources.max_swap_used_mib, 512);
        assert_eq!(cfg.env_errors.len(), 4, "{:?}", cfg.env_errors);
    }
}
