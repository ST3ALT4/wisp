//! XDG config, runtime socket, trust index, and session directory path resolution.

use std::env;
use std::path::PathBuf;

/// Default path to user-editable `wisp.conf` (`~/.config/wisp/wisp.conf`).
#[must_use]
pub fn default_conf_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("wisp.conf")
}

/// Default path to user `init.lua` (`~/.config/wisp/init.lua`).
#[must_use]
pub fn default_lua_init_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("init.lua")
}

/// Default path to trusted workspace scripts index (`~/.local/share/wisp/trusted_scripts.tsv`).
#[must_use]
pub fn default_trust_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("trusted_scripts.tsv")
}

/// Default Unix Domain Socket path for `wispd`.
#[must_use]
pub(super) fn default_socket_path() -> PathBuf {
    default_runtime_socket_path("wisp.sock", "wisp")
}

/// Default Unix Domain Socket path for managed `llama-server` instances on Linux.
#[must_use]
pub fn default_llama_unix_socket(file_name: &str) -> PathBuf {
    let prefix = file_name.trim_end_matches(".sock");
    default_runtime_socket_path(file_name, prefix)
}

fn default_runtime_socket_path(file_name: &str, fallback_prefix: &str) -> PathBuf {
    if let Some(runtime_dir) = dirs::runtime_dir() {
        return runtime_dir.join(file_name);
    }
    let user = env::var("USER")
        .or_else(|_| env::var("LOGNAME"))
        .unwrap_or_else(|_| "user".to_string());
    let safe_user: String = user
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    env::temp_dir().join(format!("{fallback_prefix}-{safe_user}.sock"))
}

pub(super) fn default_sessions_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
        .join("sessions")
}
