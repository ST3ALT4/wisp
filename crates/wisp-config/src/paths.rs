//! XDG config, LuaLS, runtime socket, trust index, and session directory path resolution.

use std::env;
use std::path::{Path, PathBuf};

/// Default cap on instruction bytes injected into the system prompt.
pub const DEFAULT_INSTRUCTIONS_MAX_BYTES: usize = 32 * 1024;

/// Default user configuration directory (`~/.config/wisp`).
#[must_use]
pub fn default_config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
}

/// Default path to user `init.lua` (`~/.config/wisp/init.lua`).
#[must_use]
pub fn default_lua_init_path() -> PathBuf {
    default_config_dir().join("init.lua")
}

/// Derive companion paths (`.luarc.json`, `lua/wisp_meta.lua`, `plugin/`) from an `init.lua` path.
#[must_use]
pub fn support_paths_for_init(init_path: &Path) -> ConfigSupportPaths {
    let root = init_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(default_config_dir, Path::to_path_buf);
    let lua_dir = root.join("lua");
    ConfigSupportPaths {
        luarc_json: root.join(".luarc.json"),
        plugin_dir: root.join("plugin"),
        meta_lua: lua_dir.join("wisp_meta.lua"),
        lua_dir,
        root_dir: root,
    }
}

/// Resolved companion files alongside `init.lua`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSupportPaths {
    /// Directory containing `init.lua` (`~/.config/wisp`).
    pub root_dir: PathBuf,
    /// Modular Lua directory (`~/.config/wisp/lua`).
    pub lua_dir: PathBuf,
    /// Auto-loaded plugin scripts, at any depth (`~/.config/wisp/plugin/**/*.lua`).
    pub plugin_dir: PathBuf,
    /// LuaLS `---@meta wisp` definitions (`~/.config/wisp/lua/wisp_meta.lua`), kept current by wisp.
    pub meta_lua: PathBuf,
    /// LuaLS workspace configuration (`~/.config/wisp/.luarc.json`).
    pub luarc_json: PathBuf,
}

/// Default directory for logs and other state (`$XDG_STATE_HOME/wisp`, `~/.local/state/wisp`).
#[must_use]
pub fn default_state_dir() -> PathBuf {
    dirs::state_dir()
        .or_else(dirs::data_local_dir)
        .unwrap_or_else(env::temp_dir)
        .join("wisp")
}

/// Log file of the managed server for `model` (`<state>/llama/<model>.log`, replaced per start).
#[must_use]
pub fn server_log_path(model: &str) -> PathBuf {
    let name: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let name = if name.is_empty() {
        "server".to_string()
    } else {
        name
    };
    default_state_dir()
        .join("llama")
        .join(format!("{name}.log"))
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

/// Directory where editors announce their IDE sockets (`<pid>.json` lockfiles).
#[must_use]
pub fn ide_lockfile_dir() -> PathBuf {
    if let Some(runtime_dir) = dirs::runtime_dir() {
        return runtime_dir.join("wisp").join("ide");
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
    env::temp_dir().join(format!("wisp-ide-{safe_user}"))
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

/// Model name for a GGUF file, or `None` for files that are not a loadable model on their own
/// (vision projectors, and split shards after the first).
pub fn model_stem(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    if stem.starts_with("mmproj") {
        return None;
    }
    // Split GGUFs: `name-00001-of-00003`. Keep the first shard, named without the suffix.
    if let Some(idx) = stem.rfind("-of-") {
        let (head, tail) = stem.split_at(idx);
        let total = &tail[4..];
        if let Some(dash) = head.rfind('-') {
            let part = &head[dash + 1..];
            let is_shard = !part.is_empty()
                && !total.is_empty()
                && part.bytes().all(|b| b.is_ascii_digit())
                && total.bytes().all(|b| b.is_ascii_digit());
            if is_shard {
                return (part.trim_start_matches('0') == "1").then(|| head[..dash].to_string());
            }
        }
    }
    Some(stem)
}
