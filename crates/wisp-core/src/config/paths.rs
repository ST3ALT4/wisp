//! XDG config, LuaLS, runtime socket, trust index, and session directory path resolution.

use std::env;
use std::path::{Path, PathBuf};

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

/// Derive companion support file paths (`.luarc.json`, `lua/profiles.lua`, `lua/ui.lua`, `lua/wisp_meta.lua`) from an `init.lua` path.
#[must_use]
pub fn support_paths_for_init(init_path: &Path) -> ConfigSupportPaths {
    let root = init_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(default_config_dir, Path::to_path_buf);
    let lua_dir = root.join("lua");
    ConfigSupportPaths {
        luarc_json: root.join(".luarc.json"),
        profiles_lua: lua_dir.join("profiles.lua"),
        ui_lua: lua_dir.join("ui.lua"),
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
    /// Explicit machine profile definitions (`~/.config/wisp/lua/profiles.lua`).
    pub profiles_lua: PathBuf,
    /// Lua-rendered CLI output extras such as the run footer (`~/.config/wisp/lua/ui.lua`).
    pub ui_lua: PathBuf,
    /// LuaLS `---@meta wisp` definitions (`~/.config/wisp/lua/wisp_meta.lua`).
    pub meta_lua: PathBuf,
    /// LuaLS workspace configuration (`~/.config/wisp/.luarc.json`).
    pub luarc_json: PathBuf,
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
