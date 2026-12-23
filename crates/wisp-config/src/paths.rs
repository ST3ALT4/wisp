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
pub fn default_socket_path() -> PathBuf {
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
    if let Some((name, part, _)) = split_shard(&stem) {
        return (part.trim_start_matches('0') == "1").then(|| name.to_string());
    }
    Some(stem)
}

/// Split `name-00001-of-00003` into name, part and total.
fn split_shard(stem: &str) -> Option<(&str, &str, &str)> {
    let (head, total) = stem.rsplit_once("-of-")?;
    let (name, part) = head.rsplit_once('-')?;
    let number = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    (number(part) && number(total)).then_some((name, part, total))
}

/// Every file of the GGUF at `path`: all shards of a split model, else just `path`.
#[must_use]
pub fn model_files(path: &Path) -> Vec<PathBuf> {
    /// More shards than any model has; a stray number in a name must not list millions.
    const MAX_SHARDS: usize = 1000;
    let stem = path.file_stem().and_then(|s| s.to_str());
    let shards = stem.and_then(split_shard).and_then(|(name, part, total)| {
        let count = total.parse().ok().filter(|n| *n <= MAX_SHARDS)?;
        let ext = path.extension()?.to_str()?;
        let width = part.len();
        let file = |i: usize| path.with_file_name(format!("{name}-{i:0width$}-of-{total}.{ext}"));
        Some((1..=count).map(file).collect())
    });
    shards.unwrap_or_else(|| vec![path.to_path_buf()])
}

/// Size of the GGUF at `path` in bytes, all shards together. `None` when `path` cannot be read.
#[must_use]
pub fn model_bytes(path: &Path) -> Option<u64> {
    let own = std::fs::metadata(path).ok()?.len();
    let files = model_files(path);
    if files.len() == 1 {
        return Some(own);
    }
    // A missing shard counts nothing here; starting the model reports it.
    let sizes = files.iter().filter_map(|f| std::fs::metadata(f).ok());
    Some(sizes.map(|m| m.len()).sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_model_counts_all_its_shards() -> Result<(), std::io::Error> {
        let dir = tempfile::TempDir::new()?;
        let at = |name: &str| dir.path().join(name);
        for (name, len) in [
            ("Big-00001-of-00003.gguf", 10),
            ("Big-00002-of-00003.gguf", 20),
            ("Big-00003-of-00003.gguf", 5),
            ("one-of-2.gguf", 7),
        ] {
            std::fs::File::create(at(name))?.set_len(len)?;
        }
        assert_eq!(model_bytes(&at("Big-00001-of-00003.gguf")), Some(35));
        assert_eq!(model_bytes(&at("one-of-2.gguf")), Some(7));
        assert_eq!(model_bytes(&at("missing.gguf")), None);
        assert_eq!(
            model_stem(&at("Big-00001-of-00003.gguf")).as_deref(),
            Some("big")
        );
        assert_eq!(model_stem(&at("Big-00002-of-00003.gguf")), None);
        Ok(())
    }
}
