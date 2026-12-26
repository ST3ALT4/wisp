//! Script, `lua/*.lua` module, and trust-verification path resolution.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::{LuaRuntimeConfig, LuaRuntimeError, TrustRegistry};

pub(super) struct ResolvedLuaPaths {
    pub(super) scripts: Vec<String>,
    pub(super) package_paths: Vec<String>,
    pub(super) watched_paths: Vec<String>,
    /// Verified contents of every workspace script and module, keyed by path. The worker runs
    /// these bytes instead of re-reading the files, so a file swapped after the trust check
    /// is never executed.
    pub(super) sources: BTreeMap<String, String>,
    /// Workspace directories whose `.lua` files may only come from `sources`.
    pub(super) locked_dirs: Vec<String>,
    /// Plugin files (`plugin/**/*.lua`), user ones first, each named after its file stem.
    pub(super) plugins: Vec<PluginFile>,
}

/// One auto-discovered plugin script.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(super) struct PluginFile {
    /// File stem, the key used by `plugins = { <name> = false }`.
    pub(super) name: String,
    /// Full path.
    pub(super) path: String,
}

/// Every `*.lua` under `dir` at any depth (like nvim's `plugin/`), in path order.
fn plugin_files(dir: &Path) -> Vec<PluginFile> {
    let mut paths = Vec::new();
    collect_lua_files_recursive(dir, &mut paths);
    paths
        .into_iter()
        .filter_map(|path| {
            let name = Path::new(&path).file_stem()?.to_str()?.to_string();
            Some(PluginFile { name, path })
        })
        .collect()
}

/// Plugins of the wisp folder that `init_path` is, or would be, in.
pub(super) fn plugins_next_to(init_path: &Path) -> Vec<PluginFile> {
    init_path
        .parent()
        .map(|dir| plugin_files(&dir.join("plugin")))
        .unwrap_or_default()
}

/// Where `require` looks for modules of the wisp folder `dir`.
fn module_templates(dir: &Path) -> [String; 3] {
    ["?.lua", "lua/?.lua", "lua/?/init.lua"].map(|t| dir.join(t).display().to_string())
}

pub(super) fn resolve_script_paths(
    cfg: &LuaRuntimeConfig,
) -> Result<ResolvedLuaPaths, LuaRuntimeError> {
    let mut scripts = Vec::new();
    let mut package_paths = Vec::new();
    let mut watched_paths = Vec::new();
    let mut sources = BTreeMap::new();
    let mut locked_dirs = Vec::new();
    let mut plugins = Vec::new();

    if let Some(user_path) = &cfg.user_init_path {
        // Running on defaults would hide a typo in a path that was named explicitly.
        let found = user_path.is_file();
        if !found && !cfg.user_init_optional {
            return Err(LuaRuntimeError::Io(format!(
                "init.lua not found at {} (set by WISP_LUA_INIT)",
                user_path.display()
            )));
        }
        if let Some(user_dir) = user_path.parent() {
            let lua_dir = user_dir.join("lua");
            for plugin in plugins_next_to(user_path) {
                watched_paths.push(plugin.path.clone());
                plugins.push(plugin);
            }
            package_paths.extend(module_templates(user_dir));
            collect_lua_files_recursive(&lua_dir, &mut watched_paths);
        }
        if found {
            let s = user_path.display().to_string();
            scripts.push(s.clone());
            watched_paths.push(s);
        }
    }

    // `.wisp/init.lua` and/or `.wisp/plugin/**/*.lua`: every file runs only from trusted bytes.
    let ws_plugins = cfg
        .workspace_init_path
        .as_deref()
        .map(plugins_next_to)
        .unwrap_or_default();
    if let Some(ws_path) = &cfg.workspace_init_path
        && let Some(ws_dir) = ws_path.parent()
        && (ws_path.is_file() || !ws_plugins.is_empty())
    {
        let trust_file = cfg.trust_path.as_ref().ok_or_else(|| {
            LuaRuntimeError::UntrustedWorkspaceScript(ws_path.display().to_string())
        })?;
        let registry = TrustRegistry::new(trust_file);
        if ws_path.is_file() {
            let s = ws_path.display().to_string();
            sources.insert(s.clone(), trusted_source(&registry, ws_path)?);
            scripts.push(s.clone());
            watched_paths.push(s);
        }
        for plugin in ws_plugins {
            sources.insert(
                plugin.path.clone(),
                trusted_source(&registry, Path::new(&plugin.path))?,
            );
            watched_paths.push(plugin.path.clone());
            plugins.push(plugin);
        }

        let ws_lua_dir = ws_dir.join("lua");
        let mut ws_mods = Vec::new();
        collect_lua_files_recursive(&ws_lua_dir, &mut ws_mods);
        for m in &ws_mods {
            sources.insert(m.clone(), trusted_source(&registry, Path::new(m))?);
            watched_paths.push(m.clone());
        }
        // `.wisp/?.lua` is on the require path too, so modules next to init.lua must be
        // trusted as well, or an untrusted `.wisp/foo.lua` could be pulled in by `require`.
        let mut siblings: Vec<PathBuf> = fs::read_dir(ws_dir)
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "lua"))
                    .filter(|p| p != ws_path)
                    .collect()
            })
            .unwrap_or_default();
        siblings.sort();
        for m in &siblings {
            let s = m.display().to_string();
            sources.insert(s.clone(), trusted_source(&registry, m)?);
            watched_paths.push(s);
        }
        package_paths.extend(module_templates(ws_dir));
        locked_dirs.push(ws_dir.display().to_string());
    }

    Ok(ResolvedLuaPaths {
        scripts,
        package_paths,
        watched_paths,
        sources,
        locked_dirs,
        plugins,
    })
}

/// Read a workspace script through the trust check and return it as source text.
pub(super) fn trusted_source(
    registry: &TrustRegistry,
    path: &Path,
) -> Result<String, LuaRuntimeError> {
    let bytes = registry.read_trusted(path)?;
    String::from_utf8(bytes)
        .map_err(|_| LuaRuntimeError::Runtime(format!("{} is not UTF-8 text", path.display())))
}

/// Deepest folder level scanned for `*.lua`; bounds the walk when symlinks form a loop.
const MAX_LUA_DIR_DEPTH: usize = 8;

/// Every `*.lua` under `dir` (up to [`MAX_LUA_DIR_DEPTH`] levels), in path order.
pub(super) fn collect_lua_files_recursive(dir: &Path, out: &mut Vec<String>) {
    collect_lua_files_at_depth(dir, out, 0);
}

fn collect_lua_files_at_depth(dir: &Path, out: &mut Vec<String>, depth: usize) {
    if depth > MAX_LUA_DIR_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_lua_files_at_depth(&p, out, depth + 1);
        } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("lua") {
            out.push(p.display().to_string());
        }
    }
}

pub(super) fn collect_script_mtimes(scripts: &[String]) -> Vec<(PathBuf, Option<SystemTime>)> {
    scripts
        .iter()
        .map(|raw| {
            let path = PathBuf::from(raw);
            let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
            (path, mtime)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untrusted_sibling_module_blocks_workspace_config() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::TempDir::new()?;
        let ws = dir.path().join(".wisp");
        fs::create_dir_all(&ws)?;
        let init = ws.join("init.lua");
        fs::write(&init, "require('helper')")?;
        let helper = ws.join("helper.lua");
        fs::write(&helper, "return {}")?;
        let trust = dir.path().join("trust.tsv");
        let registry = TrustRegistry::new(&trust);
        registry.trust_file(&init)?;

        let cfg = LuaRuntimeConfig {
            workspace_init_path: Some(init.clone()),
            trust_path: Some(trust.clone()),
            ..LuaRuntimeConfig::default()
        };
        assert!(
            resolve_script_paths(&cfg).is_err(),
            "untrusted helper.lua must block"
        );

        registry.trust_file(&helper)?;
        assert!(resolve_script_paths(&cfg).is_ok());
        Ok(())
    }
}
