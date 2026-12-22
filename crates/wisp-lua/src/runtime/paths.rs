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
}

pub(super) fn resolve_script_paths(
    cfg: &LuaRuntimeConfig,
) -> Result<ResolvedLuaPaths, LuaRuntimeError> {
    let mut scripts = Vec::new();
    let mut package_paths = Vec::new();
    let mut watched_paths = Vec::new();
    let mut sources = BTreeMap::new();
    let mut locked_dirs = Vec::new();

    if let Some(user_path) = &cfg.user_init_path {
        if let Some(user_dir) = user_path.parent() {
            let lua_dir = user_dir.join("lua");
            package_paths.push(format!("{}/?.lua", user_dir.display()));
            package_paths.push(format!("{}/?.lua", lua_dir.display()));
            package_paths.push(format!("{}/?/init.lua", lua_dir.display()));
            collect_lua_files_recursive(&lua_dir, &mut watched_paths);
            if user_path.is_file() {
                let s = user_path.display().to_string();
                scripts.push(s.clone());
                watched_paths.push(s);
            }
        } else if user_path.is_file() {
            let s = user_path.display().to_string();
            scripts.push(s.clone());
            watched_paths.push(s);
        }
    }

    if let Some(ws_path) = &cfg.workspace_init_path
        && let Some(ws_dir) = ws_path.parent()
        && ws_path.is_file()
    {
        let trust_file = cfg.trust_path.as_ref().ok_or_else(|| {
            LuaRuntimeError::UntrustedWorkspaceScript(ws_path.display().to_string())
        })?;
        let registry = TrustRegistry::new(trust_file);
        let s = ws_path.display().to_string();
        sources.insert(s.clone(), trusted_source(&registry, ws_path)?);
        scripts.push(s.clone());
        watched_paths.push(s);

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
        package_paths.push(format!("{}/?.lua", ws_dir.display()));
        package_paths.push(format!("{}/?.lua", ws_lua_dir.display()));
        package_paths.push(format!("{}/?/init.lua", ws_lua_dir.display()));
        locked_dirs.push(ws_dir.display().to_string());
    }

    Ok(ResolvedLuaPaths {
        scripts,
        package_paths,
        watched_paths,
        sources,
        locked_dirs,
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

pub(super) fn collect_lua_files_recursive(dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_lua_files_recursive(&p, out);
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
