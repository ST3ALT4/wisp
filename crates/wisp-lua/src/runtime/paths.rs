//! Script, module, `conf.d/*.lua`, and trust-verification path resolution.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::{LuaRuntimeConfig, LuaRuntimeError, TrustRegistry};

pub(super) struct ResolvedLuaPaths {
    pub(super) scripts: Vec<String>,
    pub(super) package_paths: Vec<String>,
    pub(super) watched_paths: Vec<String>,
}

pub(super) fn resolve_script_paths(
    cfg: &LuaRuntimeConfig,
) -> Result<ResolvedLuaPaths, LuaRuntimeError> {
    let mut scripts = Vec::new();
    let mut package_paths = Vec::new();
    let mut watched_paths = Vec::new();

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
            for p in collect_sorted_conf_d(&user_dir.join("conf.d")) {
                let s = p.display().to_string();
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
    {
        let mut ws_candidates = Vec::new();
        if ws_path.is_file() {
            ws_candidates.push(ws_path.clone());
        }
        ws_candidates.extend(collect_sorted_conf_d(&ws_dir.join("conf.d")));

        if !ws_candidates.is_empty() {
            let trust_file = cfg.trust_path.as_ref().ok_or_else(|| {
                LuaRuntimeError::UntrustedWorkspaceScript(ws_candidates[0].display().to_string())
            })?;
            let registry = TrustRegistry::new(trust_file);
            for cand in &ws_candidates {
                registry.verify_trusted(cand)?;
                let s = cand.display().to_string();
                scripts.push(s.clone());
                watched_paths.push(s);
            }
            let ws_lua_dir = ws_dir.join("lua");
            let mut ws_mods = Vec::new();
            collect_lua_files_recursive(&ws_lua_dir, &mut ws_mods);
            for m in &ws_mods {
                registry.verify_trusted(Path::new(m))?;
                watched_paths.push(m.clone());
            }
            package_paths.push(format!("{}/?.lua", ws_dir.display()));
            package_paths.push(format!("{}/?.lua", ws_lua_dir.display()));
            package_paths.push(format!("{}/?/init.lua", ws_lua_dir.display()));
        }
    }

    Ok(ResolvedLuaPaths {
        scripts,
        package_paths,
        watched_paths,
    })
}

pub(super) fn collect_sorted_conf_d(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("lua"))
        .collect();
    files.sort();
    files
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
