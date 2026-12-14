//! Starter config bundle: `init.lua`, the default plugins (`plugin/profiles.lua`,
//! `plugin/ui.lua`) and the LuaLS support files (`.luarc.json` + `lua/wisp_meta.lua`).
//!
//! `init.lua` and the plugins belong to the user: they are written once and never touched
//! again unless `wisp config init --force` asks for it, so deleting a mode or a plugin sticks.
//! `lua/wisp_meta.lua` is wisp-owned and rewritten whenever it differs from this build.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use wisp_lua::WISP_META_LUA;
use wisp_proto::BackendKind;

use super::paths::support_paths_for_init;
use crate::ConfigError;
use crate::paths::model_stem;

/// Canonical minimal starter Lua configuration embedded from `docs/init.lua.example`.
const DEFAULT_INIT_LUA_TEMPLATE: &str = include_str!("../../../docs/init.lua.example");

/// Default plugins written next to `init.lua`: (path relative to the config dir, source).
const DEFAULT_PLUGINS: [(&str, &str); 2] = [
    (
        "plugin/profiles.lua",
        include_str!("templates/plugin/profiles.lua"),
    ),
    ("plugin/ui.lua", include_str!("templates/plugin/ui.lua")),
];

/// Machine modes defined by the default `plugin/profiles.lua`, with a one-line summary each.
pub const STARTER_MODES: [(&str, &str); 3] = [
    ("daily_driver", "balanced, leaves room for your desktop"),
    ("max", "use all cores and most RAM"),
    ("eco", "battery saver, smaller context"),
];

/// Minimal inputs captured by the interactive first-run setup flow to generate `init.lua`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitLuaBootstrapSpec {
    /// Selected inference backend (`llama_cpp`, `ollama`, `openai`, `mock`).
    pub backend: BackendKind,
    /// Selected machine mode (one of [`STARTER_MODES`], or any mode the user registers).
    pub mode: String,
    /// Optional local GGUF model path for managed `llama-server`.
    pub llama_model: Option<String>,
    /// Whether `wispd` starts the managed `llama-server` on startup (`models.main.preload`).
    pub preload: bool,
    /// Optional explicit backend endpoint URL (`http://`, `https://`, `unix://`).
    pub backend_url: Option<String>,
    /// Optional default model identifier for non-managed or remote backends.
    pub model: Option<String>,
    /// Optional environment variable holding a Bearer API key (e.g., `OPENAI_API_KEY`).
    pub api_key_env: Option<String>,
}

impl Default for InitLuaBootstrapSpec {
    fn default() -> Self {
        Self {
            backend: BackendKind::LlamaCpp,
            mode: super::DEFAULT_MODE.to_string(),
            llama_model: None,
            preload: false,
            backend_url: None,
            model: None,
            api_key_env: None,
        }
    }
}

/// Write status for each file inside the `~/.config/wisp/` starter + LuaLS bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigBundleEntry {
    /// Path relative to the config dir (`init.lua`, `plugin/profiles.lua`, `.luarc.json`, ...).
    pub name: &'static str,
    /// Full filesystem path.
    pub path: PathBuf,
    /// Action taken (`"wrote"`, `"updated"` or `"exists"`).
    pub status: &'static str,
}

/// Result returned when ensuring or initializing the starter config + LuaLS bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigBundleWriteReport {
    /// Status entries for each managed starter file.
    pub files: Vec<ConfigBundleEntry>,
}

/// Render the starter `~/.config/wisp/init.lua`.
#[must_use]
pub fn render_default_init_lua() -> String {
    DEFAULT_INIT_LUA_TEMPLATE.to_string()
}

/// Render the LuaLS workspace configuration (`.luarc.json`) for `~/.config/wisp/`.
#[must_use]
pub fn render_luarc_json() -> String {
    "{\n  \"$schema\": \"https://raw.githubusercontent.com/LuaLS/vscode-lua/master/setting/schema.json\",\n  \"runtime\": {\n    \"version\": \"LuaJIT\",\n    \"path\": [\n      \"?.lua\",\n      \"lua/?.lua\",\n      \"lua/?/init.lua\"\n    ]\n  },\n  \"workspace\": {\n    \"checkThirdParty\": false\n  }\n}\n"
        .to_string()
}

/// Render a concise tailored `init.lua` (`backends` → `models` → `roles`) from `spec`.
#[must_use]
pub fn render_minimal_init_lua(spec: &InitLuaBootstrapSpec) -> String {
    let mut out = String::from(
        "-- ~/.config/wisp/init.lua — Wisp configuration entrypoint\n\
         -- Hover any field for docs (LuaLS: `.luarc.json` + `lua/wisp_meta.lua`).\n\
         -- `wisp config show` prints what wisp resolved: machine budget, models, roles.\n\
         -- Anything not set here uses wisp's defaults. Plugins (every file loads): ~/.config/wisp/plugin/**/*.lua.\n\n\
         wisp.setup({\n",
    );
    let _ = writeln!(
        out,
        "  -- Machine mode, defined in plugin/profiles.lua: {}",
        STARTER_MODES
            .iter()
            .find(|(name, _)| *name == spec.mode)
            .map_or("registered in your Lua", |(_, summary)| summary)
    );
    let _ = writeln!(
        out,
        "  machine = {{ preset = \"{}\", idle_unload_secs = 1800 }}, -- stop model servers after 30 idle min\n",
        escape_lua_string(&spec.mode)
    );

    let managed = spec.backend == BackendKind::LlamaCpp && spec.backend_url.is_none();
    let name = match spec.backend {
        BackendKind::LlamaCpp if managed => "laptop",
        BackendKind::LlamaCpp => "server",
        BackendKind::Ollama => "ollama",
        BackendKind::OpenAi => "api",
        BackendKind::Mock => "mock",
    };

    // A managed GGUF whose folder we can name: point `dirs` at the folder.
    let folder_and_stem = spec
        .llama_model
        .as_deref()
        .filter(|_| managed)
        .and_then(|file| {
            let p = Path::new(file);
            let dir = p.parent().filter(|d| !d.as_os_str().is_empty())?;
            Some((dir.display().to_string(), model_stem(p)?))
        });

    out.push_str("  -- Where models live\n  backends = {\n");
    if let Some((ref dir, _)) = folder_and_stem {
        let _ = writeln!(
            out,
            "    {name} = {{ dirs = {{ \"{}\" }} }}, -- every *.gguf here is a model, named after its file",
            escape_lua_string(dir)
        );
    } else {
        let _ = write!(out, "    {name} = {{ kind = \"{}\"", spec.backend);
        if let Some(ref url) = spec.backend_url {
            let _ = write!(out, ", url = \"{}\"", escape_lua_string(url));
        }
        if let Some(ref env_var) = spec.api_key_env {
            let _ = write!(out, ", api_key_env = \"{}\"", escape_lua_string(env_var));
        }
        out.push_str(" },\n");
    }
    out.push_str("  },\n\n");

    out.push_str(
        "  -- How each model runs (ctx, threads, llama.cpp flags…); only the ones you tune\n",
    );
    let main_ref = match (&folder_and_stem, managed) {
        (Some((_, stem)), _) => {
            let esc = escape_lua_string(stem);
            if spec.preload {
                let _ = writeln!(
                    out,
                    "  models = {{\n    [\"{esc}\"] = {{ preload = true }},\n  }},\n"
                );
            } else {
                let _ = writeln!(
                    out,
                    "  -- models = {{\n  --   [\"{esc}\"] = {{ ctx = 16384, preload = true }},\n  -- }},\n"
                );
            }
            Some(stem.clone())
        }
        (None, true) => match spec.llama_model {
            Some(ref file) => {
                let preload = if spec.preload { ", preload = true" } else { "" };
                let _ = writeln!(
                    out,
                    "  models = {{\n    main = {{ backend = \"{name}\", file = \"{}\"{preload} }},\n  }},\n",
                    escape_lua_string(file)
                );
                Some("main".to_string())
            }
            None => {
                let _ = writeln!(
                    out,
                    "  -- models = {{\n  --   main = {{ backend = \"{name}\", file = \"~/models/model.gguf\" }},\n  -- }},\n"
                );
                None
            }
        },
        (None, false) => match spec.model {
            Some(ref m) => {
                let _ = writeln!(
                    out,
                    "  -- models = {{\n  --   [\"{name}/{}\"] = {{ ctx = 16384 }},\n  -- }},\n",
                    escape_lua_string(m)
                );
                Some(format!("{name}/{m}"))
            }
            None => {
                let _ = writeln!(
                    out,
                    "  models = {{\n    main = {{ backend = \"{name}\" }}, -- the model the server serves is detected\n  }},\n"
                );
                Some("main".to_string())
            }
        },
    };

    out.push_str(
        "  -- Off until set: ignored dirs for find_files, project instruction files.\n  tools = { find_ignore = { \".git\", \"target\", \"node_modules\" } },\n  prompt = { instruction_files = { \"AGENTS.md\" } },\n\n",
    );
    out.push_str(
        "  -- Who does what. Switch per task from Lua with `on_route` (docs/examples/router.lua).\n",
    );
    match main_ref {
        Some(r) => {
            let _ = writeln!(
                out,
                "  roles = {{\n    main = \"{}\",",
                escape_lua_string(&r)
            );
            out.push_str(
                "    -- assistant = { model = \"<another model>\", works_as = \"thinker\", when = { \"ask\", \"stuck\" }, after = \"unload\" },\n    --   (works_as = \"worker\": main hands it tasks; use when = { \"ask\" })\n  },\n",
            );
        }
        None => out.push_str("  -- roles = { main = \"main\" },\n"),
    }
    out.push_str("})\n");
    out
}

/// `wisp config init`: create `init.lua` and any missing default plugin (or overwrite them
/// all when `force` is `true`), plus the LuaLS support files.
pub fn ensure_default_config_bundle(
    init_path: &Path,
    force: bool,
) -> Result<ConfigBundleWriteReport, ConfigError> {
    let mut files = vec![ConfigBundleEntry {
        name: "init.lua",
        path: init_path.to_path_buf(),
        status: write_bundle_file(init_path, &render_default_init_lua(), force)?,
    }];
    files.extend(write_default_plugins(init_path, force)?);
    files.extend(ensure_support_files_for_init(init_path, force)?);
    Ok(ConfigBundleWriteReport { files })
}

/// First run: create `init.lua`, the default plugins and the LuaLS support files when
/// `init.lua` is missing. Once `init.lua` exists nothing is rewritten, so a plugin the user
/// deleted stays deleted. Returns `true` when `init.lua` was written.
pub fn ensure_default_init_lua(path: &Path) -> Result<bool, ConfigError> {
    if path.exists() {
        return Ok(false);
    }
    ensure_default_config_bundle(path, false)?;
    Ok(true)
}

/// Write the default plugins (`plugin/profiles.lua`, `plugin/ui.lua`) next to
/// `init_path`: missing ones only, or all of them when `force` is `true`.
pub fn write_default_plugins(
    init_path: &Path,
    force: bool,
) -> Result<Vec<ConfigBundleEntry>, ConfigError> {
    let root = support_paths_for_init(init_path).root_dir;
    DEFAULT_PLUGINS
        .iter()
        .map(|(name, source)| {
            let path = root.join(name);
            let status = write_bundle_file(&path, source, force)?;
            Ok(ConfigBundleEntry { name, path, status })
        })
        .collect()
}

/// Write the LuaLS support files next to `init.lua`: `lua/wisp_meta.lua` whenever it differs
/// from this build (it is wisp-owned), `.luarc.json` when missing or `force_support` is set.
pub fn ensure_support_files_for_init(
    init_path: &Path,
    force_support: bool,
) -> Result<Vec<ConfigBundleEntry>, ConfigError> {
    let support = support_paths_for_init(init_path);
    Ok(vec![
        ConfigBundleEntry {
            name: "lua/wisp_meta.lua",
            path: support.meta_lua.clone(),
            status: write_if_changed(&support.meta_lua, WISP_META_LUA)?,
        },
        ConfigBundleEntry {
            name: ".luarc.json",
            path: support.luarc_json.clone(),
            status: write_bundle_file(&support.luarc_json, &render_luarc_json(), force_support)?,
        },
    ])
}

/// Keep the LuaLS type stubs of an existing config dir in step with this build, so editor
/// completion knows every field after an upgrade. Does nothing when `init.lua` is missing.
/// Returns `true` when a file was written.
pub fn refresh_luals_support(init_path: &Path) -> Result<bool, ConfigError> {
    if !init_path.is_file() {
        return Ok(false);
    }
    Ok(ensure_support_files_for_init(init_path, false)?
        .iter()
        .any(|e| e.status != "exists"))
}

/// Write `content` unless the file already holds exactly that (`"exists"`/`"wrote"`/`"updated"`).
fn write_if_changed(path: &Path, content: &str) -> Result<&'static str, ConfigError> {
    match fs::read(path) {
        Ok(old) if old == content.as_bytes() => Ok("exists"),
        Ok(_) => {
            fs::write(path, content)?;
            Ok("updated")
        }
        Err(_) => write_bundle_file(path, content, true),
    }
}

fn write_bundle_file(path: &Path, content: &str, force: bool) -> Result<&'static str, ConfigError> {
    if path.exists() && !force {
        return Ok("exists");
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok("wrote")
}

fn escape_lua_string(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_bootstrap_init_lua_render_explicit_bundle()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let lua_path = dir.path().join("init.lua");
        assert!(ensure_default_init_lua(&lua_path)?);
        assert!(!ensure_default_init_lua(&lua_path)?);

        let content = fs::read_to_string(&lua_path)?;
        assert!(
            !content.contains("require("),
            "defaults and built-ins need no require"
        );
        assert!(content.contains("machine = \"daily_driver\""));
        assert!(content.contains("backends = {"));
        assert!(content.contains("-- roles = {"));
        assert!(content.contains("-- laptop = { dirs = {"));

        // The default plugins are real files the user owns: a deleted one stays deleted.
        let exts = dir.path().join("plugin");
        let profiles = exts.join("profiles.lua");
        assert!(fs::read_to_string(&profiles)?.contains("wisp.register_mode(\"max\""));
        assert!(exts.join("ui.lua").is_file());
        fs::remove_file(&profiles)?;
        assert!(!ensure_default_init_lua(&lua_path)?);
        assert!(!profiles.exists());
        // `wisp config init` restores a missing one without touching init.lua.
        let report = ensure_default_config_bundle(&lua_path, false)?;
        assert!(profiles.is_file());
        let status = |name: &str| {
            report
                .files
                .iter()
                .find(|e| e.name == name)
                .map(|e| e.status)
        };
        assert_eq!(status("init.lua"), Some("exists"));
        assert_eq!(status("plugin/profiles.lua"), Some("wrote"));
        assert_eq!(status("plugin/ui.lua"), Some("exists"));

        let support = support_paths_for_init(&lua_path);
        assert!(support.meta_lua.is_file());
        assert!(support.luarc_json.is_file());
        assert!(fs::read_to_string(&support.meta_lua)?.starts_with("---@meta wisp"));
        assert!(fs::read_to_string(&support.luarc_json)?.contains("\"LuaJIT\""));

        // A stale stub (older wisp) is brought up to date; the user's init.lua is not touched.
        fs::write(&support.meta_lua, "---@meta wisp\n-- old")?;
        assert!(refresh_luals_support(&lua_path)?);
        assert_eq!(fs::read_to_string(&support.meta_lua)?, WISP_META_LUA);
        assert!(!refresh_luals_support(&lua_path)?);
        assert_eq!(fs::read_to_string(&lua_path)?, content);
        assert!(!refresh_luals_support(
            &dir.path().join("missing/init.lua")
        )?);

        let local = render_minimal_init_lua(&InitLuaBootstrapSpec {
            backend: BackendKind::LlamaCpp,
            mode: "max".to_string(),
            llama_model: Some(r#"C:\models\qwen-"4b".gguf"#.to_string()),
            preload: false,
            backend_url: None,
            model: None,
            api_key_env: None,
        });
        // No folder we can name on this OS: falls back to an explicit `file`.
        assert!(local.contains("machine = { preset = \"max\", idle_unload_secs = 1800 }"));
        assert!(!local.contains("require(") && !local.contains("resources ="));
        if !cfg!(windows) {
            assert!(local.contains("laptop = { kind = \"llama_cpp\" }"));
            assert!(local.contains(r#"file = "C:\\models\\qwen-\"4b\".gguf""#));
            assert!(local.contains("main = \"main\","));
        }
        assert!(!local.contains("preload"));

        let folder = render_minimal_init_lua(&InitLuaBootstrapSpec {
            llama_model: Some("/home/me/models/Qwen2.5-Coder-3B-Q4_K_M.gguf".to_string()),
            ..Default::default()
        });
        assert!(folder.contains("laptop = { dirs = { \"/home/me/models\" } }"));
        assert!(folder.contains("main = \"qwen2.5-coder-3b-q4_k_m\","));
        assert!(folder.contains("-- assistant = { model ="));
        assert!(!folder.contains("file ="));

        let openai = render_minimal_init_lua(&InitLuaBootstrapSpec {
            backend: BackendKind::OpenAi,
            mode: "eco".to_string(),
            backend_url: Some("https://api.openai.com/v1".to_string()),
            model: Some("gpt-4o-mini".to_string()),
            api_key_env: Some("OPENAI_API_KEY".to_string()),
            ..Default::default()
        });
        assert!(openai.contains(
            "api = { kind = \"openai\", url = \"https://api.openai.com/v1\", api_key_env = \"OPENAI_API_KEY\" }"
        ));
        assert!(openai.contains("main = \"api/gpt-4o-mini\","));
        Ok(())
    }
}
