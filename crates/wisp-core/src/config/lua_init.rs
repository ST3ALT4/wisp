//! Starter `init.lua`, `lua/profiles.lua`, `lua/ui.lua`, and LuaLS (`.luarc.json` + `lua/wisp_meta.lua`) bundle generation.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use wisp_lua::WISP_META_LUA;
use wisp_proto::{BackendKind, MachineProfile};

use super::paths::support_paths_for_init;
use crate::error::CoreError;
use crate::lua_bridge::model_stem;

/// Canonical minimal starter Lua configuration embedded from `docs/init.lua.example`.
const DEFAULT_INIT_LUA_TEMPLATE: &str = include_str!("../../../../docs/init.lua.example");

/// Explicit preset profile definitions embedded from `docs/profiles.lua.example`.
const DEFAULT_PROFILES_LUA_TEMPLATE: &str = include_str!("../../../../docs/profiles.lua.example");

/// Default Lua-rendered CLI output extras (run footer) embedded from `docs/ui.lua.example`.
const DEFAULT_UI_LUA_TEMPLATE: &str = include_str!("../../../../docs/ui.lua.example");

/// Minimal inputs captured by the interactive first-run setup flow to generate `init.lua`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitLuaBootstrapSpec {
    /// Selected inference backend (`llama_cpp`, `ollama`, `openai`, `mock`).
    pub backend: BackendKind,
    /// Selected machine workload preset (`daily_driver`, `pure_ai`, `eco`).
    pub profile: MachineProfile,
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
            profile: MachineProfile::DailyDriver,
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
    /// Logical file name (`init.lua`, `lua/profiles.lua`, `lua/wisp_meta.lua`, `.luarc.json`).
    pub name: &'static str,
    /// Full filesystem path.
    pub path: PathBuf,
    /// Action taken (`"wrote"` or `"exists"`).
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

/// Render the explicit `~/.config/wisp/lua/profiles.lua` preset definitions.
#[must_use]
pub fn render_default_profiles_lua() -> String {
    DEFAULT_PROFILES_LUA_TEMPLATE.to_string()
}

/// Render the default `~/.config/wisp/lua/ui.lua` output hooks (run footer via `wisp.notify`).
#[must_use]
pub fn render_default_ui_lua() -> String {
    DEFAULT_UI_LUA_TEMPLATE.to_string()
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
         -- `wisp config show` prints what wisp resolved: machine budget, models, roles.\n\n\
         require(\"profiles\")\n\
         require(\"ui\") -- extra run output (footer); delete for silent runs\n\n\
         wisp.setup({\n",
    );
    let _ = writeln!(
        out,
        "  -- What this machine is: {}",
        spec.profile.description()
    );
    let _ = writeln!(
        out,
        "  -- Model servers stop after 30 idle minutes (0 = never).\n  \
           machine = {{ preset = \"{}\", idle_unload_secs = 1800 }},\n",
        spec.profile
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
                "    -- assistant = { model = \"<another model>\", works_as = \"thinker\", when = { \"ask\", \"stuck\" }, after = \"unload\" },  -- or \"worker\"\n  },\n",
            );
        }
        None => out.push_str("  -- roles = { main = \"main\" },\n"),
    }
    out.push_str("})\n");
    out
}

/// Create `init.lua`, `lua/profiles.lua`, `lua/wisp_meta.lua`, and `.luarc.json` when missing (or when `force` is `true`).
pub fn ensure_default_config_bundle(
    init_path: &Path,
    force: bool,
) -> Result<ConfigBundleWriteReport, CoreError> {
    let support = support_paths_for_init(init_path);
    let files = vec![
        ConfigBundleEntry {
            name: "init.lua",
            path: init_path.to_path_buf(),
            status: write_bundle_file(init_path, &render_default_init_lua(), force)?,
        },
        ConfigBundleEntry {
            name: "lua/profiles.lua",
            path: support.profiles_lua.clone(),
            status: write_bundle_file(
                &support.profiles_lua,
                &render_default_profiles_lua(),
                force,
            )?,
        },
        ConfigBundleEntry {
            name: "lua/ui.lua",
            path: support.ui_lua.clone(),
            status: write_bundle_file(&support.ui_lua, &render_default_ui_lua(), force)?,
        },
        ConfigBundleEntry {
            name: "lua/wisp_meta.lua",
            path: support.meta_lua.clone(),
            status: write_bundle_file(&support.meta_lua, WISP_META_LUA, force)?,
        },
        ConfigBundleEntry {
            name: ".luarc.json",
            path: support.luarc_json.clone(),
            status: write_bundle_file(&support.luarc_json, &render_luarc_json(), force)?,
        },
    ];
    Ok(ConfigBundleWriteReport { files })
}

/// Create `init.lua` and companion LuaLS/`profiles.lua` support files if missing; returns `true` when `init.lua` was written.
pub fn ensure_default_init_lua(path: &Path) -> Result<bool, CoreError> {
    let report = ensure_default_config_bundle(path, false)?;
    Ok(report
        .files
        .first()
        .is_some_and(|entry| entry.status == "wrote"))
}

/// Write missing LuaLS + `profiles.lua` companion files alongside a custom-rendered `init.lua`.
pub fn ensure_support_files_for_init(
    init_path: &Path,
    force_support: bool,
) -> Result<Vec<ConfigBundleEntry>, CoreError> {
    let support = support_paths_for_init(init_path);
    Ok(vec![
        ConfigBundleEntry {
            name: "lua/profiles.lua",
            path: support.profiles_lua.clone(),
            status: write_bundle_file(
                &support.profiles_lua,
                &render_default_profiles_lua(),
                force_support,
            )?,
        },
        ConfigBundleEntry {
            name: "lua/ui.lua",
            path: support.ui_lua.clone(),
            status: write_bundle_file(&support.ui_lua, &render_default_ui_lua(), force_support)?,
        },
        ConfigBundleEntry {
            name: "lua/wisp_meta.lua",
            path: support.meta_lua.clone(),
            status: write_bundle_file(&support.meta_lua, WISP_META_LUA, force_support)?,
        },
        ConfigBundleEntry {
            name: ".luarc.json",
            path: support.luarc_json.clone(),
            status: write_bundle_file(&support.luarc_json, &render_luarc_json(), force_support)?,
        },
    ])
}

fn write_bundle_file(path: &Path, content: &str, force: bool) -> Result<&'static str, CoreError> {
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
        assert!(content.contains("require(\"profiles\")"));
        assert!(content.contains("preset = \"daily_driver\""));
        assert!(content.contains("backends = {"));
        assert!(content.contains("-- roles = {"));
        assert!(content.contains("-- laptop = { dirs = {"));

        let support = support_paths_for_init(&lua_path);
        assert!(support.profiles_lua.is_file());
        assert!(fs::read_to_string(&support.ui_lua)?.contains("wisp.on(\"on_session_end\""));
        assert!(content.contains("require(\"ui\")"));
        assert!(support.meta_lua.is_file());
        assert!(support.luarc_json.is_file());
        assert!(fs::read_to_string(&support.profiles_lua)?.contains("daily_driver"));
        assert!(fs::read_to_string(&support.meta_lua)?.starts_with("---@meta wisp"));
        assert!(fs::read_to_string(&support.luarc_json)?.contains("\"LuaJIT\""));

        let local = render_minimal_init_lua(&InitLuaBootstrapSpec {
            backend: BackendKind::LlamaCpp,
            profile: MachineProfile::PureAi,
            llama_model: Some(r#"C:\models\qwen-"4b".gguf"#.to_string()),
            preload: false,
            backend_url: None,
            model: None,
            api_key_env: None,
        });
        // No folder we can name on this OS: falls back to an explicit `file`.
        assert!(local.contains("preset = \"pure_ai\""));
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
            profile: MachineProfile::Eco,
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

    fn has_lua() -> bool {
        std::env::var_os("PATH").is_some_and(|p| {
            std::env::split_paths(&p).any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
        })
    }

    /// Load `init_path` exactly as wisp does and apply it to a baseline config.
    async fn load(init_path: &Path) -> Result<crate::config::WispConfig, CoreError> {
        let mut cfg = crate::config::WispConfig::baseline();
        cfg.sandbox.init_path = Some(init_path.to_path_buf());
        let worker = wisp_lua::runtime::LuaWorker::new(
            crate::lua_bridge::build_lua_runtime_config(&cfg, None, &[], false),
        );
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(&mut cfg, &state)?;
        Ok(cfg)
    }

    /// A folder with the GGUF names the docs use.
    fn fake_models(dir: &Path) -> Result<PathBuf, std::io::Error> {
        let models = dir.join("models");
        fs::create_dir_all(&models)?;
        for name in ["qwen2.5-coder-3b-q4_k_m", "qwen3-4b-q4_k_m", "coder-14b"] {
            fs::write(models.join(format!("{name}.gguf")), "")?;
        }
        Ok(models)
    }

    #[tokio::test]
    async fn every_generated_config_is_accepted() -> Result<(), Box<dyn std::error::Error>> {
        if !has_lua() {
            return Ok(());
        }
        let dir = tempfile::TempDir::new()?;
        let init = dir.path().join("init.lua");
        ensure_default_config_bundle(&init, false)?;
        let starter = load(&init).await?;
        assert_eq!(starter.resources.idle_unload_secs, 1800);

        let model = fake_models(dir.path())?.join("coder-14b.gguf");
        let base = InitLuaBootstrapSpec::default();
        let specs = [
            base.clone(),
            InitLuaBootstrapSpec {
                llama_model: Some(model.display().to_string()),
                preload: true,
                ..base.clone()
            },
            InitLuaBootstrapSpec {
                backend_url: Some("http://127.0.0.1:8080".to_string()),
                ..base.clone()
            },
            InitLuaBootstrapSpec {
                backend: BackendKind::Ollama,
                profile: MachineProfile::PureAi,
                model: Some("qwen2.5-coder:7b".to_string()),
                ..base.clone()
            },
            InitLuaBootstrapSpec {
                backend: BackendKind::OpenAi,
                profile: MachineProfile::Eco,
                backend_url: Some("https://api.example.com/v1".to_string()),
                model: Some("some-model".to_string()),
                api_key_env: Some("EXAMPLE_KEY".to_string()),
                ..base.clone()
            },
            InitLuaBootstrapSpec {
                backend: BackendKind::Mock,
                ..base
            },
        ];
        for spec in specs {
            let text = render_minimal_init_lua(&spec);
            fs::write(&init, &text)?;
            let cfg = load(&init).await.map_err(|e| format!("{e}\n{text}"))?;
            assert_eq!(cfg.resources.idle_unload_secs, 1800, "{text}");
            assert_eq!(cfg.backend.kind, spec.backend, "{text}");
            // The suggested assistant line must work once uncommented.
            if spec.backend == BackendKind::Ollama {
                let with_assistant = text
                    .replace("-- assistant = {", "assistant = {")
                    .replace("<another model>", "ollama/big");
                assert_ne!(with_assistant, text);
                fs::write(&init, &with_assistant)?;
                assert!(load(&init).await?.assistant.is_some());
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn documented_configs_are_accepted() -> Result<(), Box<dyn std::error::Error>> {
        if !has_lua() {
            return Ok(());
        }
        let dir = tempfile::TempDir::new()?;
        let models = fake_models(dir.path())?.display().to_string();
        // Without `roles`, the only model in the folder becomes `main`.
        let single = dir.path().join("single");
        fs::create_dir_all(&single)?;
        fs::write(single.join("only.gguf"), "")?;
        let single = single.display().to_string();
        let empty = dir.path().join("empty");
        fs::create_dir_all(&empty)?;
        let init = dir.path().join("init.lua");
        ensure_support_files_for_init(&init, false)?;
        for (name, doc, at_least) in [
            ("README.md", include_str!("../../../../README.md"), 3),
            ("GUIDE.md", include_str!("../../../../docs/GUIDE.md"), 5),
            (
                "CONFIGURATION.md",
                include_str!("../../../../docs/CONFIGURATION.md"),
                2,
            ),
            (
                "ai_prompt.md",
                include_str!("../../../../docs/ai_prompt.md"),
                3,
            ),
        ] {
            let mut checked = 0;
            for block in doc.split("```lua\n").skip(1) {
                let lua = block.split("```").next().unwrap_or_default();
                // Full configs only: fragments and Neovim snippets have no `backends`.
                if !lua.contains("wisp.setup({") || !lua.contains("backends = {") {
                    continue;
                }
                let folder = if lua.contains("roles = {") {
                    &models
                } else {
                    &single
                };
                let lua = lua
                    .replace("~/models", folder)
                    .replace("/mnt/ssd/gguf", &empty.display().to_string());
                fs::write(&init, &lua)?;
                load(&init)
                    .await
                    .map_err(|e| format!("{name}: {e}\n{lua}"))?;
                checked += 1;
            }
            assert!(
                checked >= at_least,
                "{name}: only {checked} configs checked"
            );
        }
        Ok(())
    }
}
