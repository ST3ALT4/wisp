//! Starter `init.lua` rendering and minimal bootstrap generator for `wisp`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use wisp_proto::{BackendKind, MachineProfile};

use crate::error::CoreError;

/// Canonical minimal starter Lua configuration embedded from `docs/init.lua.example`.
const DEFAULT_INIT_LUA_TEMPLATE: &str = include_str!("../../../../docs/init.lua.example");

/// Minimal inputs captured by the interactive first-run setup flow to generate `init.lua`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitLuaBootstrapSpec {
    /// Selected inference backend (`llama_cpp`, `ollama`, `mock`).
    pub backend: BackendKind,
    /// Selected machine workload preset (`daily_driver`, `pure_ai`, `eco`).
    pub machine_profile: MachineProfile,
    /// Optional local GGUF model path for managed `llama-server`.
    pub llama_model: Option<String>,
    /// Whether `wispd` should auto-start and manage `llama-server`.
    pub llama_auto_start: bool,
    /// Optional explicit remote/custom `llama-server` endpoint URL.
    pub llamacpp_url: Option<String>,
    /// Optional explicit Ollama endpoint URL.
    pub ollama_url: Option<String>,
}

impl Default for InitLuaBootstrapSpec {
    fn default() -> Self {
        Self {
            backend: BackendKind::LlamaCpp,
            machine_profile: MachineProfile::DailyDriver,
            llama_model: None,
            llama_auto_start: false,
            llamacpp_url: None,
            ollama_url: None,
        }
    }
}

/// Render the minimal commented starter `~/.config/wisp/init.lua`.
#[must_use]
pub fn render_default_init_lua() -> String {
    DEFAULT_INIT_LUA_TEMPLATE.to_string()
}

/// Render a minimal tailored `init.lua` matching the essential selections in `spec`.
#[must_use]
pub fn render_minimal_init_lua(spec: &InitLuaBootstrapSpec) -> String {
    let mut out = String::from(
        "-- ~/.config/wisp/init.lua — Wisp configuration entrypoint\n\
         -- Place optional modules in `~/.config/wisp/lua/*.lua` and load with `require(\"...\")`.\n\n\
         wisp.setup({\n",
    );
    let _ = writeln!(out, "  backend = \"{}\",", spec.backend);
    let _ = writeln!(out, "  machine_profile = \"{}\",", spec.machine_profile);

    match spec.backend {
        BackendKind::LlamaCpp => {
            if let Some(ref url) = spec.llamacpp_url {
                let _ = writeln!(out, "  llamacpp_url = \"{}\",", escape_lua_string(url));
            }
            if let Some(ref model) = spec.llama_model {
                out.push_str("  llama = {\n");
                let _ = writeln!(out, "    model = \"{}\",", escape_lua_string(model));
                if spec.llama_auto_start {
                    out.push_str("    auto_start = true,\n");
                }
                out.push_str("  },\n");
            } else if spec.llamacpp_url.is_none() {
                out.push_str(
                    "  -- llama = { model = \"/path/to/model.gguf\", auto_start = true },\n",
                );
            }
        }
        BackendKind::Ollama => {
            if let Some(ref url) = spec.ollama_url {
                let _ = writeln!(out, "  ollama_url = \"{}\",", escape_lua_string(url));
            }
        }
        BackendKind::Mock => {}
    }

    out.push_str("})\n");
    out
}

/// Create `path` from [`render_default_init_lua`] if it does not already exist; returns `true` when written.
pub fn ensure_default_init_lua(path: &Path) -> Result<bool, CoreError> {
    if path.exists() {
        return Ok(false);
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, render_default_init_lua())?;
    Ok(true)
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
    fn default_and_bootstrap_init_lua_render_minimal_valid_lua()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let lua_path = dir.path().join("init.lua");
        assert!(ensure_default_init_lua(&lua_path)?);
        assert!(!ensure_default_init_lua(&lua_path)?);
        let content = fs::read_to_string(&lua_path)?;
        assert!(content.contains("wisp.setup({"));
        assert!(!content.contains("conf.d"));
        assert!(!content.contains("wisp.conf"));

        let local = render_minimal_init_lua(&InitLuaBootstrapSpec {
            backend: BackendKind::LlamaCpp,
            machine_profile: MachineProfile::PureAi,
            llama_model: Some(r#"C:\models\qwen-"4b".gguf"#.to_string()),
            llama_auto_start: true,
            llamacpp_url: None,
            ollama_url: None,
        });
        assert!(local.contains("backend = \"llama_cpp\""));
        assert!(local.contains("machine_profile = \"pure_ai\""));
        assert!(local.contains(r#"model = "C:\\models\\qwen-\"4b\".gguf""#));
        assert!(local.contains("auto_start = true"));

        let ollama = render_minimal_init_lua(&InitLuaBootstrapSpec {
            backend: BackendKind::Ollama,
            machine_profile: MachineProfile::Eco,
            ollama_url: Some("http://100.64.0.12:11434".to_string()),
            ..Default::default()
        });
        assert!(ollama.contains("backend = \"ollama\""));
        assert!(ollama.contains("ollama_url = \"http://100.64.0.12:11434\""));
        Ok(())
    }
}
