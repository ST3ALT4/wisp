//! Every `init.lua` wisp writes or documents must load.

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use wisp_proto::BackendKind;

    use crate::config::{
        InitLuaBootstrapSpec, WispConfig, ensure_default_config_bundle,
        ensure_support_files_for_init, render_minimal_init_lua, write_default_plugins,
    };
    use crate::error::CoreError;

    /// Load `init_path` exactly as wisp does and apply it to a baseline config.
    async fn load(init_path: &Path) -> Result<WispConfig, CoreError> {
        let mut cfg = WispConfig::baseline();
        cfg.sandbox.init_path = Some(init_path.to_path_buf());
        let worker = wisp_lua::runtime::LuaWorker::new(
            crate::lua_bridge::build_lua_runtime_config(&cfg, None, false),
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
                mode: "max".to_string(),
                model: Some("qwen2.5-coder:7b".to_string()),
                ..base.clone()
            },
            InitLuaBootstrapSpec {
                backend: BackendKind::OpenAi,
                mode: "eco".to_string(),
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
        write_default_plugins(&init, false)?;
        for (name, doc, at_least) in [
            ("README.md", include_str!("../../../../README.md"), 3),
            (
                "CONFIGURATION.md",
                include_str!("../../../../docs/CONFIGURATION.md"),
                1,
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
