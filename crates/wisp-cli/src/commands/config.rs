//! `wisp config <init|path>` command handlers.

use std::fs;
use std::path::Path;

use anyhow::Result;
use wisp_core::conf::{render_default_conf, render_default_init_lua};
use wisp_core::config::{WispConfig, default_conf_path, default_lua_init_path, default_trust_path};

use crate::cli::ConfigAction;
use crate::output::{CliOutput, ConfigFileInitStatus, ConfigInitReport, ConfigPathsReport};

pub(crate) fn cmd_config(config: &WispConfig, action: ConfigAction, out: &CliOutput) -> Result<()> {
    let conf_path = default_conf_path();
    let init_path = config
        .lua_init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);

    match action {
        ConfigAction::Path => out.emit(&ConfigPathsReport {
            wisp_conf: conf_path.display().to_string(),
            init_lua: init_path.display().to_string(),
            trust: default_trust_path().display().to_string(),
            sessions: config.db_path.display().to_string(),
            socket: config.socket_path.display().to_string(),
        }),
        ConfigAction::Init { force } => {
            if let Some(parent) = conf_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let conf_status = write_if_missing_or_force(&conf_path, &render_default_conf(), force)?;
            let lua_status =
                write_if_missing_or_force(&init_path, &render_default_init_lua(), force)?;

            out.emit(&ConfigInitReport {
                files: vec![
                    ConfigFileInitStatus {
                        name: "wisp.conf",
                        path: conf_path.display().to_string(),
                        status: conf_status,
                    },
                    ConfigFileInitStatus {
                        name: "init.lua",
                        path: init_path.display().to_string(),
                        status: lua_status,
                    },
                ],
            })
        }
    }
}

fn write_if_missing_or_force(path: &Path, content: &str, force: bool) -> Result<&'static str> {
    if !path.exists() || force {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, content)?;
        Ok("wrote")
    } else {
        Ok("exists")
    }
}
