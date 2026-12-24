//! `wisp config <init|show|path|prompt|check>` command handlers.

use std::collections::BTreeMap;
use std::io::{self, IsTerminal};

use anyhow::Result;
use wisp_core::config::{
    ModeSpec, WispConfig, default_lua_init_path, default_trust_path, ensure_default_config_bundle,
    ensure_support_files_for_init, refresh_luals_support, support_paths_for_init,
    write_default_plugins,
};
use wisp_core::sysprobe::{probe_host_for_config, probe_memory_snapshot};
use wisp_proto::ChildLifelinePolicy;

use crate::cli::ConfigAction;
use crate::client::apply_user_lua_setup_for_cli;
use crate::output::{
    CliOutput, ConfigBackendView, ConfigFileInitStatus, ConfigInitReport, ConfigMachineView,
    ConfigModeView, ConfigModelView, ConfigPathsReport, ConfigRoleView, ConfigRolesView,
    ConfigShowReport,
};
use crate::ui::{BootstrapOutcome, run_interactive_bootstrap};

pub(crate) fn cmd_config(config: &WispConfig, action: ConfigAction, out: &CliOutput) -> Result<()> {
    let init_path = config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);
    let support = support_paths_for_init(&init_path);

    match action {
        ConfigAction::Prompt => super::setup_ai::cmd_prompt(config, out),
        ConfigAction::Check { file } => super::setup_ai::cmd_check(config, file.as_deref(), out),
        ConfigAction::Path => out.emit(&ConfigPathsReport {
            init_lua: init_path.display().to_string(),
            lua_dir: support.lua_dir.display().to_string(),
            plugin_dir: support.plugin_dir.display().to_string(),
            meta_lua: support.meta_lua.display().to_string(),
            luarc_json: support.luarc_json.display().to_string(),
            trust: default_trust_path().display().to_string(),
            sessions: config.db_path.display().to_string(),
            socket: config.socket_path.display().to_string(),
        }),
        ConfigAction::Init { force, defaults } => {
            if !defaults
                && !out.as_json
                && io::stdin().is_terminal()
                && io::stdout().is_terminal()
                && (!init_path.exists() || force)
            {
                return match run_interactive_bootstrap(&out.ui, config, &init_path)? {
                    BootstrapOutcome::Written(_) => {
                        // The wizard writes missing plugins; `--force` also resets existing ones.
                        let mut entries = if force {
                            write_default_plugins(&init_path, true)?
                        } else {
                            Vec::new()
                        };
                        entries.extend(ensure_support_files_for_init(&init_path, force)?);
                        for entry in entries {
                            eprintln!(
                                "  {} {} ({})",
                                entry.name,
                                entry.path.display(),
                                entry.status
                            );
                        }
                        Ok(())
                    }
                    BootstrapOutcome::CloudAi => super::setup_ai::cmd_prompt(config, out),
                    BootstrapOutcome::Cancelled => Ok(()),
                };
            }

            let report = ensure_default_config_bundle(&init_path, force)?;
            let files = report
                .files
                .into_iter()
                .map(|entry| ConfigFileInitStatus {
                    name: entry.name,
                    path: entry.path.display().to_string(),
                    status: entry.status,
                })
                .collect();

            out.emit(&ConfigInitReport { files })
        }
        ConfigAction::Show => {
            // Keep editor completion in step with this build (no-op when current).
            let _ = refresh_luals_support(&init_path);
            let mut effective = config.clone();
            apply_user_lua_setup_for_cli(&mut effective)?;
            let report = build_config_show_report(&effective, &init_path);
            out.emit(&report)
        }
    }
}

pub(crate) fn build_config_show_report(
    cfg: &WispConfig,
    init_path: &std::path::Path,
) -> ConfigShowReport {
    let host = probe_host_for_config(cfg);
    let mem = probe_memory_snapshot();
    let active_spec = cfg.resolved_active_mode_spec(
        host.preferred_inference_cores,
        host.physical_cores,
        host.total_ram_mib,
        mem.available_mib,
    );

    // Only the modes Lua registered exist (normally `plugin/profiles.lua`).
    let modes: BTreeMap<_, _> = cfg
        .modes
        .iter()
        .map(|(name, spec)| (name.clone(), mode_view_from_spec(spec)))
        .collect();

    let main = ConfigRoleView {
        model: cfg.role_keys.main.clone(),
        endpoint: ConfigBackendView::from_config(&cfg.backend),
    };
    // A custom role sharing main's model has no separate endpoint; show it on main's.
    let custom = cfg
        .roles
        .custom
        .iter()
        .map(|(name, r)| {
            let view = ConfigRoleView {
                model: r.model_key.clone(),
                endpoint: ConfigBackendView::from_config(
                    r.backend.as_ref().unwrap_or(&cfg.backend),
                ),
            };
            (name.clone(), view)
        })
        .collect();
    let assistant = cfg.assistant.as_ref().map(|a| ConfigRoleView {
        model: Some(a.model_key.clone()),
        endpoint: ConfigBackendView::from_config(&a.backend),
    });

    let mut users: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    if let Some(ref k) = cfg.role_keys.main {
        users
            .entry(k.as_str())
            .or_default()
            .push("main".to_string());
    }
    if let Some(ref a) = cfg.assistant {
        users
            .entry(a.model_key.as_str())
            .or_default()
            .push(role_with_after(
                &format!("assistant:{}", a.works_as),
                a.after,
            ));
    }
    for (name, r) in &cfg.roles.custom {
        if let Some(ref k) = r.model_key {
            users
                .entry(k.as_str())
                .or_default()
                .push(role_with_after(name, r.lifeline));
        }
    }
    let model_details = cfg
        .model_endpoints
        .iter()
        .map(|(key, ep)| {
            let source = ep.llama.model.clone().unwrap_or_else(|| {
                format!(
                    "{} {}",
                    ep.effective_url(),
                    ep.model.as_deref().unwrap_or("-")
                )
            });
            ConfigModelView {
                key: key.clone(),
                source,
                ctx: ep.llama.ctx_size,
                threads: ep.llama.threads,
                roles: users.get(key.as_str()).cloned().unwrap_or_default(),
                preload: ep.llama.model.is_some().then_some(ep.llama.auto_start),
            }
        })
        .collect();

    ConfigShowReport {
        profile: cfg.active_mode_name(),
        profile_description: cfg.active_profile_description(),
        active_mode: mode_view_from_spec(&active_spec),
        machine: ConfigMachineView {
            physical_cores: host.physical_cores,
            preferred_cores: host.preferred_inference_cores,
            total_ram_mib: host.total_ram_mib,
            available_ram_mib: mem.available_mib,
        },
        roles: ConfigRolesView {
            main,
            assistant,
            custom,
        },
        models: cfg.model_endpoints.keys().cloned().collect(),
        model_details,
        threads: cfg.models.threads,
        num_ctx: cfg.models.num_ctx,
        warmup: cfg.models.warmup,
        reserve_cores: cfg.effective_reserve_cores(host.preferred_inference_cores),
        keep_free_ram_mib: cfg.effective_keep_free_ram_mib(host.total_ram_mib),
        max_ram_pct: cfg.effective_max_ram_pct(),
        max_swap_used_mib: cfg.resources.max_swap_used_mib,
        max_mem_stall_pct: cfg.resources.max_mem_stall_pct,
        idle_unload_secs: cfg.resources.idle_unload_secs,
        harness_cpus: cfg.resources.harness_cpus.clone(),
        max_steps: cfg.agent.max_steps,
        auto_approve: cfg.agent.auto_approve,
        stop_repeats: cfg.agent.stop_repeats,
        compaction_trigger_tokens: cfg.agent.compaction_trigger_tokens,
        compaction_trigger_pct: cfg.agent.compaction_trigger_pct,
        compaction_keep_recent: cfg.agent.compaction_keep_recent,
        compaction_summarizer_on_main: cfg.agent.compaction_summarizer_on_main,
        continue_with: cfg.agent.continue_with.as_str(),
        default_harness: cfg.agent.default_harness.clone(),
        tools_max: cfg.tools.max_tools,
        tools_enabled: cfg.tools.enabled.clone(),
        tools_disabled: cfg.tools.disabled.clone(),
        command_timeout_secs: cfg.tools.command_timeout_secs,
        find_ignore: cfg.tools.find_ignore.clone(),
        git_diff_context: cfg.tools.git_diff_context,
        tool_output_max_pct: cfg.tools.output.max_pct,
        tool_output_max_kib: cfg.tools.output.max_kib,
        tool_read_max_kib: cfg.tools.output.read_max_kib,
        auto_verify: cfg.verify.auto_verify,
        lsp_diagnostics: cfg.verify.lsp_diagnostics,
        verify_command: cfg.verify.command.clone(),
        verify_timeout_secs: cfg.verify.timeout_secs,
        ide_adapter: cfg.ide.adapter.clone(),
        ide_socket: cfg.ide.socket.clone(),
        ide_max_diagnostics: cfg.ide.max_diagnostics,
        ide_interactive_approval: cfg.ide.interactive_approval,
        prompt_system_custom: cfg.prompt.system.is_some(),
        assistant_prompt_custom: cfg
            .assistant
            .as_ref()
            .is_some_and(|a| a.system_prompt.is_some()),
        compaction_prompt_custom: cfg.agent.compaction_system_prompt.is_some(),
        prompt_append: cfg.prompt.append.clone(),
        prompt_user_prefix: cfg.prompt.user_prefix.clone(),
        prompt_user_suffix: cfg.prompt.user_suffix.clone(),
        prompt_stop: cfg.prompt.stop.clone(),
        lua_capabilities: cfg.sandbox.capabilities.clone().unwrap_or_else(|| {
            vec![
                "fs_read".to_string(),
                "ide_rpc".to_string(),
                "infer".to_string(),
            ]
        }),
        lua_max_instructions: cfg.sandbox.max_instructions_per_hook,
        lua_max_memory_kib: cfg.sandbox.max_memory_kib,
        init_lua: init_path.display().to_string(),
        socket: cfg.socket_path.display().to_string(),
        sessions: cfg.db_path.display().to_string(),
        modes,
    }
}

fn mode_view_from_spec(spec: &ModeSpec) -> ConfigModeView {
    ConfigModeView {
        description: spec.description.clone(),
        reserve_cores: spec.reserve_cores,
        keep_free_ram_mib: spec.keep_free_ram_mib,
        max_ram_pct: spec.max_ram_pct,
        max_threads: spec.max_threads,
        max_ctx: spec.max_ctx,
        nice_level: spec.nice_level,
        daemon_worker_threads: spec.daemon_worker_threads,
        concurrency_gate: spec.concurrency_gate.map(|g| g.to_string()),
    }
}

/// `name (after …)` in the words `roles.<name>.after` uses.
fn role_with_after(name: &str, after: Option<ChildLifelinePolicy>) -> String {
    match after {
        None => name.to_string(),
        Some(ChildLifelinePolicy::FreeImmediately) => format!("{name} (unload)"),
        Some(ChildLifelinePolicy::IdleTtl { secs }) => format!("{name} (keep_warm {secs}s)"),
        Some(ChildLifelinePolicy::WaitForUser) => format!("{name} (keep)"),
    }
}
