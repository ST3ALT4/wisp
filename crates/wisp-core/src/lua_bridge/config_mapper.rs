//! Translates declarative streamlined Lua `wisp.setup(...)` and `register_*` specs into [`WispConfig`].

use std::path::Path;

use std::collections::BTreeMap;
use wisp_lua::runtime::{LoadedLuaState, default_worker_capabilities};

use wisp_lua::{
    Capability, CapabilitySet, LuaAgentOverrides, LuaConfigOverrides, LuaMachine, LuaModeSpec,
    LuaRoleSpec, LuaRuntimeConfig,
};

use crate::config::parsers::{
    apply_profile_or_mode, parse_concurrency_gate_strict, parse_machine_profile_strict,
};
use crate::config::{
    MAX_RUN_STEPS, ModeSpec, WispConfig, default_lua_init_path, default_trust_path,
};
use crate::error::CoreError;
use crate::lua_bridge::limits::{at_least, in_range};
use crate::lua_bridge::roles::resolve_roles;
use crate::lua_bridge::simple::desugar;
use crate::tools::{MAX_COMMAND_TIMEOUT_SECS, tool_schemas_filtered};

/// Least RAM (MiB) a config may ask to keep free.
const MIN_FREE_RAM_MIB: u64 = 256;

/// Build a [`LuaRuntimeConfig`] from [`WispConfig`], optional `cwd`, and pinned harness CPUs.
#[must_use]
pub fn build_lua_runtime_config(
    config: &WispConfig,
    cwd: Option<&Path>,
    harness_cpus: &[usize],
    allow_all_tools: bool,
) -> LuaRuntimeConfig {
    let user_init_path = config.sandbox.init_path.clone().or_else(|| {
        let p = default_lua_init_path();
        p.is_file().then_some(p)
    });
    let workspace_init_path = cwd.and_then(|dir| {
        let candidate = dir.join(".wisp").join("init.lua");
        candidate.is_file().then_some(candidate)
    });

    let raw_caps = config.sandbox.capabilities.as_deref();
    let capabilities = if let Some(list) = raw_caps {
        let caps: Vec<Capability> = list
            .iter()
            .filter_map(|s| Capability::from_name(s))
            .collect();
        CapabilitySet::from_iter_caps(caps)
    } else if allow_all_tools {
        CapabilitySet::from_iter_caps([
            Capability::FsRead,
            Capability::FsWrite,
            Capability::Shell,
            Capability::IdeRpc,
            Capability::Infer,
        ])
    } else {
        default_worker_capabilities()
    };

    LuaRuntimeConfig {
        user_init_path,
        workspace_init_path,
        trust_path: Some(default_trust_path()),
        max_instructions_per_hook: config.sandbox.max_instructions_per_hook,
        max_memory_kib: config.sandbox.max_memory_kib,
        capabilities,
        harness_cpus: harness_cpus.to_vec(),
    }
}

/// Apply full loaded Lua state (`setup` config + `register_role` + `register_mode`) onto [`WispConfig`].
///
/// All-or-nothing: on error `cfg` is left unchanged.
///
/// # Errors
/// Returns [`CoreError::Config`] when `backends` / `models` / `roles` are inconsistent.
pub fn apply_lua_state(cfg: &mut WispConfig, state: &LoadedLuaState) -> Result<(), CoreError> {
    let mut next = cfg.clone();
    for (name, spec) in &state.modes {
        next.modes
            .insert(name.to_ascii_lowercase(), mode_from_spec(name, spec)?);
    }
    apply_overrides(&mut next, &state.config, &state.roles)?;
    let lua_tools: Vec<&str> = state.tools.iter().map(|t| t.name.as_str()).collect();
    check_tool_names("tools.enabled", next.tools.enabled.as_deref(), &lua_tools)?;
    check_tool_names("tools.disabled", Some(&next.tools.disabled), &lua_tools)?;
    *cfg = next;
    Ok(())
}

fn cfg_err(msg: String) -> CoreError {
    CoreError::Config(msg)
}

fn mode_from_spec(name: &str, spec: &LuaModeSpec) -> Result<ModeSpec, CoreError> {
    let field = |f: &str| format!("mode `{name}`: {f}");
    Ok(ModeSpec {
        description: spec.description.clone(),
        os_reserved_cores: spec.os_reserved_cores,
        min_avail_ram_mib: at_least(
            &field("min_avail_ram_mib"),
            spec.min_avail_ram_mib,
            MIN_FREE_RAM_MIB,
        )?,
        max_ram_pct: in_range(&field("max_ram_pct"), spec.max_ram_pct, 10, 95)?,
        max_threads: at_least(&field("max_threads"), spec.max_threads, 1)?,
        max_ctx_cap: at_least(&field("max_ctx_cap"), spec.max_ctx_cap, 256)?,
        nice_level: in_range(&field("nice_level"), spec.nice_level, -20, 19)?,
        daemon_worker_threads: in_range(
            &field("daemon_worker_threads"),
            spec.daemon_worker_threads,
            1,
            4,
        )?,
        concurrency_gate: spec
            .concurrency_gate
            .as_deref()
            .map(|raw| {
                parse_concurrency_gate_strict(raw).ok_or_else(|| {
                    cfg_err(format!(
                        "{}: unknown `{raw}` (use \"mutual_exclusion\", \"throttled_concurrent\" or \"parallel_budgeted\")",
                        field("concurrency_gate")
                    ))
                })
            })
            .transpose()?,
    })
}

/// A misspelled tool in `tools.disabled` would leave that tool on, so unknown names are errors.
fn check_tool_names(
    field: &str,
    names: Option<&[String]>,
    lua_tools: &[&str],
) -> Result<(), CoreError> {
    let builtin = tool_schemas_filtered(usize::MAX, None, &[]);
    let known: Vec<&str> = builtin
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .chain(lua_tools.iter().copied())
        .collect();
    match names
        .unwrap_or_default()
        .iter()
        .find(|n| !known.contains(&n.as_str()))
    {
        Some(n) => Err(cfg_err(format!(
            "{field}: no tool `{n}` (have: {})",
            known.join(", ")
        ))),
        None => Ok(()),
    }
}

/// The active mode and the granted capabilities may come from Lua or from `WISP_*` variables;
/// check the names once both are in.
fn check_names(cfg: &WispConfig) -> Result<(), CoreError> {
    if let Some(ref mode) = cfg.active_mode
        && !cfg.modes.contains_key(mode)
    {
        let mut have = vec!["daily_driver", "pure_ai", "eco"];
        have.extend(
            cfg.modes
                .keys()
                .map(String::as_str)
                .filter(|k| parse_machine_profile_strict(k).is_none()),
        );
        return Err(cfg_err(format!(
            "machine preset `{mode}` does not exist (have: {}; add one with wisp.register_mode)",
            have.join(", ")
        )));
    }
    for cap in cfg.sandbox.capabilities.iter().flatten() {
        if Capability::from_name(cap).is_none() {
            return Err(cfg_err(format!(
                "sandbox.capabilities: unknown `{cap}` (use fs_read, fs_write, shell, net, ide_rpc, infer)"
            )));
        }
    }
    Ok(())
}

/// Apply `wisp.setup({...})` overrides loaded from Lua onto [`WispConfig`].
///
/// # Errors
/// Returns [`CoreError::Config`] when `backends` / `models` / `roles` are inconsistent.
pub fn apply_lua_overrides(
    cfg: &mut WispConfig,
    over: &LuaConfigOverrides,
) -> Result<(), CoreError> {
    apply_overrides(cfg, over, &BTreeMap::new())
}

fn apply_overrides(
    cfg: &mut WispConfig,
    over: &LuaConfigOverrides,
    registered_roles: &BTreeMap<String, LuaRoleSpec>,
) -> Result<(), CoreError> {
    let (desugared, registered) = desugar(over, registered_roles)?;
    let over = &desugared;
    if let Some(ref machine) = over.machine {
        apply_machine(cfg, machine)?;
    }
    resolve_roles(cfg, over, &registered)?;
    if let Some(ref a) = over.agent {
        apply_agent_overrides(cfg, a)?;
    }
    if let Some(ref tools) = over.tools {
        apply_tools_overrides(cfg, tools)?;
    }
    if let Some(ref v) = over.verify {
        apply_verify_overrides(cfg, v)?;
    }
    if let Some(ref ide) = over.ide {
        apply_ide_overrides(cfg, ide)?;
    }
    if let Some(ref pr) = over.prompt {
        apply_prompt_overrides(cfg, pr);
    }
    if let Some(ref samp) = over.sampling {
        if let Some(ref off) = samp.off {
            cfg.sampling.off.merge(off);
        }
        if let Some(ref low) = samp.low {
            cfg.sampling.low.merge(low);
        }
        if let Some(ref high) = samp.high {
            cfg.sampling.high.merge(high);
        }
    }
    if let Some(ref sb) = over.sandbox {
        apply_sandbox_overrides(cfg, sb)?;
    }
    check_names(cfg)
}

/// Lower `machine` onto the preset, the resource limits, and the active mode's caps.
fn apply_machine(cfg: &mut WispConfig, machine: &LuaMachine) -> Result<(), CoreError> {
    if let Some(preset) = machine.preset() {
        apply_profile_or_mode(cfg, preset);
    }
    let LuaMachine::Table(m) = machine else {
        return Ok(());
    };
    let res = &mut cfg.resources;
    if let Some(cores) = m.reserve_cores {
        res.os_reserved_cores = Some(cores);
    }
    if let Some(ram) = at_least(
        "machine.keep_free_ram_mib",
        m.keep_free_ram_mib,
        MIN_FREE_RAM_MIB,
    )? {
        res.min_avail_ram_mib = Some(ram);
    }
    if let Some(pct) = in_range("machine.max_ram_pct", m.max_ram_pct, 10, 95)? {
        res.max_ram_pct = Some(pct);
    }
    if let Some(swap) = m.max_swap_used_mib {
        res.max_swap_used_mib = swap;
    }
    if let Some(pct) = in_range("machine.max_mem_stall_pct", m.max_mem_stall_pct, 0, 100)? {
        res.max_mem_stall_pct = pct;
    }
    if let Some(secs) = m.idle_unload_secs {
        res.idle_unload_secs = secs;
    }
    if let Some(ref cpus) = m.harness_cpus {
        res.harness_cpus = (!cpus.is_empty()).then(|| cpus.clone());
    }
    at_least("machine.max_threads", m.max_threads, 1)?;
    at_least("machine.max_ctx", m.max_ctx, 256)?;
    if m.max_threads.is_some() || m.max_ctx.is_some() {
        let key = cfg.active_mode_name().to_ascii_lowercase();
        // Not `entry().or_default()` for a mode that does not exist: `check_names` reports it.
        if cfg.active_mode.is_none() || cfg.modes.contains_key(&key) {
            let mode = cfg.modes.entry(key).or_default();
            mode.max_threads = m.max_threads.or(mode.max_threads);
            mode.max_ctx_cap = m.max_ctx.or(mode.max_ctx_cap);
        }
    }
    Ok(())
}

fn apply_agent_overrides(cfg: &mut WispConfig, a: &LuaAgentOverrides) -> Result<(), CoreError> {
    if let Some(ms) = in_range("agent.max_steps", a.max_steps, 1, MAX_RUN_STEPS)? {
        cfg.agent.max_steps = ms;
    }
    if let Some(aa) = a.auto_approve {
        cfg.agent.auto_approve = aa;
    }
    if let Some(tok) = at_least(
        "agent.compaction_trigger_tokens",
        a.compaction_trigger_tokens,
        512,
    )? {
        cfg.agent.compaction_trigger_tokens = Some(tok);
    }
    if let Some(ref role) = a.compaction_summarizer {
        let role = role.trim();
        cfg.agent.compaction_summarizer = (!role.is_empty()).then(|| role.to_string());
    }
    if let Some(secs) = in_range(
        "agent.compaction_timeout_secs",
        a.compaction_timeout_secs,
        5,
        900,
    )? {
        cfg.agent.compaction_timeout_secs = secs;
    }
    if let Some(ref h) = a.default_harness {
        cfg.agent.default_harness = Some(h.clone());
    }
    Ok(())
}

fn apply_tools_overrides(
    cfg: &mut WispConfig,
    tools: &wisp_lua::LuaToolsOverrides,
) -> Result<(), CoreError> {
    if let Some(m) = tools.max_tools {
        cfg.tools.max_tools = Some(m);
    }
    if let Some(ref en) = tools.enabled {
        cfg.tools.enabled = Some(en.clone());
    }
    if !tools.disabled.is_empty() {
        cfg.tools.disabled = tools.disabled.clone();
    }
    if let Some(secs) = in_range(
        "tools.command_timeout_secs",
        tools.command_timeout_secs,
        1,
        MAX_COMMAND_TIMEOUT_SECS,
    )? {
        cfg.tools.command_timeout_secs = secs;
    }
    if let Some(ref ignore) = tools.find_ignore {
        cfg.tools.find_ignore = ignore.clone();
    }
    if let Some(ctx) = in_range("tools.git_diff_context", tools.git_diff_context, 0, 20)? {
        cfg.tools.git_diff_context = ctx;
    }
    if let Some(allow) = tools.allow_outside_workspace {
        cfg.tools.allow_outside_workspace = allow;
    }
    if let Some(ref keep) = tools.keep_env {
        cfg.tools.keep_env = keep.clone();
    }
    if let Some(ref allow) = tools.allow_commands {
        cfg.tools.allow_commands = allow.clone();
    }
    if let Some(ref deny) = tools.deny_commands {
        cfg.tools.deny_commands = deny.clone();
    }
    Ok(())
}

fn apply_verify_overrides(
    cfg: &mut WispConfig,
    v: &wisp_lua::LuaVerifyOverrides,
) -> Result<(), CoreError> {
    if let Some(av) = v.auto_verify {
        cfg.verify.auto_verify = av;
    }
    if let Some(lsp) = v.lsp_diagnostics {
        cfg.verify.lsp_diagnostics = lsp;
    }
    if let Some(ref cmd) = v.command {
        cfg.verify.command = Some(cmd.clone());
    }
    if let Some(secs) = in_range(
        "verify.timeout_secs",
        v.timeout_secs,
        1,
        MAX_COMMAND_TIMEOUT_SECS,
    )? {
        cfg.verify.timeout_secs = secs;
    }
    Ok(())
}

fn apply_ide_overrides(
    cfg: &mut WispConfig,
    ide: &wisp_lua::LuaIdeOverrides,
) -> Result<(), CoreError> {
    if let Some(ref adapter) = ide.adapter {
        let adapter = adapter.trim().to_ascii_lowercase();
        if !matches!(adapter.as_str(), "auto" | "socket" | "none") {
            return Err(cfg_err(format!(
                "ide.adapter: unknown `{adapter}` (use \"auto\", \"socket\" or \"none\")"
            )));
        }
        cfg.ide.adapter = adapter;
    }
    if let Some(ref sock) = ide.socket {
        cfg.ide.socket = Some(sock.clone());
    }
    if let Some(md) = at_least("ide.max_diagnostics", ide.max_diagnostics, 1)? {
        cfg.ide.max_diagnostics = md;
    }
    if let Some(ia) = ide.interactive_approval {
        cfg.ide.interactive_approval = ia;
    }
    Ok(())
}

fn apply_sandbox_overrides(
    cfg: &mut WispConfig,
    sb: &wisp_lua::LuaSandboxOverrides,
) -> Result<(), CoreError> {
    if let Some(ref caps) = sb.capabilities {
        cfg.sandbox.capabilities = Some(caps.clone());
    }
    if let Some(mi) = at_least(
        "sandbox.max_instructions_per_hook",
        sb.max_instructions_per_hook,
        1,
    )? {
        cfg.sandbox.max_instructions_per_hook = mi;
    }
    if let Some(mk) = at_least("sandbox.max_memory_kib", sb.max_memory_kib, 1)? {
        cfg.sandbox.max_memory_kib = mk;
    }
    Ok(())
}

fn apply_prompt_overrides(cfg: &mut WispConfig, pr: &wisp_lua::LuaPromptOverrides) {
    if let Some(ref sys) = pr.system {
        cfg.prompt.system = Some(sys.clone());
    }
    if let Some(ref app) = pr.append {
        cfg.prompt.append = Some(app.clone());
    }
    if let Some(ref pre) = pr.user_prefix {
        cfg.prompt.user_prefix = Some(pre.clone());
    }
    if let Some(ref suf) = pr.user_suffix {
        cfg.prompt.user_suffix = Some(suf.clone());
    }
    if let Some(ref files) = pr.instruction_files {
        cfg.prompt.instruction_files = Some(files.clone());
    }
    if let Some(max) = pr.instructions_max_bytes {
        cfg.prompt.instructions_max_bytes = Some(max);
    }
    for (k, v) in &pr.chat_template_kwargs {
        cfg.prompt.chat_template_kwargs.insert(k.clone(), v.clone());
    }
    if let Some(ref stop) = pr.stop {
        cfg.prompt.stop = stop.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wisp_lua::runtime::LoadedLuaState;
    use wisp_lua::{LuaAgentOverrides, LuaConfigOverrides, LuaModeSpec, LuaPromptOverrides};
    use wisp_proto::{BackendKind, MachineProfile};

    #[test]
    fn apply_lua_state_maps_sections_modes_and_roles() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        let mut config: LuaConfigOverrides = serde_json::from_value(serde_json::json!({
            "machine": { "preset": "pure_ai", "max_ram_pct": 85, "keep_free_ram_mib": 2048,
                         "reserve_cores": 2, "harness_cpus": [0, 1] },
            "backends": { "openai": { "kind": "openai", "url": "https://api.openai.com/v1",
                                      "api_key_env": "OPENAI_API_KEY" } },
            "models": { "gpt": { "name": "gpt-4o-mini" } },
            "roles": { "main": "gpt" }
        }))?;
        config.agent = Some(LuaAgentOverrides {
            max_steps: Some(24),
            auto_approve: Some(true),
            compaction_trigger_tokens: Some(4096),
            compaction_summarizer: Some("fast".to_string()),
            compaction_timeout_secs: Some(60),
            default_harness: Some("custom".to_string()),
        });
        // Decoded the way Lua sends it: an empty Lua table arrives as `{}` and disables
        // project instructions.
        config.prompt = Some(serde_json::from_value::<LuaPromptOverrides>(
            serde_json::json!({
                "system": "Be concise.",
                "instruction_files": {},
                "instructions_max_bytes": 4096
            }),
        )?);
        let state = LoadedLuaState {
            config,
            modes: BTreeMap::from([(
                "pure_ai".to_string(),
                LuaModeSpec {
                    description: Some("Dedicated workstation".to_string()),
                    max_ram_pct: Some(88),
                    concurrency_gate: Some("mutual_exclusion".to_string()),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        };

        apply_lua_state(&mut cfg, &state)?;
        assert_eq!(cfg.profile, MachineProfile::PureAi);
        assert_eq!(cfg.backend.kind, BackendKind::OpenAi);
        assert_eq!(cfg.backend.effective_url(), "https://api.openai.com/v1");
        assert_eq!(cfg.backend.api_key_env.as_deref(), Some("OPENAI_API_KEY"));
        assert_eq!(cfg.main_model_override(), Some("gpt-4o-mini"));
        assert_eq!(cfg.resources.max_ram_pct, Some(85));
        assert_eq!(cfg.resources.harness_cpus, Some(vec![0, 1]));
        assert_eq!(cfg.agent.max_steps, 24);
        assert_eq!(cfg.agent.compaction_summarizer.as_deref(), Some("fast"));
        assert_eq!(cfg.agent.compaction_timeout_secs, 60);
        assert_eq!(cfg.prompt.system.as_deref(), Some("Be concise."));
        assert!(cfg.prompt.instruction_file_names().is_empty());
        assert_eq!(cfg.prompt.instructions_byte_cap(), 4096);
        let mode = cfg.resolved_active_mode_spec(8, 8, 32768, 16384);
        assert_eq!(mode.description.as_deref(), Some("Dedicated workstation"));
        assert_eq!(mode.max_ram_pct, Some(85));
        Ok(())
    }

    #[test]
    fn apply_lua_state_is_all_or_nothing() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        let before = cfg.backend.clone();
        let state = LoadedLuaState {
            config: serde_json::from_value(serde_json::json!({
                "machine": "eco",
                "models": { "x": { "name": "y" } },
                "roles": { "main": "x" }
            }))?,
            ..Default::default()
        };
        assert!(apply_lua_state(&mut cfg, &state).is_err());
        assert_eq!(cfg.backend, before);
        assert_eq!(cfg.profile, MachineProfile::DailyDriver);
        Ok(())
    }

    #[test]
    fn short_form_matches_the_explicit_form() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let gguf = dir.path().join("Coder-3B.gguf");
        std::fs::write(&gguf, b"")?;

        let mut short = WispConfig::baseline();
        let state = LoadedLuaState {
            config: serde_json::from_value(serde_json::json!({
                "machine": { "preset": "eco", "reserve_cores": 2, "max_ram_pct": 50, "max_ctx": 8192 },
                "backends": { "laptop": { "dirs": [dir.path().display().to_string()] } },
                "models": { "3b": { "ctx": 4096 } }
            }))?,
            ..Default::default()
        };
        apply_lua_state(&mut short, &state)?;

        let mut explicit = WispConfig::baseline();
        let state = LoadedLuaState {
            config: serde_json::from_value(serde_json::json!({
                "machine": { "preset": "eco", "reserve_cores": 2, "max_ram_pct": 50 },
                "backends": { "laptop": { "kind": "llama_cpp" } },
                "models": { "coder-3b": { "file": gguf.display().to_string(), "ctx": 4096 } },
                "roles": { "main": "coder-3b" }
            }))?,
            modes: BTreeMap::from([(
                "eco".to_string(),
                LuaModeSpec {
                    max_ctx_cap: Some(8192),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        };
        apply_lua_state(&mut explicit, &state)?;

        assert_eq!(short.backend, explicit.backend);
        assert_eq!(short.role_keys.main, explicit.role_keys.main);
        assert_eq!(short.profile, MachineProfile::Eco);
        assert_eq!(short.resources.os_reserved_cores, Some(2));
        assert_eq!(short.resources.max_ram_pct, Some(50));
        assert_eq!(
            short.modes.get("eco").and_then(|m| m.max_ctx_cap),
            Some(8192)
        );
        Ok(())
    }

    #[test]
    fn values_that_would_do_nothing_are_errors() -> Result<(), Box<dyn std::error::Error>> {
        for (config, want) in [
            (
                serde_json::json!({ "machine": "daly_driver" }),
                "machine preset `daly_driver` does not exist",
            ),
            (
                serde_json::json!({ "machine": { "preset": "desktop", "max_ctx": 4096 } }),
                "machine preset `desktop` does not exist",
            ),
            (
                serde_json::json!({ "machine": { "keep_free_ram_mib": 100 } }),
                "must be at least 256",
            ),
            (
                serde_json::json!({ "machine": { "max_ram_pct": 99 } }),
                "must be between 10 and 95",
            ),
            (
                serde_json::json!({ "agent": { "max_steps": 100 } }),
                "agent.max_steps = 100: must be between",
            ),
            (
                serde_json::json!({ "tools": { "command_timeout_secs": 0 } }),
                "tools.command_timeout_secs",
            ),
            (
                serde_json::json!({ "tools": { "disabled": ["run_comand"] } }),
                "tools.disabled: no tool `run_comand`",
            ),
            (
                serde_json::json!({ "ide": { "adapter": "nvim" } }),
                "ide.adapter: unknown `nvim`",
            ),
            (
                serde_json::json!({ "sandbox": { "capabilities": ["read"] } }),
                "sandbox.capabilities: unknown `read`",
            ),
        ] {
            let mut cfg = WispConfig::baseline();
            let state = LoadedLuaState {
                config: serde_json::from_value(config.clone())?,
                ..Default::default()
            };
            let err = match apply_lua_state(&mut cfg, &state) {
                Ok(()) => return Err(format!("accepted: {config}").into()),
                Err(e) => e.to_string(),
            };
            assert!(err.contains(want), "{config}: {err}");
        }
        let state = LoadedLuaState {
            modes: BTreeMap::from([(
                "x".to_string(),
                LuaModeSpec {
                    concurrency_gate: Some("allow".to_string()),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        };
        let err = apply_lua_state(&mut WispConfig::baseline(), &state)
            .err()
            .ok_or("accepted a bad gate")?;
        assert!(
            err.to_string()
                .contains("concurrency_gate: unknown `allow`")
        );
        Ok(())
    }
}
