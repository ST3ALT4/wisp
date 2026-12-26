//! Translates declarative streamlined Lua `wisp.setup(...)` and `register_*` specs into [`WispConfig`].

use std::path::Path;

use wisp_lua::runtime::{LoadedLuaState, default_worker_capabilities};

use wisp_lua::{
    Capability, CapabilitySet, LuaAgentOverrides, LuaConfigOverrides, LuaMachine, LuaModeSpec,
    LuaRuntimeConfig,
};

use crate::config::parsers::apply_profile_or_mode;
use crate::config::{
    ContinueWith, MIN_FREE_RAM_MIB, ModeSpec, SandboxMode, WispConfig, default_lua_init_path,
    default_trust_path,
};
use crate::error::CoreError;
use crate::lua_bridge::limits::{at_least, in_range};
use crate::lua_bridge::roles::resolve_roles;
use crate::lua_bridge::simple::desugar;
use crate::tools::{MAX_COMMAND_TIMEOUT_SECS, tool_schemas_filtered};

/// Build a [`LuaRuntimeConfig`] from [`WispConfig`] and an optional `cwd`.
#[must_use]
pub fn build_lua_runtime_config(config: &WispConfig, cwd: Option<&Path>) -> LuaRuntimeConfig {
    // Passed even when missing: the folder may hold only plugins, or get an init.lua later.
    let named = config.sandbox.init_path.clone();
    let user_init_optional = named.is_none();
    let user_init_path = Some(named.unwrap_or_else(default_lua_init_path));
    let workspace_init_path = cwd.map(|dir| dir.join(".wisp").join("init.lua"));

    let capabilities = match config.sandbox.capabilities.as_deref() {
        // `apply_lua_state` refuses a config with an unknown name.
        Some(list) => {
            CapabilitySet::from_iter_caps(list.iter().filter_map(|s| Capability::from_name(s)))
        }
        None => default_worker_capabilities(),
    };

    LuaRuntimeConfig {
        user_init_path,
        user_init_optional,
        workspace_init_path,
        trust_path: Some(default_trust_path()),
        max_instructions_per_hook: config.sandbox.max_instructions_per_hook,
        max_memory_kib: config.sandbox.max_memory_kib,
        capabilities,
    }
}

/// Apply full loaded Lua state (`setup` config + `register_mode`) onto [`WispConfig`].
///
/// All-or-nothing: on error `cfg` is left unchanged.
///
/// # Errors
/// Returns [`CoreError::Config`] when `backends` / `models` / `roles` are inconsistent, or when
/// `machine` names a mode that Lua does not register.
pub fn apply_lua_state(cfg: &mut WispConfig, state: &LoadedLuaState) -> Result<(), CoreError> {
    let mut next = cfg.clone();
    for (name, spec) in &state.modes {
        next.modes
            .insert(name.to_ascii_lowercase(), mode_from_spec(name, spec)?);
    }
    apply_overrides(&mut next, &state.config)?;
    next.validate_mode()?;
    let lua_tools: Vec<&str> = state.tools.iter().map(|t| t.name.as_str()).collect();
    check_tool_names("tools.enabled", next.tools.enabled.as_deref(), &lua_tools)?;
    check_tool_names("tools.disabled", Some(&next.tools.disabled), &lua_tools)?;
    for warning in &state.warnings {
        tracing::warn!("{warning}");
    }
    next.lua_warnings.clone_from(&state.warnings);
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
        reserve_cores: spec.reserve_cores,
        keep_free_ram_mib: at_least(
            &field("keep_free_ram_mib"),
            spec.keep_free_ram_mib,
            MIN_FREE_RAM_MIB,
        )?,
        max_ram_pct: in_range(&field("max_ram_pct"), spec.max_ram_pct, 10, 95)?,
        max_threads: at_least(&field("max_threads"), spec.max_threads, 1)?,
        max_ctx: at_least(&field("max_ctx"), spec.max_ctx, 256)?,
        min_ctx: at_least(&field("min_ctx"), spec.min_ctx, 256)?,
        prefill_e_cores: spec.prefill_e_cores,
        nice_level: in_range(&field("nice_level"), spec.nice_level, -20, 19)?,
        daemon_worker_threads: in_range(
            &field("daemon_worker_threads"),
            spec.daemon_worker_threads,
            1,
            4,
        )?,
        build_jobs: at_least(&field("build_jobs"), spec.build_jobs, 1)?,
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

/// Granted capabilities may come from Lua or from `WISP_*` variables; check once both are in.
fn check_names(cfg: &WispConfig) -> Result<(), CoreError> {
    if !cfg.env_errors.is_empty() {
        return Err(cfg_err(cfg.env_errors.join("; ")));
    }
    for cap in cfg.sandbox.capabilities.iter().flatten() {
        if Capability::from_name(cap).is_none() {
            return Err(cfg_err(format!(
                "lua.capabilities: unknown `{cap}` (use fs_read, fs_write, shell, net, ide_rpc, infer)"
            )));
        }
    }
    Ok(())
}

fn apply_overrides(cfg: &mut WispConfig, over: &LuaConfigOverrides) -> Result<(), CoreError> {
    let over = &desugar(over)?;
    if let Some(ref machine) = over.machine {
        apply_machine(cfg, machine)?;
    }
    resolve_roles(cfg, over)?;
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
    if let Some(ref limits) = over.lua {
        apply_script_limits(cfg, limits)?;
    }
    check_names(cfg)
}

/// Lower `machine` onto the chosen mode name and resource overrides.
fn apply_machine(cfg: &mut WispConfig, machine: &LuaMachine) -> Result<(), CoreError> {
    if let Some(preset) = machine.preset() {
        apply_profile_or_mode(cfg, preset);
    }
    let LuaMachine::Table(m) = machine else {
        return Ok(());
    };
    let res = &mut cfg.resources;
    if let Some(cores) = m.reserve_cores {
        res.reserve_cores = Some(cores);
    }
    if let Some(ram) = at_least(
        "machine.keep_free_ram_mib",
        m.keep_free_ram_mib,
        MIN_FREE_RAM_MIB,
    )? {
        res.keep_free_ram_mib = Some(ram);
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
    // Caps on top of the mode, kept out of `modes` so they never make an undefined mode look defined.
    if let Some(n) = at_least("machine.max_threads", m.max_threads, 1)? {
        res.max_threads = Some(n);
    }
    if let Some(n) = at_least("machine.max_ctx", m.max_ctx, 256)? {
        res.max_ctx = Some(n);
    }
    Ok(())
}

fn apply_agent_overrides(cfg: &mut WispConfig, a: &LuaAgentOverrides) -> Result<(), CoreError> {
    if let Some(ms) = at_least("agent.max_steps", a.max_steps, 1)? {
        cfg.agent.max_steps = Some(ms);
    }
    if let Some(aa) = a.auto_approve {
        cfg.agent.auto_approve = aa;
    }
    if let Some(stop) = a.stop_repeats {
        cfg.agent.stop_repeats = stop;
    }
    if let Some(ref c) = a.compaction {
        if let Some(tok) = at_least("agent.compaction.trigger_tokens", c.trigger_tokens, 512)? {
            cfg.agent.compaction_trigger_tokens = Some(tok);
        }
        if let Some(pct) = in_range("agent.compaction.trigger_pct", c.trigger_pct, 10, 95)? {
            cfg.agent.compaction_trigger_pct = pct;
        }
        if let Some(ref role) = c.summarizer {
            let role = role.trim();
            cfg.agent.compaction_summarizer = (!role.is_empty()).then(|| role.to_string());
        }
        if let Some(secs) = in_range("agent.compaction.timeout_secs", c.timeout_secs, 5, 900)? {
            cfg.agent.compaction_timeout_secs = secs;
        }
        if let Some(n) = at_least("agent.compaction.keep_recent", c.keep_recent, 1)? {
            cfg.agent.compaction_keep_recent = n;
        }
        if let Some(on_main) = c.summarizer_on_main {
            cfg.agent.compaction_summarizer_on_main = on_main;
        }
        if let Some(ref text) = c.system_prompt {
            cfg.agent.compaction_system_prompt = Some(text.clone());
        }
    }
    if let Some(ref raw) = a.continue_with {
        cfg.agent.continue_with = match raw.trim() {
            "answers" => ContinueWith::Answers,
            "full" => ContinueWith::Full,
            other => {
                return Err(cfg_err(format!(
                    "agent.continue_with: unknown `{other}` (use \"answers\" or \"full\")"
                )));
            }
        };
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
    // An empty list counts: a project may turn on what the user's own config turns off.
    if let Some(ref off) = tools.disabled {
        cfg.tools.disabled = off.clone();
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
    if let Some(ref output) = tools.output {
        let limits = &mut cfg.tools.output;
        if let Some(pct) = in_range("tools.output.max_pct", output.max_pct, 1.0, 50.0)? {
            limits.max_pct = pct;
        }
        if let Some(kib) = in_range("tools.output.max_kib", output.max_kib, 2, 1024)? {
            limits.max_kib = kib;
        }
        if let Some(kib) = in_range("tools.output.read_max_kib", output.read_max_kib, 2, 1024)? {
            limits.read_max_kib = kib;
        }
    }
    if let Some(allow) = tools.allow_outside_workspace {
        cfg.tools.allow_outside_workspace = allow;
    }
    if let Some(ref keep) = tools.keep_env {
        cfg.tools.shell.keep_env = keep.clone();
    }
    if let Some(ref sandbox) = tools.sandbox {
        apply_command_sandbox(cfg, sandbox)?;
    }
    if let Some(ref allow) = tools.allow_commands {
        cfg.tools.allow_commands = allow.clone();
    }
    if let Some(ref deny) = tools.deny_commands {
        cfg.tools.deny_commands = deny.clone();
    }
    Ok(())
}

fn apply_command_sandbox(
    cfg: &mut WispConfig,
    sandbox: &wisp_lua::LuaCommandSandbox,
) -> Result<(), CoreError> {
    let shell = &mut cfg.tools.shell;
    if let Some(ref mode) = sandbox.mode {
        shell.sandbox = match mode.as_str() {
            "auto" => SandboxMode::Auto,
            "required" => SandboxMode::Required,
            "off" => SandboxMode::Off,
            other => {
                return Err(cfg_err(format!(
                    "tools.sandbox.mode: unknown `{other}` (use \"auto\", \"required\" or \"off\")"
                )));
            }
        };
    }
    if let Some(network) = sandbox.network {
        shell.sandbox_network = network;
    }
    for (name, from, to) in [
        ("write", &sandbox.write, &mut shell.sandbox_write),
        ("hide", &sandbox.hide, &mut shell.sandbox_hide),
    ] {
        let Some(paths) = from else { continue };
        if let Some(bad) = paths
            .iter()
            .find(|p| !p.starts_with('/') && *p != "~" && !p.starts_with("~/"))
        {
            return Err(cfg_err(format!(
                "tools.sandbox.{name}: `{bad}` must be an absolute path or start with `~/`"
            )));
        }
        to.clone_from(paths);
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
    if let Some(enabled) = ide.enabled {
        cfg.ide.enabled = enabled;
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

fn apply_script_limits(
    cfg: &mut WispConfig,
    limits: &wisp_lua::LuaScriptLimits,
) -> Result<(), CoreError> {
    if let Some(ref caps) = limits.capabilities {
        cfg.sandbox.capabilities = Some(caps.clone());
    }
    if let Some(mi) = at_least(
        "lua.max_instructions_per_hook",
        limits.max_instructions_per_hook,
        1,
    )? {
        cfg.sandbox.max_instructions_per_hook = mi;
    }
    if let Some(mk) = at_least("lua.max_memory_kib", limits.max_memory_kib, 1)? {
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
    use std::collections::BTreeMap;

    use super::*;
    use wisp_lua::runtime::LoadedLuaState;
    use wisp_lua::{LuaAgentOverrides, LuaConfigOverrides, LuaModeSpec, LuaPromptOverrides};
    use wisp_proto::BackendKind;

    #[test]
    fn scripts_get_the_documented_capabilities_and_optional_files() {
        let mut cfg = WispConfig::baseline();
        let lua = build_lua_runtime_config(&cfg, Some(Path::new("/project")));
        assert_eq!(lua.capabilities, default_worker_capabilities());
        assert!(lua.user_init_optional);
        assert_eq!(
            lua.workspace_init_path.as_deref(),
            Some(Path::new("/project/.wisp/init.lua"))
        );
        // A path that was named must exist.
        cfg.sandbox.init_path = Some("/named/init.lua".into());
        assert!(!build_lua_runtime_config(&cfg, None).user_init_optional);
    }

    /// The shipped router example asks a model from its hook.
    #[tokio::test]
    async fn the_router_example_works_with_the_default_capabilities()
    -> Result<(), Box<dyn std::error::Error>> {
        struct Leaf;
        #[async_trait::async_trait]
        impl wisp_lua::runtime::HostSdkHandler for Leaf {
            async fn handle_sdk_call(
                &self,
                method: &str,
                _: serde_json::Value,
            ) -> Result<serde_json::Value, wisp_lua::LuaRuntimeError> {
                assert_eq!(method, "infer");
                Ok(serde_json::json!({ "text": "leaf" }))
            }
        }
        let dir = tempfile::TempDir::new()?;
        let init = dir.path().join("init.lua");
        std::fs::write(&init, include_str!("../../../../docs/examples/router.lua"))?;
        let mut cfg = WispConfig::baseline();
        cfg.sandbox.init_path = Some(init);
        let worker = wisp_lua::runtime::LuaWorker::new(build_lua_runtime_config(&cfg, None));
        worker.load_configured_scripts().await?;
        let event = serde_json::json!({ "step": 1, "prompt": "x", "roles": ["main", "fast"] });
        let route = worker
            .call_hook(wisp_lua::HookEvent::OnRoute, event, &Leaf)
            .await?;
        assert_eq!(route.ok_or("not routed")?["role"], "fast");
        Ok(())
    }

    #[test]
    fn an_empty_disabled_list_turns_tools_back_on() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        // Lua sends an empty table as `{}`.
        for (tools, want) in [
            (serde_json::json!({ "disabled": ["run_command"] }), 1),
            (serde_json::json!({}), 1),
            (serde_json::json!({ "disabled": {} }), 0),
        ] {
            let state = LoadedLuaState {
                config: serde_json::from_value(serde_json::json!({ "tools": tools }))?,
                ..LoadedLuaState::default()
            };
            apply_lua_state(&mut cfg, &state)?;
            assert_eq!(cfg.tools.disabled.len(), want, "{tools}");
        }
        Ok(())
    }

    #[test]
    fn apply_lua_state_maps_sections_modes_and_roles() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        let mut config: LuaConfigOverrides = serde_json::from_value(serde_json::json!({
            "machine": { "preset": "max", "max_ram_pct": 85, "keep_free_ram_mib": 2048,
                         "reserve_cores": 2, "harness_cpus": [0, 1] },
            "backends": { "openai": { "kind": "openai", "url": "https://api.openai.com/v1",
                                      "api_key_env": "OPENAI_API_KEY" } },
            "models": { "gpt": { "name": "gpt-4o-mini" } },
            "roles": { "main": "gpt" }
        }))?;
        config.agent = Some(LuaAgentOverrides {
            stop_repeats: Some(false),
            max_steps: Some(100),
            auto_approve: Some(true),
            compaction: Some(wisp_lua::LuaCompaction {
                trigger_tokens: Some(4096),
                trigger_pct: Some(60),
                summarizer: Some("fast".to_string()),
                timeout_secs: Some(60),
                keep_recent: Some(6),
                summarizer_on_main: Some(true),
                system_prompt: Some("NOTES ONLY".to_string()),
            }),
            continue_with: Some("full".to_string()),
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
                "max".to_string(),
                LuaModeSpec {
                    description: Some("Dedicated workstation".to_string()),
                    max_ram_pct: Some(88),
                    build_jobs: Some(1),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        };

        apply_lua_state(&mut cfg, &state)?;
        assert_eq!(cfg.mode.as_deref(), Some("max"));
        assert_eq!(cfg.backend.kind, BackendKind::OpenAi);
        assert_eq!(cfg.backend.effective_url(), "https://api.openai.com/v1");
        assert_eq!(cfg.backend.api_key_env.as_deref(), Some("OPENAI_API_KEY"));
        assert_eq!(cfg.main_model_override(), Some("gpt-4o-mini"));
        assert_eq!(cfg.resources.max_ram_pct, Some(85));
        assert_eq!(cfg.resources.harness_cpus, Some(vec![0, 1]));
        assert_eq!(cfg.agent.max_steps, Some(100));
        assert!(!cfg.agent.stop_repeats);
        assert_eq!(cfg.agent.compaction_summarizer.as_deref(), Some("fast"));
        assert_eq!(cfg.agent.compaction_timeout_secs, 60);
        assert_eq!(cfg.agent.compaction_keep_recent, 6);
        assert_eq!(cfg.agent.compaction_trigger_pct, 60);
        assert!(cfg.agent.compaction_summarizer_on_main);
        assert_eq!(
            cfg.agent.compaction_system_prompt.as_deref(),
            Some("NOTES ONLY")
        );
        assert_eq!(cfg.agent.continue_with, ContinueWith::Full);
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
        assert_eq!(cfg.mode, None);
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
            modes: BTreeMap::from([("eco".to_string(), LuaModeSpec::default())]),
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
                    max_ctx: Some(8192),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        };
        apply_lua_state(&mut explicit, &state)?;

        assert_eq!(short.backend, explicit.backend);
        assert_eq!(short.role_keys.main, explicit.role_keys.main);
        assert_eq!(short.mode.as_deref(), Some("eco"));
        assert_eq!(short.resources.reserve_cores, Some(2));
        assert_eq!(short.resources.max_ram_pct, Some(50));
        assert_eq!(
            short.resolved_active_mode_spec(8, 8, 32768, 16384).max_ctx,
            explicit
                .resolved_active_mode_spec(8, 8, 32768, 16384)
                .max_ctx,
        );
        // `machine.max_ctx` is a cap on top of the mode; it does not rewrite the registered mode.
        assert_eq!(short.modes.get("eco"), Some(&ModeSpec::default()));
        Ok(())
    }

    #[test]
    fn machine_must_name_a_mode_registered_in_lua() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        let state = LoadedLuaState {
            config: serde_json::from_value(serde_json::json!({ "machine": "max" }))?,
            modes: BTreeMap::from([("eco".to_string(), LuaModeSpec::default())]),
            ..Default::default()
        };
        let err = apply_lua_state(&mut cfg, &state)
            .err()
            .map(|e| e.to_string());
        assert!(err.is_some_and(|e| e.contains("'max' is not defined")));
        assert_eq!(cfg.mode, None);

        // No machine and no modes: the Rust fallback.
        apply_lua_state(&mut cfg, &LoadedLuaState::default())?;
        assert_eq!(cfg.active_mode_spec(), None);
        assert_eq!(cfg.effective_max_ram_pct(), 65);
        Ok(())
    }

    #[test]
    fn values_that_would_do_nothing_are_errors() -> Result<(), Box<dyn std::error::Error>> {
        for (config, want) in [
            (
                serde_json::json!({ "machine": { "keep_free_ram_mib": 100 } }),
                "must be at least 256",
            ),
            (
                serde_json::json!({ "machine": { "max_ram_pct": 99 } }),
                "must be between 10 and 95",
            ),
            (
                serde_json::json!({ "agent": { "max_steps": 0 } }),
                "agent.max_steps = 0: must be at least 1",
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
                serde_json::json!({ "lua": { "capabilities": ["read"] } }),
                "lua.capabilities: unknown `read`",
            ),
            (
                serde_json::json!({ "tools": { "sandbox": { "mode": "on" } } }),
                "tools.sandbox.mode: unknown `on`",
            ),
            (
                serde_json::json!({ "tools": { "sandbox": { "write": ["cache"] } } }),
                "tools.sandbox.write: `cache` must be an absolute path",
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
                    build_jobs: Some(0),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        };
        let err = apply_lua_state(&mut WispConfig::baseline(), &state)
            .err()
            .ok_or("accepted 0 build jobs")?;
        assert!(
            err.to_string()
                .contains("build_jobs = 0: must be at least 1")
        );
        Ok(())
    }
}
