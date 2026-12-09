//! Translates declarative streamlined Lua `wisp.setup(...)` and `register_*` specs into [`WispConfig`].

use std::path::Path;

use std::collections::BTreeMap;
use wisp_lua::runtime::{LoadedLuaState, default_worker_capabilities};

use wisp_lua::{
    Capability, CapabilitySet, LuaAgentOverrides, LuaConfigOverrides, LuaResourcesOverrides,
    LuaRoleSpec, LuaRuntimeConfig,
};

use crate::config::parsers::{apply_profile_or_mode, parse_concurrency_gate_strict};
use crate::config::{
    ModeSpec, SamplingOverride, WispConfig, default_lua_init_path, default_trust_path,
};
use crate::error::CoreError;
use crate::lua_bridge::roles::resolve_roles;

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
        let caps: Vec<Capability> = list.iter().filter_map(|s| parse_capability(s)).collect();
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

fn parse_capability(raw: &str) -> Option<Capability> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fs_read" | "read" => Some(Capability::FsRead),
        "fs_write" | "write" => Some(Capability::FsWrite),
        "shell" => Some(Capability::Shell),
        "net" => Some(Capability::Net),
        "ide_rpc" | "ide" => Some(Capability::IdeRpc),
        "infer" => Some(Capability::Infer),
        _ => None,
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
        let key = name.to_ascii_lowercase();
        let next_mode = ModeSpec {
            description: spec.description.clone(),
            os_reserved_cores: spec.os_reserved_cores,
            min_avail_ram_mib: spec.min_avail_ram_mib,
            max_ram_pct: spec.max_ram_pct,
            max_threads: spec.max_threads,
            max_ctx_cap: spec.max_ctx_cap,
            nice_level: spec.nice_level,
            daemon_worker_threads: spec.daemon_worker_threads,
            concurrency_gate: spec
                .concurrency_gate
                .as_deref()
                .and_then(parse_concurrency_gate_strict),
        };
        next.modes.insert(key, next_mode);
    }
    apply_overrides(&mut next, &state.config, &state.roles)?;
    *cfg = next;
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
    if let Some(ref prof) = over.profile {
        apply_profile_or_mode(cfg, prof);
    }
    resolve_roles(cfg, over, registered_roles)?;
    if let Some(ref r) = over.resources {
        apply_resources_overrides(cfg, r);
    }
    if let Some(ref a) = over.agent {
        apply_agent_overrides(cfg, a);
    }
    if let Some(ref tools) = over.tools {
        apply_tools_overrides(cfg, tools);
    }
    if let Some(ref v) = over.verify {
        apply_verify_overrides(cfg, v);
    }
    if let Some(ref ide) = over.ide {
        apply_ide_overrides(cfg, ide);
    }
    if let Some(ref pr) = over.prompt {
        apply_prompt_overrides(cfg, pr);
    }
    if let Some(ref samp) = over.sampling {
        if let Some(ref off) = samp.off {
            apply_sampling_override(&mut cfg.sampling.off, off);
        }
        if let Some(ref low) = samp.low {
            apply_sampling_override(&mut cfg.sampling.low, low);
        }
        if let Some(ref high) = samp.high {
            apply_sampling_override(&mut cfg.sampling.high, high);
        }
    }
    if let Some(ref sb) = over.sandbox {
        apply_sandbox_overrides(cfg, sb);
    }
    Ok(())
}

fn apply_resources_overrides(cfg: &mut WispConfig, r: &LuaResourcesOverrides) {
    if let Some(cores) = r.os_reserved_cores {
        cfg.resources.os_reserved_cores = Some(cores);
    }
    if let Some(min_ram) = r.min_avail_ram_mib
        && min_ram >= 256
    {
        cfg.resources.min_avail_ram_mib = Some(min_ram);
    }
    if let Some(pct) = r.max_ram_pct {
        cfg.resources.max_ram_pct = Some(pct.clamp(10, 95));
    }
    if let Some(swap) = r.max_swap_used_mib {
        cfg.resources.max_swap_used_mib = swap;
    }
    if let Some(ref cpus) = r.harness_cpus
        && !cpus.is_empty()
    {
        cfg.resources.harness_cpus = Some(cpus.clone());
    }
}

fn apply_agent_overrides(cfg: &mut WispConfig, a: &LuaAgentOverrides) {
    if let Some(ms) = a.max_steps
        && ms > 0
    {
        cfg.agent.max_steps = ms;
    }
    if let Some(aa) = a.auto_approve {
        cfg.agent.auto_approve = aa;
    }
    if let Some(tok) = a.compaction_trigger_tokens {
        cfg.agent.compaction_trigger_tokens = Some(tok);
    }
    if let Some(ref h) = a.default_harness {
        cfg.agent.default_harness = Some(h.clone());
    }
}

fn apply_tools_overrides(cfg: &mut WispConfig, tools: &wisp_lua::LuaToolsOverrides) {
    if let Some(m) = tools.max_tools {
        cfg.tools.max_tools = Some(m);
    }
    if let Some(ref en) = tools.enabled {
        cfg.tools.enabled = Some(en.clone());
    }
    if !tools.disabled.is_empty() {
        cfg.tools.disabled = tools.disabled.clone();
    }
    if let Some(secs) = tools.command_timeout_secs
        && secs > 0
    {
        cfg.tools.command_timeout_secs = secs;
    }
    if let Some(ref ignore) = tools.find_ignore {
        cfg.tools.find_ignore = ignore.clone();
    }
    if let Some(ctx) = tools.git_diff_context {
        cfg.tools.git_diff_context = ctx.min(20);
    }
}

fn apply_verify_overrides(cfg: &mut WispConfig, v: &wisp_lua::LuaVerifyOverrides) {
    if let Some(av) = v.auto_verify {
        cfg.verify.auto_verify = av;
    }
    if let Some(lsp) = v.lsp_diagnostics {
        cfg.verify.lsp_diagnostics = lsp;
    }
    if let Some(ref cmd) = v.command {
        cfg.verify.command = Some(cmd.clone());
    }
    if let Some(secs) = v.timeout_secs
        && secs > 0
    {
        cfg.verify.timeout_secs = secs;
    }
}

fn apply_ide_overrides(cfg: &mut WispConfig, ide: &wisp_lua::LuaIdeOverrides) {
    if let Some(ref adapter) = ide.adapter {
        cfg.ide.adapter = adapter.to_ascii_lowercase();
    }
    if let Some(ref sock) = ide.socket {
        cfg.ide.socket = Some(sock.clone());
    }
    if let Some(md) = ide.max_diagnostics
        && md > 0
    {
        cfg.ide.max_diagnostics = md;
    }
    if let Some(ia) = ide.interactive_approval {
        cfg.ide.interactive_approval = ia;
    }
}

fn apply_sandbox_overrides(cfg: &mut WispConfig, sb: &wisp_lua::LuaSandboxOverrides) {
    if let Some(ref caps) = sb.capabilities {
        cfg.sandbox.capabilities = Some(caps.clone());
    }
    if let Some(mi) = sb.max_instructions_per_hook
        && mi > 0
    {
        cfg.sandbox.max_instructions_per_hook = mi;
    }
    if let Some(mk) = sb.max_memory_kib
        && mk > 0
    {
        cfg.sandbox.max_memory_kib = mk;
    }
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
    for (k, v) in &pr.chat_template_kwargs {
        cfg.prompt.chat_template_kwargs.insert(k.clone(), v.clone());
    }
    if let Some(ref stop) = pr.stop {
        cfg.prompt.stop = stop.clone();
    }
}

fn apply_sampling_override(dst: &mut SamplingOverride, src: &wisp_lua::LuaSamplingOverrides) {
    if let Some(v) = src.temperature {
        dst.temperature = Some(v);
    }
    if let Some(v) = src.top_p {
        dst.top_p = Some(v);
    }
    if let Some(v) = src.top_k {
        dst.top_k = Some(v);
    }
    if let Some(v) = src.min_p {
        dst.min_p = Some(v);
    }
    if let Some(v) = src.presence_penalty {
        dst.presence_penalty = Some(v);
    }
    if let Some(v) = src.repeat_penalty {
        dst.repeat_penalty = Some(v);
    }
    if let Some(v) = src.max_tokens {
        dst.max_tokens = Some(v);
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
            "profile": "pure_ai",
            "backends": { "openai": { "kind": "openai", "url": "https://api.openai.com/v1",
                                      "api_key_env": "OPENAI_API_KEY" } },
            "models": { "gpt": { "name": "gpt-4o-mini" } },
            "roles": { "main": "gpt" },
            "resources": { "max_ram_pct": 85, "min_avail_ram_mib": 2048, "os_reserved_cores": 2 }
        }))?;
        config.agent = Some(LuaAgentOverrides {
            max_steps: Some(24),
            auto_approve: Some(true),
            compaction_trigger_tokens: Some(4096),
            default_harness: Some("custom".to_string()),
        });
        config.prompt = Some(LuaPromptOverrides {
            system: Some("Be concise.".to_string()),
            ..Default::default()
        });
        let state = LoadedLuaState {
            config,
            modes: BTreeMap::from([(
                "pure_ai".to_string(),
                LuaModeSpec {
                    description: Some("Dedicated workstation".to_string()),
                    max_ram_pct: Some(88),
                    concurrency_gate: Some("allow".to_string()),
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
        assert_eq!(cfg.agent.max_steps, 24);
        assert_eq!(cfg.prompt.system.as_deref(), Some("Be concise."));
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
                "profile": "eco",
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
}
