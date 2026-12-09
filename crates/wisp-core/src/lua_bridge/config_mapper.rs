//! Translates declarative streamlined Lua `wisp.setup(...)` and `register_*` specs into [`WispConfig`].

use std::path::Path;

use wisp_lua::runtime::{LoadedLuaState, default_worker_capabilities};
use wisp_lua::{
    Capability, CapabilitySet, LlamaOverrides, LuaAgentOverrides, LuaBackendConfig,
    LuaConfigOverrides, LuaModelsOverrides, LuaResourcesOverrides, LuaRoleSpec, LuaRuntimeConfig,
};
use wisp_proto::ChildLifelinePolicy;

use crate::config::parsers::{
    apply_profile_or_mode, normalize_http_url, parse_backend_kind, parse_child_lifeline,
    parse_concurrency_gate_strict, parse_model_tier, parse_orchestration_mode,
    parse_reasoning_effort, parse_subagent_mode, parse_warmup_mode,
};
use crate::config::{
    BackendConfig, LlamaServerConfig, ModeSpec, RoleConfig, SamplingOverride, WispConfig,
    default_lua_init_path, default_trust_path,
};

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
pub fn apply_lua_state(cfg: &mut WispConfig, state: &LoadedLuaState) {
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
        cfg.modes.insert(key, next_mode);
    }
    apply_lua_overrides(cfg, &state.config);
    for (name, spec) in &state.roles {
        cfg.orchestrator
            .roles
            .insert(name.clone(), role_from_lua_spec(spec));
    }
}

/// Apply streamlined `wisp.setup({...})` overrides loaded from Lua onto [`WispConfig`].
pub fn apply_lua_overrides(cfg: &mut WispConfig, over: &LuaConfigOverrides) {
    if let Some(ref prof) = over.profile {
        apply_profile_or_mode(cfg, prof);
    }
    if let Some(ref b) = over.backend {
        apply_backend_overrides(&mut cfg.backend, b);
    }
    if let Some(ref fb) = over.fast_backend {
        let dst = cfg
            .fast_backend
            .get_or_insert_with(BackendConfig::fast_default);
        apply_backend_overrides(dst, fb);
    }
    if let Some(ref m) = over.models {
        apply_models_overrides(cfg, m);
    }
    if let Some(ref r) = over.resources {
        apply_resources_overrides(cfg, r);
    }
    if let Some(ref a) = over.agent {
        apply_agent_overrides(cfg, a);
    }
    if let Some(ref orch) = over.orchestrator {
        apply_orchestrator_overrides(cfg, orch);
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
}

fn apply_backend_overrides(dst: &mut BackendConfig, src: &LuaBackendConfig) {
    if let Some(ref k) = src.kind {
        dst.kind = parse_backend_kind(k);
    }
    if let Some(ref u) = src.url {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            dst.url = Some(normalize_http_url(trimmed));
        }
    }
    if let Some(ref m) = src.model {
        let trimmed = m.trim();
        if !trimmed.is_empty() {
            dst.model = Some(trimmed.to_string());
        }
    }
    if let Some(ref key) = src.api_key {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            dst.api_key = Some(trimmed.to_string());
        }
    }
    if let Some(ref key_env) = src.api_key_env {
        let trimmed = key_env.trim();
        if !trimmed.is_empty() {
            dst.api_key_env = Some(trimmed.to_string());
        }
    }
    for (k, v) in &src.headers {
        dst.headers.insert(k.clone(), v.clone());
    }
    if let Some(ref paths) = src.paths {
        if let Some(ref chat) = paths.chat {
            dst.paths.chat = Some(chat.trim().to_string());
        }
        if let Some(ref models) = paths.models {
            dst.paths.models = Some(models.trim().to_string());
        }
        if let Some(ref health) = paths.health {
            dst.paths.health = Some(health.trim().to_string());
        }
    }
    if let Some(ref caps) = src.capabilities {
        if let Some(st) = caps.supports_tools {
            dst.capabilities.supports_tools = st;
        }
        if let Some(lf) = caps.send_llama_fields {
            dst.capabilities.send_llama_fields = Some(lf);
        }
        if let Some(re) = caps.send_reasoning_effort {
            dst.capabilities.send_reasoning_effort = Some(re);
        }
    }
    if let Some(ref llama) = src.llama {
        apply_llama_overrides(&mut dst.llama, llama);
    }
    if let Some(ref exec) = src.exec {
        apply_backend_exec_overrides(&mut dst.exec, exec);
    }
}

fn apply_models_overrides(cfg: &mut WispConfig, m: &LuaModelsOverrides) {
    if let Some(ref dt) = m.default_tier {
        cfg.models.default_tier = parse_model_tier(dt);
    }
    if let Some(ref t) = m.think {
        cfg.models.think = Some(t.clone());
    }
    if let Some(ref f) = m.fast {
        cfg.models.fast = Some(f.clone());
    }
    if let Some(t) = m.threads
        && t > 0
    {
        cfg.models.threads = Some(t);
    }
    if let Some(c) = m.num_ctx
        && c >= 256
    {
        cfg.models.num_ctx = Some(c);
    }
    if let Some(ref w) = m.warmup {
        cfg.models.warmup = parse_warmup_mode(w);
    }
    if let Some(slot) = m.primary_slot
        && slot >= 0
    {
        cfg.models.primary_slot = slot;
    }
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
    if let Some(ref mode) = r.subagent_mode {
        cfg.resources.subagent_mode = parse_subagent_mode(mode);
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

fn apply_orchestrator_overrides(cfg: &mut WispConfig, orch: &wisp_lua::LuaOrchestratorOverrides) {
    if let Some(ref m) = orch.mode {
        cfg.orchestrator.mode = parse_orchestration_mode(m);
    }
    if let Some(ref life) = orch.child_lifeline {
        cfg.orchestrator.child_lifeline = parse_child_lifeline(life, orch.idle_ttl_secs);
    } else if let Some(ttl) = orch.idle_ttl_secs
        && matches!(
            cfg.orchestrator.child_lifeline,
            ChildLifelinePolicy::IdleTtl { .. }
        )
    {
        cfg.orchestrator.child_lifeline = ChildLifelinePolicy::IdleTtl { secs: ttl.max(1) };
    }
    if let Some(slot) = orch.child_slot
        && slot >= 0
    {
        cfg.orchestrator.child_slot = slot;
    }
    if let Some(sp) = orch.spawn_child_server {
        cfg.orchestrator.spawn_child_server = sp;
    }
    for (name, spec) in &orch.roles {
        cfg.orchestrator
            .roles
            .insert(name.clone(), role_from_lua_spec(spec));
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

fn apply_backend_exec_overrides(
    dst: &mut crate::config::BackendExecConfig,
    be: &wisp_lua::LuaBackendExecOverrides,
) {
    if let Some(ref cmd) = be.cmd
        && !cmd.trim().is_empty()
    {
        dst.cmd = Some(cmd.trim().to_string());
    }
    if let Some(ref args) = be.args {
        dst.args = args.clone();
    }
    for (k, v) in &be.env {
        dst.env.insert(k.clone(), v.clone());
    }
    if let Some(ref cwd) = be.cwd
        && !cwd.trim().is_empty()
    {
        dst.cwd = Some(cwd.trim().to_string());
    }
    if let Some(secs) = be.ready_timeout_secs
        && secs > 0
    {
        dst.ready_timeout_secs = secs;
    }
    if let Some(auto) = be.auto_start {
        dst.auto_start = auto;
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

fn role_from_lua_spec(spec: &LuaRoleSpec) -> RoleConfig {
    RoleConfig {
        model: spec.model.clone(),
        tier: spec.tier.as_deref().map(parse_model_tier),
        threads: spec.threads,
        num_ctx: spec.num_ctx,
        lifeline: spec
            .lifeline
            .as_deref()
            .map(|raw| parse_child_lifeline(raw, spec.idle_ttl_secs)),
        system_prompt: spec.system_prompt.clone(),
        reasoning_effort: spec.reasoning_effort.as_deref().map(parse_reasoning_effort),
        max_tokens: spec.max_tokens,
        temperature: spec.temperature,
    }
}

fn apply_llama_overrides(dst: &mut LlamaServerConfig, src: &LlamaOverrides) {
    if let Some(ref v) = src.bin {
        dst.bin = v.clone();
    }
    if let Some(ref v) = src.model {
        dst.model = Some(v.clone());
    }
    if let Some(ref v) = src.host {
        dst.host = v.clone();
    }
    if let Some(v) = src.port {
        dst.port = v;
        if src.host.is_none() && (dst.host.starts_with('/') || dst.host.starts_with("unix://")) {
            dst.host = "127.0.0.1".to_string();
        }
    }
    if let Some(v) = src.ctx_size {
        dst.ctx_size = Some(v);
    }
    if let Some(v) = src.threads {
        dst.threads = Some(v);
    }
    if let Some(v) = src.parallel {
        dst.parallel = v;
    }
    if let Some(v) = src.flash_attn {
        dst.flash_attn = v;
    }
    if let Some(ref v) = src.cache_type_k {
        dst.cache_type_k = Some(v.clone());
    }
    if let Some(ref v) = src.cache_type_v {
        dst.cache_type_v = Some(v.clone());
    }
    if let Some(v) = src.batch_size {
        dst.batch_size = Some(v);
    }
    if let Some(v) = src.ubatch_size {
        dst.ubatch_size = Some(v);
    }
    if let Some(v) = src.lazy_mode {
        dst.lazy_mode = v;
    }
    if !src.extra_args.is_empty() {
        dst.extra_args = src.extra_args.clone();
    }
    if let Some(v) = src.auto_start {
        dst.auto_start = v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wisp_lua::runtime::LoadedLuaState;
    use wisp_lua::{
        LuaAgentOverrides, LuaBackendConfig, LuaConfigOverrides, LuaModeSpec, LuaModelsOverrides,
        LuaPromptOverrides, LuaResourcesOverrides,
    };
    use wisp_proto::{BackendKind, MachineProfile, ModelTier, WarmupMode};

    #[test]
    fn apply_lua_state_maps_streamlined_nested_sections_and_modes() {
        let mut cfg = WispConfig::default();
        let state = LoadedLuaState {
            config: LuaConfigOverrides {
                profile: Some("pure_ai".to_string()),
                backend: Some(LuaBackendConfig {
                    kind: Some("openai".to_string()),
                    url: Some("https://api.openai.com/v1".to_string()),
                    model: Some("gpt-4o-mini".to_string()),
                    api_key_env: Some("OPENAI_API_KEY".to_string()),
                    ..Default::default()
                }),
                fast_backend: Some(LuaBackendConfig {
                    kind: Some("ollama".to_string()),
                    url: Some("http://127.0.0.1:11434".to_string()),
                    model: Some("qwen3:4b".to_string()),
                    ..Default::default()
                }),
                models: Some(LuaModelsOverrides {
                    default_tier: Some("think".to_string()),
                    think: Some("gpt-4o".to_string()),
                    fast: Some("qwen3:4b".to_string()),
                    threads: Some(8),
                    num_ctx: Some(16384),
                    warmup: Some("off".to_string()),
                    ..Default::default()
                }),
                resources: Some(LuaResourcesOverrides {
                    max_ram_pct: Some(85),
                    min_avail_ram_mib: Some(2048),
                    max_swap_used_mib: Some(256),
                    os_reserved_cores: Some(2),
                    harness_cpus: Some(vec![0, 1]),
                    subagent_mode: Some("auto".to_string()),
                }),
                agent: Some(LuaAgentOverrides {
                    max_steps: Some(24),
                    auto_approve: Some(true),
                    compaction_trigger_tokens: Some(4096),
                    default_harness: Some("custom".to_string()),
                }),
                prompt: Some(LuaPromptOverrides {
                    system: Some("Be concise.".to_string()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            modes: std::collections::BTreeMap::from([(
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

        apply_lua_state(&mut cfg, &state);
        assert_eq!(cfg.profile, MachineProfile::PureAi);
        assert_eq!(cfg.backend.kind, BackendKind::OpenAi);
        assert_eq!(cfg.backend.effective_url(), "https://api.openai.com/v1");
        assert_eq!(cfg.backend.api_key_env.as_deref(), Some("OPENAI_API_KEY"));
        assert_eq!(
            cfg.fast_backend.as_ref().map(|b| b.kind),
            Some(BackendKind::Ollama)
        );
        assert_eq!(cfg.models.think.as_deref(), Some("gpt-4o"));
        assert_eq!(cfg.models.fast.as_deref(), Some("qwen3:4b"));
        assert_eq!(cfg.models.default_tier, ModelTier::Think);
        assert_eq!(cfg.models.threads, Some(8));
        assert_eq!(cfg.models.num_ctx, Some(16384));
        assert_eq!(cfg.models.warmup, WarmupMode::Off);
        assert_eq!(cfg.resources.max_ram_pct, Some(85));
        assert_eq!(cfg.resources.min_avail_ram_mib, Some(2048));
        assert_eq!(cfg.resources.os_reserved_cores, Some(2));
        assert_eq!(cfg.agent.max_steps, 24);
        assert!(cfg.agent.auto_approve);
        assert_eq!(cfg.agent.compaction_trigger_tokens, Some(4096));
        assert_eq!(cfg.agent.default_harness.as_deref(), Some("custom"));
        assert_eq!(cfg.prompt.system.as_deref(), Some("Be concise."));
        let mode = cfg.resolved_active_mode_spec(8, 8, 32768, 16384);
        assert_eq!(mode.description.as_deref(), Some("Dedicated workstation"));
        assert_eq!(mode.max_ram_pct, Some(85));
        assert!(mode.concurrency_gate.is_some());
    }
}
