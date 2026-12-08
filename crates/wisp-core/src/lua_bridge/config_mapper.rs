//! Translates declarative Lua `wisp.setup(...)` and `register_*` specs into [`WispConfig`].

use std::path::Path;

use wisp_lua::runtime::{LoadedLuaState, default_worker_capabilities};
use wisp_lua::{
    Capability, CapabilitySet, LlamaOverrides, LuaConfigOverrides, LuaRoleSpec, LuaRuntimeConfig,
};
use wisp_proto::ChildLifelinePolicy;

use crate::config::parsers::{
    apply_profile_or_mode, parse_backend_kind, parse_child_lifeline, parse_model_tier,
    parse_orchestration_mode, parse_reasoning_effort, parse_subagent_mode, parse_warmup_mode,
};
use crate::config::{
    LlamaServerConfig, ModeSpec, RoleConfig, SamplingOverride, WispConfig, default_lua_init_path,
    default_trust_path,
};

/// Build a [`LuaRuntimeConfig`] from [`WispConfig`], optional `cwd`, and pinned harness CPUs.
#[must_use]
pub fn build_lua_runtime_config(
    config: &WispConfig,
    cwd: Option<&Path>,
    harness_cpus: &[usize],
    allow_all_tools: bool,
) -> LuaRuntimeConfig {
    let user_init_path = config.lua_init_path.clone().or_else(|| {
        let p = default_lua_init_path();
        p.is_file().then_some(p)
    });
    let workspace_init_path = cwd.and_then(|dir| {
        let candidate = dir.join(".wisp").join("init.lua");
        candidate.is_file().then_some(candidate)
    });

    let raw_caps = config.lua_capabilities.as_deref();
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
        max_instructions_per_hook: config.lua_max_instructions,
        max_memory_kib: config.lua_max_memory_kib,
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
        cfg.modes.insert(
            name.to_ascii_lowercase(),
            ModeSpec {
                os_reserved_cores: spec.os_reserved_cores,
                min_avail_ram_mib: spec.min_avail_ram_mib,
                max_ram_pct: spec.max_ram_pct,
                max_threads: spec.max_threads,
                max_ctx_cap: spec.max_ctx_cap,
                nice_level: spec.nice_level,
                daemon_worker_threads: spec.daemon_worker_threads,
            },
        );
    }
    apply_lua_overrides(cfg, &state.config);
    for (name, spec) in &state.roles {
        cfg.orchestrator
            .roles
            .insert(name.clone(), role_from_lua_spec(spec));
    }
}

/// Apply `wisp.setup({...})` overrides loaded from Lua onto [`WispConfig`].
pub fn apply_lua_overrides(cfg: &mut WispConfig, over: &LuaConfigOverrides) {
    if let Some(ref b) = over.backend {
        cfg.backend = parse_backend_kind(b);
    }
    if let Some(ref mp) = over.machine_profile {
        apply_profile_or_mode(cfg, mp);
    }
    if let Some(os_cores) = over.os_reserved_cores {
        cfg.os_reserved_cores = Some(os_cores);
    }
    if let Some(ref u) = over.llamacpp_url {
        cfg.llamacpp_url = u.clone();
        cfg.llamacpp_url_explicit = true;
    }
    if let Some(ref u) = over.fast_llamacpp_url {
        cfg.fast_llamacpp_url = Some(u.clone());
    }
    if let Some(ref u) = over.ollama_url {
        cfg.ollama_url = u.clone();
    }
    if let Some(ref dt) = over.default_tier {
        cfg.default_tier = parse_model_tier(dt);
    }
    if let Some(ref m) = over.fast_model {
        cfg.fast_model_override = Some(m.clone());
    }
    if let Some(ref m) = over.think_model {
        cfg.think_model_override = Some(m.clone());
    }
    if let Some(t) = over.threads
        && t > 0
    {
        cfg.inference_threads_override = Some(t);
    }
    if let Some(c) = over.num_ctx
        && c >= 256
    {
        cfg.num_ctx_override = Some(c);
    }
    if let Some(ref cpus) = over.harness_cpus
        && !cpus.is_empty()
    {
        cfg.harness_cpus_override = Some(cpus.clone());
    }
    if let Some(ref w) = over.warmup {
        cfg.warmup_mode = parse_warmup_mode(w);
    }
    if let Some(slot) = over.primary_slot
        && slot >= 0
    {
        cfg.primary_slot = slot;
    }
    if let Some(min_ram) = over.min_avail_ram_mib
        && min_ram >= 256
    {
        cfg.min_avail_ram_mib = Some(min_ram);
    }
    if let Some(swap_mib) = over.max_swap_used_mib {
        cfg.max_swap_used_mib = swap_mib;
    }
    if let Some(ref mode) = over.subagent_mode {
        cfg.subagent_mode = parse_subagent_mode(mode);
    }
    if let Some(tok) = over.compaction_trigger_tokens {
        cfg.compaction_trigger_tokens = Some(tok);
    }
    if let Some(ms) = over.max_steps
        && ms > 0
    {
        cfg.max_steps_default = ms;
    }
    if let Some(aa) = over.auto_approve {
        cfg.auto_approve_default = aa;
    }
    if let Some(ref sp) = over.system_prompt {
        cfg.system_prompt_override = Some(sp.clone());
    }
    if let Some(ref app) = over.system_prompt_append {
        cfg.system_prompt_append = Some(app.clone());
    }
    if let Some(ref h) = over.default_harness {
        cfg.default_harness = Some(h.clone());
    }
    if let Some(ref l) = over.llama {
        apply_llama_overrides(&mut cfg.llama, l);
        if !cfg.llamacpp_url_explicit {
            cfg.llamacpp_url = cfg.llama.endpoint_url();
        }
    }
    if let Some(ref fl) = over.fast_llama {
        apply_llama_overrides(&mut cfg.fast_llama, fl);
        if cfg.fast_llamacpp_url.is_none()
            && (cfg.fast_llama.model.is_some() || fl.port.is_some() || fl.host.is_some())
        {
            cfg.fast_llamacpp_url = Some(cfg.fast_llama.endpoint_url());
        }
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
    if let Some(ref sb) = over.sandbox {
        apply_sandbox_overrides(cfg, sb);
    }
    if let Some(ref be) = over.backend_exec {
        apply_backend_exec_overrides(cfg, be);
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
        cfg.lua_capabilities = Some(caps.clone());
    }
    if let Some(mi) = sb.max_instructions_per_hook
        && mi > 0
    {
        cfg.lua_max_instructions = mi;
    }
    if let Some(mk) = sb.max_memory_kib
        && mk > 0
    {
        cfg.lua_max_memory_kib = mk;
    }
}

fn apply_backend_exec_overrides(cfg: &mut WispConfig, be: &wisp_lua::LuaBackendExecOverrides) {
    if let Some(ref cmd) = be.cmd
        && !cmd.trim().is_empty()
    {
        cfg.backend_exec.cmd = Some(cmd.trim().to_string());
    }
    if let Some(ref args) = be.args {
        cfg.backend_exec.args = args.clone();
    }
    for (k, v) in &be.env {
        cfg.backend_exec.env.insert(k.clone(), v.clone());
    }
    if let Some(ref cwd) = be.cwd
        && !cwd.trim().is_empty()
    {
        cfg.backend_exec.cwd = Some(cwd.trim().to_string());
    }
    if let Some(ref hp) = be.health_path
        && !hp.trim().is_empty()
    {
        cfg.backend_exec.health_path = hp.trim().to_string();
    }
    if let Some(secs) = be.ready_timeout_secs
        && secs > 0
    {
        cfg.backend_exec.ready_timeout_secs = secs;
    }
    if let Some(auto) = be.auto_start {
        cfg.backend_exec.auto_start = auto;
    }
}

fn apply_prompt_overrides(cfg: &mut WispConfig, pr: &wisp_lua::LuaPromptOverrides) {
    if let Some(ref sys) = pr.system {
        cfg.system_prompt_override = Some(sys.clone());
    }
    if let Some(ref app) = pr.append {
        cfg.system_prompt_append = Some(app.clone());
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
