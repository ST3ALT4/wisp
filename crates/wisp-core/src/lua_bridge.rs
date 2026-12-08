//! Host SDK bridge, configuration merger, and custom Lua harness runner connecting `wisp-core` to `wisp-lua`.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::{Mutex, Semaphore, mpsc};
use wisp_ide::DynIdeBridge;
use wisp_lua::runtime::{HostSdkHandler, LoadedLuaState, LuaWorker, default_worker_capabilities};
use wisp_lua::{
    Capability, CapabilitySet, LlamaOverrides, LuaConfigOverrides, LuaRoleSpec, LuaRuntimeConfig,
    LuaRuntimeError,
};
use wisp_proto::{
    AdaptiveProfile, AgentEvent, BackendKind, ChildLifelinePolicy, DelegationRole, DiffHunk,
    EditorSnapshot, HostCapabilities, InferenceStats, MachineProfile, ModelTier, ReasoningEffort,
    RunRequest, SamplingParams, SubagentSchedulingMode, WarmupMode,
};

use crate::child_manager::{ChildAcquireRequest, ChildFinishOutcome, ChildLifecycleManager};
use crate::config::{
    LlamaServerConfig, ModeSpec, RoleConfig, SamplingOverride, WispConfig, default_lua_init_path,
    default_trust_path, parse_child_lifeline, parse_orchestration_mode,
};
use crate::context::budget::truncate_tool_output;
use crate::error::CoreError;
use crate::inference::{
    ChatMessage, ChatRequest, CollectedDelta, InferenceProvider, ToolCall, collect_stream_events,
    pre_serialize_tools,
};
use crate::sysprobe::{collect_lua_sys_info, fast_available_ram_mib};
use crate::tools::{ToolExecutor, build_tool_executor, run_bounded_shell, tool_schemas_filtered};

/// Result returned from a custom Lua harness run.
#[derive(Debug, Clone)]
pub struct CustomHarnessOutput {
    /// Total inference steps executed (`1` per harness invocation).
    pub steps: u32,
    /// Optional final telemetry stats.
    pub final_stats: Option<InferenceStats>,
    /// Recorded events emitted during the harness run.
    pub log_events: Vec<AgentEvent>,
}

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
        cfg.backend = match b.to_ascii_lowercase().as_str() {
            "ollama" => BackendKind::Ollama,
            "mock" => BackendKind::Mock,
            _ => BackendKind::LlamaCpp,
        };
    }
    if let Some(ref mp) = over.machine_profile {
        let norm = mp.to_ascii_lowercase();
        match norm.as_str() {
            "pure_ai" | "pure-ai" | "ai" => {
                cfg.machine_profile = MachineProfile::PureAi;
                cfg.active_mode = None;
            }
            "eco" | "low_power" => {
                cfg.machine_profile = MachineProfile::Eco;
                cfg.active_mode = None;
            }
            "daily_driver" | "daily-driver" | "desktop" => {
                cfg.machine_profile = MachineProfile::DailyDriver;
                cfg.active_mode = None;
            }
            other => {
                cfg.active_mode = Some(other.to_string());
            }
        }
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
        cfg.default_tier = match dt.to_ascii_lowercase().as_str() {
            "fast" => ModelTier::Fast,
            _ => ModelTier::Think,
        };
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
        cfg.warmup_mode = match w.to_ascii_lowercase().as_str() {
            "ping" => WarmupMode::Ping,
            "off" | "none" => WarmupMode::Off,
            _ => WarmupMode::Prefix,
        };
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
        cfg.subagent_mode = match mode.to_ascii_lowercase().as_str() {
            "serialized" | "shared" => SubagentSchedulingMode::SerializedCompute,
            _ => SubagentSchedulingMode::ReservedCoreConcurrent,
        };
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
    if let Some(ref tools) = over.tools {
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
    if let Some(ref v) = over.verify {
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
    if let Some(ref ide) = over.ide {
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
    if let Some(ref sb) = over.sandbox {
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
    if let Some(ref be) = over.backend_exec {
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
    if let Some(ref pr) = over.prompt {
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
        tier: spec.tier.as_deref().map(|t| {
            if t.eq_ignore_ascii_case("fast") {
                ModelTier::Fast
            } else {
                ModelTier::Think
            }
        }),
        threads: spec.threads,
        num_ctx: spec.num_ctx,
        lifeline: spec
            .lifeline
            .as_deref()
            .map(|raw| parse_child_lifeline(raw, spec.idle_ttl_secs)),
        system_prompt: spec.system_prompt.clone(),
        reasoning_effort: spec.reasoning_effort.as_deref().map(|r| {
            match r.to_ascii_lowercase().as_str() {
                "off" | "none" => ReasoningEffort::Off,
                "high" => ReasoningEffort::High,
                _ => ReasoningEffort::Low,
            }
        }),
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

/// Parameters for executing a custom Lua harness (`wisp run --harness ...`).
pub struct CustomHarnessRequest<'a> {
    /// Active session ID for event correlation.
    pub session_id: &'a str,
    /// Registered harness name or standalone `.lua` file path.
    pub harness_name: &'a str,
    /// Original CLI/RPC run request.
    pub run_req: &'a RunRequest,
    /// Layered runtime configuration snapshot.
    pub config: &'a WispConfig,
    /// Probed host hardware capabilities.
    pub host: &'a HostCapabilities,
    /// Computed adaptive execution profile.
    pub profile: &'a AdaptiveProfile,
    /// Logical CPU IDs pinned to harness/tool workloads.
    pub harness_cpus: &'a [usize],
    /// Primary `Think` provider.
    pub think_provider: Arc<dyn InferenceProvider>,
    /// Optional `Fast` sidecar provider.
    pub fast_provider: Option<Arc<dyn InferenceProvider>>,
    /// Primary `Think` model name.
    pub think_model: String,
    /// Optional `Fast` model name.
    pub fast_model: Option<String>,
    /// Inference semaphore for `Think` calls.
    pub inference_semaphore: Arc<Semaphore>,
    /// Subagent semaphore for concurrent `Fast` calls.
    pub fast_semaphore: Arc<Semaphore>,
    /// Loaded Lua worker handle.
    pub worker: Arc<LuaWorker>,
    /// Shared connected IDE bridge.
    pub ide: Arc<Mutex<Option<DynIdeBridge>>>,
    /// Orchestrator child lifecycle manager.
    pub child_manager: Arc<ChildLifecycleManager>,
    /// Initial editor snapshot captured at session start, if any.
    pub initial_snap: Option<&'a EditorSnapshot>,
}

/// Drive a future to completion while forwarding buffered SDK events to `emit` and `log_events`.
pub async fn drain_sdk_events<F, Fut, T, E>(
    fut: Fut,
    rx: &mut mpsc::Receiver<AgentEvent>,
    emit: &mut F,
    log_events: &mut Vec<AgentEvent>,
) -> Result<T, CoreError>
where
    Fut: std::future::Future<Output = Result<T, E>>,
    E: Into<CoreError>,
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    tokio::pin!(fut);
    loop {
        tokio::select! {
            biased;
            maybe_ev = rx.recv() => {
                if let Some(ev) = maybe_ev {
                    emit(ev.clone())?;
                    log_events.push(ev);
                }
            }
            res = &mut fut => {
                while let Ok(ev) = rx.try_recv() {
                    emit(ev.clone())?;
                    log_events.push(ev);
                }
                return res.map_err(Into::into);
            }
        }
    }
}

/// Execute a user-defined custom Lua harness (`--harness`), bridging SDK calls to Rust services.
pub async fn run_custom_lua_harness<F>(
    req: CustomHarnessRequest<'_>,
    mut emit: F,
) -> Result<CustomHarnessOutput, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let CustomHarnessRequest {
        session_id,
        harness_name,
        run_req,
        config,
        host,
        profile,
        harness_cpus,
        think_provider,
        fast_provider,
        think_model,
        fast_model,
        inference_semaphore,
        fast_semaphore,
        worker,
        ide,
        child_manager,
        initial_snap,
    } = req;

    let (tx, mut rx) = mpsc::channel::<AgentEvent>(64);
    let nice_level = config.effective_nice_level();
    let executor = build_tool_executor(
        &run_req.cwd,
        config,
        profile,
        harness_cpus,
        run_req.auto_approve || config.auto_approve_default,
        nice_level,
    );
    let bridge = CoreSdkBridge {
        session_id: session_id.to_string(),
        cwd: run_req.cwd.clone(),
        config: config.clone(),
        host: host.clone(),
        think_provider,
        fast_provider,
        think_model: think_model.clone(),
        fast_model,
        profile: profile.clone(),
        primary_slot: config.primary_slot,
        harness_cpus: harness_cpus.to_vec(),
        executor,
        ide,
        child_manager,
        inference_semaphore,
        fast_semaphore,
        event_tx: tx,
        nice_level,
    };

    let ev_del = AgentEvent::Delegated {
        session_id: session_id.to_string(),
        role: DelegationRole::ThinkPrimary,
        model: think_model,
        reasoning: run_req.reasoning_override.unwrap_or(ReasoningEffort::Low),
        reason: format!("custom Lua harness '{harness_name}'"),
    };
    emit(ev_del.clone())?;
    let mut log_events = vec![ev_del];

    let ctx_json = serde_json::json!({
        "session_id": session_id,
        "prompt": run_req.prompt,
        "stdin_context": run_req.stdin_context,
        "cwd": run_req.cwd,
        "auto_approve": run_req.auto_approve || config.auto_approve_default,
        "max_steps": run_req.max_steps,
        "editor": initial_snap,
    });

    let out = drain_sdk_events(
        worker.run_harness(harness_name, ctx_json, &bridge),
        &mut rx,
        &mut emit,
        &mut log_events,
    )
    .await?;

    if let Some(text) = out.get("text").and_then(Value::as_str)
        && !text.is_empty()
        && !log_events
            .iter()
            .any(|e| matches!(e, AgentEvent::TokenDelta { .. }))
    {
        let ev = AgentEvent::TokenDelta {
            session_id: session_id.to_string(),
            text: text.to_string(),
        };
        emit(ev.clone())?;
        log_events.push(ev);
    }

    Ok(CustomHarnessOutput {
        steps: 1,
        final_stats: None,
        log_events,
    })
}

/// Host SDK bridge servicing `wisp.infer`, `wisp.tool`, `wisp.ide`, `wisp.child`, and system primitives from Lua.
pub struct CoreSdkBridge {
    /// Active session ID for streamed [`AgentEvent`]s.
    pub session_id: String,
    /// Active working directory for shell verification / tools.
    pub cwd: String,
    /// Layered runtime configuration snapshot.
    pub config: WispConfig,
    /// Host capabilities snapshot.
    pub host: HostCapabilities,
    /// Primary `Think` provider.
    pub think_provider: Arc<dyn InferenceProvider>,
    /// Optional `Fast` sidecar provider.
    pub fast_provider: Option<Arc<dyn InferenceProvider>>,
    /// Primary model identifier.
    pub think_model: String,
    /// Optional `Fast` model identifier.
    pub fast_model: Option<String>,
    /// Computed adaptive profile.
    pub profile: AdaptiveProfile,
    /// Primary KV cache slot (`0`).
    pub primary_slot: i32,
    /// Harness CPU IDs reported to `wisp.sys.cpus()`.
    pub harness_cpus: Vec<usize>,
    /// Tool executor used by `wisp.tool(...)`.
    pub executor: ToolExecutor,
    /// Shared optional IDE connection (`wisp-ide`).
    pub ide: Arc<Mutex<Option<DynIdeBridge>>>,
    /// Orchestrator child lifecycle manager (`wisp.child.*`).
    pub child_manager: Arc<ChildLifecycleManager>,
    /// Inference semaphore for `Think` / serialized calls.
    pub inference_semaphore: Arc<Semaphore>,
    /// Subagent semaphore for concurrent `Fast` calls.
    pub fast_semaphore: Arc<Semaphore>,
    /// Event stream sender forwarding streamed deltas back to CLI/IDE.
    pub event_tx: mpsc::Sender<AgentEvent>,
    /// Optional OS nice level passed to background commands.
    pub nice_level: Option<i8>,
}

#[async_trait]
impl HostSdkHandler for CoreSdkBridge {
    async fn handle_sdk_call(&self, method: &str, params: Value) -> Result<Value, LuaRuntimeError> {
        match method {
            "infer" => self.sdk_infer(params).await,
            "tool" => self.sdk_tool(params).await,
            "ide_snapshot" => self.sdk_ide_snapshot().await,
            "ide_propose_diff" => self.sdk_ide_propose_diff(params).await,
            "ide_approve" => self.sdk_ide_approve(params).await,
            "ide_reload" => self.sdk_ide_reload(params).await,
            "child_run" => self.sdk_child_run(params).await,
            "child_release" => self.sdk_child_release(params).await,
            "child_status" => Ok(
                serde_json::to_value(self.child_manager.list_children().await)
                    .unwrap_or(Value::Null),
            ),
            "models_list" => self.sdk_models_list().await,
            "models_unload" => self.sdk_models_unload(params).await,
            "verify_run" => self.sdk_verify_run(params).await,
            "config_get" => Ok(self.sdk_config_get()),
            "truncate" => Ok(self.sdk_truncate(params)),
            "estimate_tokens" => Ok(self.sdk_estimate_tokens(params)),
            "ram_mib" => Ok(serde_json::json!(fast_available_ram_mib())),
            "sys_info" => Ok(serde_json::to_value(collect_lua_sys_info()).unwrap_or(Value::Null)),
            "cpus" => Ok(serde_json::json!({ "harness_cpus": self.harness_cpus })),
            "erase_slot" => {
                let slot = params
                    .get("slot_id")
                    .and_then(Value::as_i64)
                    .and_then(|n| i32::try_from(n).ok())
                    .unwrap_or(self.primary_slot);
                let _ = self.think_provider.erase_slot(slot).await;
                Ok(serde_json::json!({ "erased": slot }))
            }
            "emit" => {
                if let Some(text) = params.get("text").and_then(Value::as_str) {
                    let _ = self
                        .event_tx
                        .send(AgentEvent::TokenDelta {
                            session_id: self.session_id.clone(),
                            text: text.to_string(),
                        })
                        .await;
                }
                Ok(serde_json::json!({ "ok": true }))
            }
            other => Err(LuaRuntimeError::Runtime(format!(
                "unknown Host SDK method '{other}'"
            ))),
        }
    }
}

impl CoreSdkBridge {
    async fn sdk_infer(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let role_str = params
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("think");
        let role_spec = self.config.orchestrator.roles.get(role_str);
        let use_fast = (role_str == "fast"
            || role_spec.and_then(|r| r.tier) == Some(ModelTier::Fast))
            && self.fast_provider.is_some()
            && self.fast_model.is_some();

        let (provider, default_model, default_threads) = if use_fast {
            (
                self.fast_provider
                    .as_ref()
                    .map(Arc::clone)
                    .ok_or_else(|| LuaRuntimeError::Runtime("missing fast provider".to_string()))?,
                role_spec
                    .and_then(|r| r.model.clone())
                    .or_else(|| self.fast_model.clone())
                    .unwrap_or_else(|| self.think_model.clone()),
                role_spec
                    .and_then(|r| r.threads)
                    .unwrap_or(self.profile.subagent_threads)
                    .max(1),
            )
        } else {
            (
                Arc::clone(&self.think_provider),
                role_spec
                    .and_then(|r| r.model.clone())
                    .unwrap_or_else(|| self.think_model.clone()),
                role_spec
                    .and_then(|r| r.threads)
                    .unwrap_or(self.profile.inference_threads)
                    .max(1),
            )
        };

        let model = params
            .get("model")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or(default_model);

        let messages = parse_lua_messages(params.get("messages"))?;
        let reasoning_effort = match params.get("reasoning_effort").and_then(Value::as_str) {
            Some("off" | "none") => Some(ReasoningEffort::Off),
            Some("low") => Some(ReasoningEffort::Low),
            Some("high") => Some(ReasoningEffort::High),
            _ => role_spec.and_then(|r| r.reasoning_effort),
        };

        let samp = params.get("sampling");
        let sampling = SamplingParams {
            temperature: samp
                .and_then(|s| s.get("temperature"))
                .and_then(Value::as_f64)
                .map_or_else(
                    || role_spec.and_then(|r| r.temperature).unwrap_or(0.7),
                    |v| v as f32,
                ),
            top_p: samp
                .and_then(|s| s.get("top_p"))
                .and_then(Value::as_f64)
                .map_or(0.9, |v| v as f32),
            top_k: samp
                .and_then(|s| s.get("top_k"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(20),
            presence_penalty: samp
                .and_then(|s| s.get("presence_penalty"))
                .and_then(Value::as_f64)
                .map_or(0.0, |v| v as f32),
            min_p: samp
                .and_then(|s| s.get("min_p"))
                .and_then(Value::as_f64)
                .map(|v| v as f32),
            repeat_penalty: samp
                .and_then(|s| s.get("repeat_penalty"))
                .and_then(Value::as_f64)
                .map(|v| v as f32),
            max_tokens: samp
                .and_then(|s| s.get("max_tokens"))
                .or_else(|| params.get("max_tokens"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .or_else(|| role_spec.and_then(|r| r.max_tokens)),
        };

        let tools_vec = select_tools_for_lua(params.get("tools"), self.profile.max_tools_exposed);
        let tools_raw_json = pre_serialize_tools(&tools_vec);
        let id_slot = params
            .get("id_slot")
            .and_then(Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
            .or(Some(self.primary_slot));
        let cache_prompt = params
            .get("cache_prompt")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let preserve_thinking = params
            .get("preserve_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let grammar = params
            .get("grammar")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let response_format = params.get("response_format").cloned();
        let stop: Vec<String> = params
            .get("stop")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();

        let stop = if stop.is_empty() {
            self.config.prompt.stop.clone()
        } else {
            stop
        };
        let req = ChatRequest {
            model,
            messages: Arc::from(messages),
            num_ctx: role_spec
                .and_then(|r| r.num_ctx)
                .unwrap_or(self.profile.max_num_ctx),
            num_thread: default_threads,
            keep_alive: None,
            id_slot,
            cache_prompt,
            reasoning_effort,
            preserve_thinking,
            sampling,
            tools: Arc::new(tools_vec),
            tools_raw_json,
            tool_choice: None,
            response_format,
            grammar,
            stop,
            chat_template_kwargs: self.config.prompt.chat_template_kwargs.clone(),
        };

        self.execute_stream_with_semaphore(provider, use_fast, req)
            .await
    }

    async fn execute_stream_with_semaphore(
        &self,
        provider: Arc<dyn InferenceProvider>,
        use_fast: bool,
        req: ChatRequest,
    ) -> Result<Value, LuaRuntimeError> {
        let use_fast_sem = use_fast
            && self.profile.subagent_mode == SubagentSchedulingMode::ReservedCoreConcurrent;
        let _permit = if use_fast_sem {
            self.fast_semaphore
                .acquire()
                .await
                .map_err(|_| LuaRuntimeError::Runtime("fast semaphore closed".to_string()))?
        } else {
            self.inference_semaphore
                .acquire()
                .await
                .map_err(|_| LuaRuntimeError::Runtime("inference semaphore closed".to_string()))?
        };

        let rx = provider
            .stream_chat(req)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;

        let tx = &self.event_tx;
        let sid = &self.session_id;
        let collected = collect_stream_events(rx, |delta| {
            let ev = match delta {
                CollectedDelta::Reasoning(r) => AgentEvent::ReasoningDelta {
                    session_id: sid.clone(),
                    text: r,
                },
                CollectedDelta::Token(t) => AgentEvent::TokenDelta {
                    session_id: sid.clone(),
                    text: t,
                },
            };
            let _ = tx.try_send(ev);
            Ok(())
        })
        .await
        .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;

        let tool_calls_json: Vec<Value> = collected
            .tool_calls
            .into_iter()
            .map(|tc| {
                let parsed_args = serde_json::from_str::<Value>(&tc.arguments)
                    .unwrap_or(Value::String(tc.arguments));
                serde_json::json!({
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": parsed_args,
                })
            })
            .collect();

        Ok(serde_json::json!({
            "text": collected.text,
            "reasoning": collected.reasoning,
            "tool_calls": tool_calls_json,
            "stats": collected.stats,
        }))
    }

    async fn sdk_tool(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| LuaRuntimeError::Runtime("tool call missing 'name'".to_string()))?
            .to_string();
        let args_val = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        let arguments = if let Some(s) = args_val.as_str() {
            s.to_string()
        } else {
            serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string())
        };

        let call = ToolCall {
            id: format!("lua_{name}"),
            name: name.clone(),
            arguments,
        };
        let mut ide_guard = self.ide.lock().await;
        let outcome = self.executor.execute(&call, ide_guard.as_deref_mut()).await;
        if let Some((file, hunks, applied)) = outcome.edit_info {
            let _ = self
                .event_tx
                .send(AgentEvent::EditProposed {
                    session_id: self.session_id.clone(),
                    file,
                    hunks,
                    applied,
                    summary: outcome.summary.clone(),
                })
                .await;
        }
        let _ = self
            .event_tx
            .send(AgentEvent::ToolResult {
                session_id: self.session_id.clone(),
                call_id: call.id,
                name,
                truncated: outcome.truncated,
                summary: outcome.summary.clone(),
            })
            .await;

        Ok(serde_json::json!({
            "output": outcome.output,
            "truncated": outcome.truncated,
            "summary": outcome.summary,
        }))
    }

    async fn sdk_ide_snapshot(&self) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(serde_json::json!({ "connected": false, "diagnostics": [] }));
        };
        let snap = bridge
            .fetch_snapshot()
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        let diag_text: String = snap
            .diagnostics
            .iter()
            .map(|d| {
                format!(
                    "{}:{}:{}: {:?}: {}",
                    d.file, d.line, d.col, d.severity, d.message
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(serde_json::json!({
            "connected": true,
            "ide_name": snap.ide_name,
            "cwd": snap.cwd,
            "active_file": snap.active_file,
            "language_id": snap.language_id,
            "filetype": snap.language_id,
            "cursor_line": snap.cursor_line,
            "diagnostics": snap.diagnostics,
            "diagnostics_text": diag_text,
        }))
    }

    async fn sdk_ide_propose_diff(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(
                serde_json::json!({ "applied": false, "reason": "no IDE bridge connected" }),
            );
        };
        let file = params
            .get("file")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let auto_approve = params
            .get("auto_approve")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hunks: Vec<DiffHunk> = params
            .get("hunks")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| LuaRuntimeError::Runtime(format!("invalid hunks: {e}")))?
            .unwrap_or_default();

        let applied = bridge
            .propose_diff(&file, &hunks, auto_approve)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "applied": applied }))
    }

    async fn sdk_ide_approve(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(
                serde_json::json!({ "approved": false, "reason": "no IDE bridge connected" }),
            );
        };
        let kind = params
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("action");
        let summary = params.get("summary").and_then(Value::as_str).unwrap_or("");
        let detail = params.get("detail").and_then(Value::as_str).unwrap_or("");
        let approved = bridge
            .request_approval(kind, summary, detail)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "approved": approved }))
    }

    async fn sdk_ide_reload(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(serde_json::json!({ "ok": false }));
        };
        let files: Vec<String> = params
            .get("files")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        bridge
            .reload_buffers(&files)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "ok": true }))
    }

    async fn sdk_child_run(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let role = params
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("fast_worker")
            .to_string();
        let role_spec = self.config.orchestrator.roles.get(&role);
        let child_id = params
            .get("child_id")
            .and_then(Value::as_str)
            .unwrap_or(&role)
            .to_string();

        let lifeline = match params.get("lifeline").and_then(Value::as_str) {
            Some(raw) => {
                let ttl = params.get("idle_ttl_secs").and_then(Value::as_u64);
                parse_child_lifeline(raw, ttl)
            }
            None => role_spec
                .and_then(|r| r.lifeline)
                .unwrap_or(self.config.orchestrator.child_lifeline),
        };

        let model = params
            .get("model")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .or_else(|| role_spec.and_then(|r| r.model.clone()))
            .or_else(|| self.fast_model.clone())
            .unwrap_or_else(|| self.think_model.clone());

        let slot_id = params
            .get("id_slot")
            .and_then(Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
            .unwrap_or(self.config.orchestrator.child_slot);

        let ext_provider = self
            .fast_provider
            .clone()
            .unwrap_or_else(|| Arc::clone(&self.think_provider));

        let acq = self
            .child_manager
            .acquire_child(ChildAcquireRequest {
                child_id: &child_id,
                role: &role,
                model: &model,
                slot_id,
                lifeline,
                config: &self.config,
                host: &self.host,
                profile: &self.profile,
                external_provider: Some(ext_provider),
            })
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;

        if acq.newly_spawned {
            let _ = self
                .event_tx
                .send(AgentEvent::ChildSpawned {
                    session_id: self.session_id.clone(),
                    child_id: acq.child_id.clone(),
                    role: acq.role.clone(),
                    model: acq.model.clone(),
                    managed_pid: acq.managed_pid,
                })
                .await;
        }

        let messages = if params.get("messages").is_some() {
            parse_lua_messages(params.get("messages"))?
        } else {
            let mut list = Vec::new();
            if let Some(sys) = params
                .get("system_prompt")
                .and_then(Value::as_str)
                .or_else(|| role_spec.and_then(|r| r.system_prompt.as_deref()))
            {
                list.push(ChatMessage::system(sys));
            }
            let prompt = params.get("prompt").and_then(Value::as_str).unwrap_or("");
            list.push(ChatMessage::user(prompt));
            list
        };

        let req = ChatRequest {
            model: acq.model.clone(),
            messages: Arc::from(messages),
            num_ctx: role_spec
                .and_then(|r| r.num_ctx)
                .unwrap_or(self.profile.max_num_ctx),
            num_thread: role_spec
                .and_then(|r| r.threads)
                .unwrap_or(self.profile.subagent_threads)
                .max(1),
            keep_alive: None,
            id_slot: Some(slot_id),
            cache_prompt: true,
            reasoning_effort: role_spec
                .and_then(|r| r.reasoning_effort)
                .or(Some(ReasoningEffort::Off)),
            preserve_thinking: false,
            sampling: SamplingParams {
                temperature: role_spec.and_then(|r| r.temperature).unwrap_or(0.3),
                max_tokens: params
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .or_else(|| role_spec.and_then(|r| r.max_tokens)),
                ..SamplingParams::default()
            },
            tools: Arc::new(Vec::new()),
            tools_raw_json: None,
            tool_choice: None,
            response_format: params.get("response_format").cloned(),
            grammar: params
                .get("grammar")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            stop: self.config.prompt.stop.clone(),
            chat_template_kwargs: self.config.prompt.chat_template_kwargs.clone(),
        };

        let infer_res = self
            .execute_stream_with_semaphore(Arc::clone(&acq.provider), true, req)
            .await;
        if let Some(outcome) = self
            .child_manager
            .finish_child(&acq.child_id, lifeline)
            .await
        {
            match outcome {
                ChildFinishOutcome::Waiting { model, lifeline } => {
                    let _ = self
                        .event_tx
                        .send(AgentEvent::ChildWaiting {
                            session_id: self.session_id.clone(),
                            child_id: acq.child_id,
                            model,
                            lifeline,
                        })
                        .await;
                }
                ChildFinishOutcome::Released { model, reason } => {
                    let _ = self
                        .event_tx
                        .send(AgentEvent::ChildReleased {
                            session_id: self.session_id.clone(),
                            child_id: acq.child_id,
                            model,
                            reason,
                        })
                        .await;
                }
                ChildFinishOutcome::StillInUse => {}
            }
        }
        infer_res
    }

    async fn sdk_child_release(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let target = params.get("child_id").and_then(Value::as_str);
        let released = self
            .child_manager
            .release_child(target, "lua_released")
            .await;
        for (child_id, model, reason) in &released {
            let _ = self
                .event_tx
                .send(AgentEvent::ChildReleased {
                    session_id: self.session_id.clone(),
                    child_id: child_id.clone(),
                    model: model.clone(),
                    reason: reason.clone(),
                })
                .await;
        }
        Ok(serde_json::json!({ "released": released.len() }))
    }

    async fn sdk_models_list(&self) -> Result<Value, LuaRuntimeError> {
        let mut list = self
            .think_provider
            .discover_models()
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        if let Some(fast) = &self.fast_provider
            && let Ok(extra) = fast.discover_models().await
        {
            for m in extra {
                if !list.iter().any(|x| x.name == m.name) {
                    list.push(m);
                }
            }
        }
        serde_json::to_value(list).map_err(|e| LuaRuntimeError::Runtime(e.to_string()))
    }

    async fn sdk_models_unload(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let model = params
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(&self.think_model);
        let _ = self.think_provider.unload_model(model).await;
        if let Some(fast) = &self.fast_provider {
            let _ = fast.unload_model(model).await;
        }
        Ok(serde_json::json!({ "unloaded": model }))
    }

    async fn sdk_verify_run(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let cmd = params
            .get("command")
            .and_then(Value::as_str)
            .or(self.config.verify.command.as_deref())
            .ok_or_else(|| LuaRuntimeError::Runtime("no verify command configured".to_string()))?;
        let timeout_secs = params
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(self.config.verify.timeout_secs);
        let (code, output) = run_bounded_shell(
            Path::new(&self.cwd),
            cmd,
            &self.harness_cpus,
            self.nice_level,
            self.profile.max_build_jobs,
            timeout_secs,
        )
        .await
        .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "ok": code == 0, "exit_code": code, "output": output }))
    }

    fn sdk_config_get(&self) -> Value {
        let role_names: Vec<&str> = self
            .config
            .orchestrator
            .roles
            .keys()
            .map(String::as_str)
            .collect();
        serde_json::json!({
            "machine_profile": self.config.machine_profile.to_string(),
            "orchestration_mode": self.config.orchestrator.mode.to_string(),
            "child_lifeline": self.config.orchestrator.child_lifeline.to_string(),
            "think_model": self.think_model,
            "fast_model": self.fast_model,
            "max_num_ctx": self.profile.max_num_ctx,
            "inference_threads": self.profile.inference_threads,
            "roles": role_names,
            "verify_command": self.config.verify.command,
            "ide_adapter": self.config.ide.adapter,
        })
    }

    fn sdk_truncate(&self, params: Value) -> Value {
        let text = params.get("text").and_then(Value::as_str).unwrap_or("");
        let head = params
            .get("head")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(25);
        let tail = params
            .get("tail")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(40);
        let max_bytes = params
            .get("max_bytes")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(8192);
        let (output, truncated) = truncate_tool_output(text, head, tail, max_bytes);
        serde_json::json!({ "output": output, "truncated": truncated })
    }

    fn sdk_estimate_tokens(&self, params: Value) -> Value {
        let chars: usize = params
            .get("messages")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("content").and_then(Value::as_str))
                    .map(str::len)
                    .sum()
            })
            .unwrap_or(0);
        serde_json::json!({ "tokens": (chars / 4).max(1) })
    }
}

fn parse_lua_messages(val: Option<&Value>) -> Result<Vec<ChatMessage>, LuaRuntimeError> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Err(LuaRuntimeError::Runtime(
            "wisp.infer requires a 'messages' array".to_string(),
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let content = item
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reasoning_content = item
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let tool_call_id = item
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        out.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_call_id,
            tool_calls: Vec::new(),
        });
    }
    Ok(out)
}

fn select_tools_for_lua(val: Option<&Value>, max_tools: usize) -> Vec<Value> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Vec::new();
    };
    if arr.is_empty() {
        return Vec::new();
    }
    if arr.iter().all(|v| v.is_string()) {
        let wanted: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
        return tool_schemas_filtered(max_tools.max(4), None, &[])
            .into_iter()
            .filter(|schema| {
                schema["function"]["name"]
                    .as_str()
                    .is_some_and(|n| wanted.contains(&n))
            })
            .collect();
    }
    arr.clone()
}
