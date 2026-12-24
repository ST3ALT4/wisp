//! In-process LuaJIT runtime (`mlua`, see `engine.rs`) and bidirectional Host SDK bridge.

mod convert;
mod engine;
mod paths;
mod state;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::SystemTime;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::Mutex;

use self::engine::{LuaEngine, required_capability_for_sdk};
use self::paths::{collect_script_mtimes, resolve_script_paths, trusted_source};
use self::state::{compute_hook_mask, parse_loaded_state};
use crate::{
    Capability, CapabilitySet, HarnessDescriptor, HookEvent, LuaConfigOverrides, LuaModeSpec,
    LuaRoleSpec, LuaRuntimeConfig, LuaRuntimeError, LuaSysInfo, LuaToolDescriptor, TrustRegistry,
};

/// Snapshot of registered Lua extensions returned after loading scripts.
#[derive(Debug, Clone, Default)]
pub struct LoadedLuaState {
    /// Declarative configuration and `llama.cpp` overrides from `wisp.setup(...)`.
    pub config: LuaConfigOverrides,
    /// Total registered hook callbacks.
    pub hook_count: usize,
    /// Registered hook events used by the lock-free [`LuaWorker::has_hook`] bitmask.
    pub hook_events: BTreeSet<HookEvent>,
    /// Registered custom Lua tools.
    pub tools: Vec<LuaToolDescriptor>,
    /// Registered custom Lua harnesses.
    pub harnesses: Vec<HarnessDescriptor>,
    /// Custom roles registered with `wisp.register_role`.
    pub roles: BTreeMap<String, LuaRoleSpec>,
    /// Custom or overridden machine mode specs (`setup.modes` + `wisp.register_mode`).
    pub modes: BTreeMap<String, LuaModeSpec>,
    /// Settings that have no effect, such as a switch for a plugin that does not exist.
    pub warnings: Vec<String>,
}

/// Host SDK callbacks exposed to Lua tools and custom harnesses (`wisp.infer`, `wisp.tool`, etc.).
#[async_trait]
pub trait HostSdkHandler: Send + Sync {
    /// Handle one SDK RPC (`infer`, `tool`, `ide_snapshot`, `ide_propose_diff`, `truncate`, `estimate_tokens`, `ram_mib`, `cpus`, `erase_slot`, `emit`).
    async fn handle_sdk_call(&self, method: &str, params: Value) -> Result<Value, LuaRuntimeError>;
}

/// Default no-op SDK handler used when only static hooks/config are evaluated.
#[derive(Debug, Default)]
pub struct NoopSdkHandler;

#[async_trait]
impl HostSdkHandler for NoopSdkHandler {
    async fn handle_sdk_call(
        &self,
        method: &str,
        _params: Value,
    ) -> Result<Value, LuaRuntimeError> {
        Err(LuaRuntimeError::Runtime(format!(
            "Host SDK method '{method}' unavailable in static hook context"
        )))
    }
}

/// Handle to the in-process Lua runtime: hook bitmask, quotas, and the lazily started engine.
pub struct LuaWorker {
    runtime_cfg: LuaRuntimeConfig,
    hook_mask: AtomicU32,
    /// Instruction quota sent with each `load`: the host config, or `wisp.setup({ lua })`.
    max_instructions: AtomicU32,
    /// Heap quota (KiB) sent with each `load`, chosen like `max_instructions`.
    max_memory_kib: AtomicUsize,
    inner: Mutex<Option<LuaEngine>>,
    /// The last `load` request that worked, replayed when the Lua thread has to be replaced so
    /// its successor has the same hooks, tools and harnesses.
    last_load: Mutex<Option<Value>>,
    loaded: Mutex<LoadedLuaState>,
    loaded_mtimes: Mutex<Vec<(PathBuf, Option<SystemTime>)>>,
}

impl LuaWorker {
    /// Create a new lazy Lua worker manager (starts the Lua engine only when scripts exist or are requested).
    #[must_use]
    pub fn new(runtime_cfg: LuaRuntimeConfig) -> Self {
        let (max_instructions, max_memory_kib) = (
            runtime_cfg.max_instructions_per_hook,
            runtime_cfg.max_memory_kib,
        );
        Self {
            runtime_cfg,
            hook_mask: AtomicU32::new(0),
            max_instructions: AtomicU32::new(max_instructions),
            max_memory_kib: AtomicUsize::new(max_memory_kib),
            inner: Mutex::new(None),
            last_load: Mutex::new(None),
            loaded: Mutex::new(LoadedLuaState::default()),
            loaded_mtimes: Mutex::new(Vec::new()),
        }
    }

    /// Lock-free check indicating whether at least one handler is registered for `event`.
    #[must_use]
    pub fn has_hook(&self, event: HookEvent) -> bool {
        (self.hook_mask.load(Ordering::Relaxed) & event.bit()) != 0
    }

    /// Update runtime configuration (e.g., refreshed paths or CPU list).
    #[must_use]
    pub fn config(&self) -> &LuaRuntimeConfig {
        &self.runtime_cfg
    }

    /// Return the latest loaded Lua metadata snapshot.
    pub async fn loaded_state(&self) -> LoadedLuaState {
        self.loaded.lock().await.clone()
    }

    /// Discover and load configured user + trusted workspace Lua scripts.
    pub async fn load_configured_scripts(&self) -> Result<LoadedLuaState, LuaRuntimeError> {
        self.load_configured_scripts_with_sys(None).await
    }

    /// Discover and load configured Lua scripts with a live [`LuaSysInfo`] snapshot for `wisp.sys.info()` and `register_mode`.
    pub async fn load_configured_scripts_with_sys(
        &self,
        sys_info: Option<LuaSysInfo>,
    ) -> Result<LoadedLuaState, LuaRuntimeError> {
        let resolved = resolve_script_paths(&self.runtime_cfg)?;
        let mtimes = collect_script_mtimes(&resolved.watched_paths);
        // No Lua files: nothing to run, the worker stays idle.
        if resolved.scripts.is_empty() && resolved.plugins.is_empty() {
            let empty = LoadedLuaState::default();
            self.hook_mask.store(0, Ordering::Relaxed);
            *self.last_load.lock().await = None;
            *self.loaded.lock().await = empty.clone();
            *self.loaded_mtimes.lock().await = mtimes;
            return Ok(empty);
        }

        let mut req = serde_json::json!({
            "op": "load",
            "scripts": resolved.scripts,
            "plugins": resolved.plugins,
            "package_paths": resolved.package_paths,
            "sources": resolved.sources,
            "locked_dirs": resolved.locked_dirs,
            "sys_info": sys_info.unwrap_or_default(),
            "max_instructions": self.max_instructions.load(Ordering::Relaxed),
            "max_memory_kib": self.max_memory_kib.load(Ordering::Relaxed),
        });
        let noop = NoopSdkHandler;
        let mut state = parse_loaded_state(&self.exec_worker_op(req.clone(), &noop).await?)?;
        // The worker enforces quotas but never sets them: limits from `wisp.setup({ lua })`
        // are adopted here (positive values only) and the scripts load once more under them.
        let (instructions, memory_kib) = self.quotas_for(&state.config);
        let prev_instructions = self.max_instructions.swap(instructions, Ordering::Relaxed);
        let prev_memory_kib = self.max_memory_kib.swap(memory_kib, Ordering::Relaxed);
        if (instructions, memory_kib) != (prev_instructions, prev_memory_kib) {
            req["max_instructions"] = instructions.into();
            req["max_memory_kib"] = memory_kib.into();
            state = parse_loaded_state(&self.exec_worker_op(req.clone(), &noop).await?)?;
        }
        *self.last_load.lock().await = Some(req);
        let mask = compute_hook_mask(&state.hook_events);
        self.hook_mask.store(mask, Ordering::Relaxed);
        *self.loaded.lock().await = state.clone();
        *self.loaded_mtimes.lock().await = mtimes;
        Ok(state)
    }

    /// Quotas for the next load: positive `lua` overrides from `config`, else the host's.
    fn quotas_for(&self, config: &LuaConfigOverrides) -> (u32, usize) {
        let limits = config.lua.as_ref();
        (
            limits
                .and_then(|s| s.max_instructions_per_hook)
                .filter(|n| *n > 0)
                .unwrap_or(self.runtime_cfg.max_instructions_per_hook),
            limits
                .and_then(|s| s.max_memory_kib)
                .filter(|n| *n > 0)
                .unwrap_or(self.runtime_cfg.max_memory_kib),
        )
    }

    /// Reload scripts when changed, passing a fresh [`LuaSysInfo`] snapshot if reloaded.
    pub async fn reload_if_changed_with_sys(
        &self,
        sys_info: Option<LuaSysInfo>,
    ) -> Result<(LoadedLuaState, bool), LuaRuntimeError> {
        let resolved = resolve_script_paths(&self.runtime_cfg)?;
        let mtimes = collect_script_mtimes(&resolved.watched_paths);
        if *self.loaded_mtimes.lock().await == mtimes {
            let cached = self.loaded.lock().await.clone();
            return Ok((cached, false));
        }
        let refreshed = self.load_configured_scripts_with_sys(sys_info).await?;
        Ok((refreshed, true))
    }

    /// Run the Lua hooks for `event` and return their merged answer, if they gave one.
    ///
    /// # Errors
    /// When a hook raises an error or returns something other than a table. Hooks that decide
    /// about an action also fail on an unknown key or `action`, so callers can refuse it.
    pub async fn call_hook(
        &self,
        event: HookEvent,
        payload: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Option<Value>, LuaRuntimeError> {
        if !self.has_hook(event) {
            return Ok(None);
        }
        let list = |l: &'static [&'static str]| (!l.is_empty()).then_some(l);
        let req = serde_json::json!({
            "op": "call_hook",
            "event": event.as_str(),
            "payload": payload,
            "fields": list(event.answer_fields()),
            "actions": list(event.answer_actions()),
            "merged": list(event.merged_fields()),
        });
        let res = self.exec_worker_op(req, sdk).await?;
        if res.get("handled").and_then(Value::as_bool) == Some(true) {
            Ok(Some(res.get("result").cloned().unwrap_or(Value::Null)))
        } else {
            Ok(None)
        }
    }

    /// Execute a registered custom Lua tool, enforcing its declared [`Capability`].
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Value,
        ctx: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Value, LuaRuntimeError> {
        let cap = {
            let guard = self.loaded.lock().await;
            let tool =
                guard.tools.iter().find(|t| t.name == name).ok_or_else(|| {
                    LuaRuntimeError::Runtime(format!("unknown Lua tool '{name}'"))
                })?;
            tool.capability
        };
        if !self.runtime_cfg.capabilities.allows(cap) {
            return Err(LuaRuntimeError::PermissionDenied(cap));
        }

        let req = serde_json::json!({
            "op": "call_tool",
            "name": name,
            "arguments": arguments,
            "ctx": ctx,
        });
        self.exec_worker_op(req, sdk).await
    }

    /// Execute a custom Lua harness registered by name or loaded from a standalone `.lua` file.
    pub async fn run_harness(
        &self,
        harness_or_path: &str,
        ctx: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Value, LuaRuntimeError> {
        let candidate_path = Path::new(harness_or_path);
        let mut source = None;
        let script_path = if candidate_path.is_file() {
            // Standalone workspace harness files outside user config dir must be trusted.
            if let Some(trust_file) = &self.runtime_cfg.trust_path {
                let is_under_user_cfg = self
                    .runtime_cfg
                    .user_init_path
                    .as_ref()
                    .and_then(|p| p.parent())
                    .is_some_and(|dir| candidate_path.starts_with(dir));
                if !is_under_user_cfg {
                    // Run the bytes that were checked, not whatever the file holds later.
                    source = Some(trusted_source(
                        &TrustRegistry::new(trust_file),
                        candidate_path,
                    )?);
                }
            }
            Some(candidate_path.display().to_string())
        } else {
            None
        };

        let req = serde_json::json!({
            "op": "run_harness",
            "harness": harness_or_path,
            "script_path": script_path,
            "source": source,
            "ctx": ctx,
        });
        self.exec_worker_op(req, sdk).await
    }

    async fn exec_worker_op(
        &self,
        req: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Value, LuaRuntimeError> {
        let guard = self.inner.lock().await;
        self.exec_with_guard(guard, req, sdk).await
    }

    async fn exec_with_guard(
        &self,
        mut guard: tokio::sync::MutexGuard<'_, Option<LuaEngine>>,
        req: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Value, LuaRuntimeError> {
        if guard.is_none() {
            *guard = Some(self.start_engine(&req).await?);
        }
        let engine = guard
            .as_ref()
            .ok_or_else(|| LuaRuntimeError::Runtime("missing Lua runtime".to_string()))?;
        let answer = self.exchange(engine, req, sdk).await;
        if answer.is_err() {
            // The thread is gone: start a fresh one next time.
            *guard = None;
        }
        answer?.map_err(LuaRuntimeError::Runtime)
    }

    /// Start the Lua thread; unless `req` itself loads scripts, load the last ones again.
    async fn start_engine(&self, req: &Value) -> Result<LuaEngine, LuaRuntimeError> {
        let engine = LuaEngine::start().await?;
        if req["op"] != "load"
            && let Some(load) = self.last_load.lock().await.clone()
        {
            self.exchange(&engine, load, &NoopSdkHandler)
                .await?
                .map_err(LuaRuntimeError::Runtime)?;
        }
        Ok(engine)
    }

    /// Run one request and serve its SDK calls until it answers. The outer error means the Lua
    /// thread is gone; the inner one is a Lua error it reported itself.
    async fn exchange(
        &self,
        engine: &LuaEngine,
        req: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Result<Value, String>, LuaRuntimeError> {
        let (mut sdk_rx, mut done_rx) = engine.submit(req)?;
        loop {
            tokio::select! {
                Some(call) = sdk_rx.recv() => {
                    let res = match required_capability_for_sdk(&call.method, &call.params) {
                        Some(cap) if !self.runtime_cfg.capabilities.allows(cap) => {
                            Err(LuaRuntimeError::PermissionDenied(cap))
                        }
                        _ => sdk.handle_sdk_call(&call.method, call.params).await,
                    };
                    // The Lua thread only stops waiting if it died; `done` reports that.
                    let _ = call.reply.send(res.map_err(|e| e.to_string()));
                }
                done = &mut done_rx => {
                    return done.map_err(|_| {
                        LuaRuntimeError::Runtime("Lua runtime exited unexpectedly".to_string())
                    });
                }
            }
        }
    }
}

/// Build default capability set allowing safe read, IDE/Neovim RPC, and local inference.
#[must_use]
pub fn default_worker_capabilities() -> CapabilitySet {
    CapabilitySet::from_iter_caps([Capability::FsRead, Capability::IdeRpc, Capability::Infer])
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    struct MockSdk;

    #[async_trait]
    impl HostSdkHandler for MockSdk {
        async fn handle_sdk_call(
            &self,
            method: &str,
            params: Value,
        ) -> Result<Value, LuaRuntimeError> {
            match method {
                "infer" => {
                    let prompt = params["messages"][0]["content"].as_str().unwrap_or("");
                    Ok(serde_json::json!({
                        "text": format!("reply:{prompt}"),
                        "tool_calls": []
                    }))
                }
                "ram_mib" => Ok(serde_json::json!(9800)),
                "sys_info" => Ok(serde_json::json!({
                    "physical_cores": 8,
                    "preferred_cores": 8,
                    "logical_cpus": 16,
                    "total_ram_mib": 16384,
                    "available_ram_mib": 9800,
                    "swap_used_mib": 0,
                    "load_avg_1m": 0.5
                })),
                _ => Ok(serde_json::json!({})),
            }
        }
    }

    #[tokio::test]
    async fn lua_worker_loads_hooks_tools_and_runs_custom_harness()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.register_mode("gaming", function(sys)
  return {
    description = "Leaves half of physical cores and 25% RAM free for gaming",
    reserve_cores = math.max(2, math.floor(sys.physical_cores / 2)),
    keep_free_ram_mib = math.floor(sys.total_ram_mib / 4),
    max_ram_pct = 50,
    nice_level = 15,
    concurrency_gate = "mutual_exclusion",
  }
end)

wisp.setup({
  machine = "gaming",
  backends = { laptop = { kind = "llama_cpp" } },
  models = {
    small = { file = "/m/3b.gguf", llama = { port = 8095, lazy_mode = true, extra_args = { "--jinja" } } },
  },
  roles = { main = "small" },
  modes = {
    gaming = { max_ram_pct = 55 },
  },
})

wisp.on("on_route", function(ctx)
  if ctx.prompt == "quick" then
    return { reasoning_effort = "off" }
  end
end)

wisp.register_tool("echo_tool", { description = "Echoes input",
  capability = "fs_read",
  execute = function(args)
    return { output = "echo:" .. (args.msg or "") }
  end
})

wisp.register_harness("mini_custom", {
  description = "Test custom harness",
  run = function(ctx)
    local ram = wisp.sys.ram_mib()
    local res = wisp.infer({
      messages = { { role = "user", content = ctx.prompt } }
    })
    return { text = res.text .. "|ram=" .. tostring(ram) }
  end
})
"#,
        )?;

        let cfg = LuaRuntimeConfig {
            user_init_path: Some(init_lua),
            capabilities: default_worker_capabilities(),
            ..LuaRuntimeConfig::default()
        };
        let worker = LuaWorker::new(cfg);
        let state = worker
            .load_configured_scripts_with_sys(Some(LuaSysInfo {
                physical_cores: 8,
                preferred_cores: 8,
                logical_cpus: 16,
                total_ram_mib: 16384,
                available_ram_mib: 9800,
                swap_used_mib: 0,
                load_avg_1m: 0.5,
            }))
            .await?;
        assert_eq!(state.hook_count, 1);
        assert!(worker.has_hook(HookEvent::OnRoute));
        assert!(!worker.has_hook(HookEvent::OnChildDone));
        assert!(!worker.has_hook(HookEvent::OnToolCall));
        assert_eq!(state.tools.len(), 1);
        assert_eq!(state.harnesses.len(), 1);
        let small: crate::LuaModelSpec = serde_json::from_value(
            state
                .config
                .models
                .get("small")
                .cloned()
                .ok_or("missing models.small")?,
        )?;
        assert_eq!(small.llama.and_then(|l| l.port), Some(8095));
        assert_eq!(
            state.config.roles.get("main"),
            Some(&serde_json::json!({ "model": "small" }))
        );
        let gaming = state
            .modes
            .get("gaming")
            .ok_or("expected gaming mode registered")?;
        assert_eq!(
            gaming.description.as_deref(),
            Some("Leaves half of physical cores and 25% RAM free for gaming")
        );
        assert_eq!(gaming.reserve_cores, Some(4));
        assert_eq!(gaming.keep_free_ram_mib, Some(4096));
        assert_eq!(gaming.max_ram_pct, Some(55));
        assert_eq!(gaming.nice_level, Some(15));
        assert_eq!(gaming.concurrency_gate.as_deref(), Some("mutual_exclusion"));

        let (_, changed) = worker.reload_if_changed_with_sys(None).await?;
        assert!(!changed);

        let sdk = MockSdk;
        let hook_out = worker
            .call_hook(
                HookEvent::OnRoute,
                serde_json::json!({ "prompt": "quick" }),
                &sdk,
            )
            .await?;
        assert_eq!(
            hook_out.and_then(|v| v.get("reasoning_effort").cloned()),
            Some(serde_json::json!("off"))
        );

        let tool_out = worker
            .call_tool(
                "echo_tool",
                serde_json::json!({ "msg": "hi" }),
                serde_json::json!({}),
                &sdk,
            )
            .await?;
        assert_eq!(tool_out["output"], "echo:hi");

        let harness_out = worker
            .run_harness(
                "mini_custom",
                serde_json::json!({ "prompt": "hello" }),
                &sdk,
            )
            .await?;
        assert_eq!(harness_out["text"], "reply:hello|ram=9800");
        Ok(())
    }

    #[tokio::test]
    async fn script_errors_name_the_script_and_not_the_worker_file()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        for (text, expect) in [
            ("wisp.setup({", "init.lua:1: "),
            ("\nerror('mine')", "init.lua:2: mine"),
            ("\nwisp.on('run_start')", "init.lua:2: wisp.on"),
            ("\nrequire('absent')", "init.lua:2: module 'absent'"),
        ] {
            fs::write(&init_lua, text)?;
            let worker = LuaWorker::new(LuaRuntimeConfig {
                user_init_path: Some(init_lua.clone()),
                capabilities: default_worker_capabilities(),
                ..LuaRuntimeConfig::default()
            });
            let Err(err) = worker.load_configured_scripts().await else {
                return Err(format!("accepted {text:?}").into());
            };
            let err = err.to_string();
            assert!(err.contains(expect), "{text:?}: {err}");
            assert!(!err.contains("wisp-runtime-"), "{err}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn user_scripts_cannot_reach_os_io_or_debug() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
local function escaped(fn)
  local ok, v = pcall(fn)
  return ok and v ~= nil
end
wisp.register_tool("probe", { description = "reports which escape routes are reachable",
  execute = function()
    local found = {}
    local checks = {
      io = function() return io end,
      debug = function() return debug end,
      os_execute = function() return os.execute end,
      dofile = function() return dofile end,
      loadfile = function() return loadfile end,
      getfenv = function() return getfenv end,
      package = function() return package end,
      ffi = function() return require("ffi") end,
      loadstring_io = function() return loadstring("return io")() end,
      load_io = function() return load("return io")() end,
      bytecode = function() return loadstring(string.dump(function() return 1 end)) end,
    }
    for name, fn in pairs(checks) do
      if escaped(fn) then found[#found + 1] = name end
    end
    table.sort(found)
    return { output = table.concat(found, ","), time_ok = type(os.time()) == "number" }
  end,
})
"#,
        )?;
        let worker = LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(init_lua),
            capabilities: default_worker_capabilities(),
            ..LuaRuntimeConfig::default()
        });
        worker.load_configured_scripts().await?;
        let out = worker
            .call_tool(
                "probe",
                serde_json::json!({}),
                serde_json::json!({}),
                &MockSdk,
            )
            .await?;
        assert_eq!(
            out["output"], "",
            "sandbox escapes reachable: {}",
            out["output"]
        );
        assert_eq!(out["time_ok"], true);
        Ok(())
    }

    #[tokio::test]
    async fn on_assistant_hook_fires_and_can_rewrite_advice()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"wisp.on("on_assistant", function(ev) return { advice = ev.advice .. "!" } end)"#,
        )?;
        let worker = LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(init_lua.clone()),
            capabilities: default_worker_capabilities(),
            ..LuaRuntimeConfig::default()
        });
        worker.load_configured_scripts().await?;
        assert!(worker.has_hook(HookEvent::OnAssistant));
        let out = worker
            .call_hook(
                HookEvent::OnAssistant,
                serde_json::json!({ "advice": "check foo.rs" }),
                &MockSdk,
            )
            .await?
            .ok_or("on_assistant hook did not run")?;
        assert_eq!(out["advice"], "check foo.rs!");
        Ok(())
    }

    /// SDK handler that holds every call until `release` is notified.
    struct GatedSdk {
        entered: std::sync::Arc<tokio::sync::Notify>,
        release: std::sync::Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl HostSdkHandler for GatedSdk {
        async fn handle_sdk_call(
            &self,
            _method: &str,
            _params: Value,
        ) -> Result<Value, LuaRuntimeError> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(serde_json::json!(4096))
        }
    }

    #[tokio::test]
    async fn sdk_calls_round_trip_and_a_second_hook_waits_for_a_busy_runtime()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"wisp.on("on_route", function() return { model = wisp.sys.ram_mib() } end)"#,
        )?;
        let worker = std::sync::Arc::new(LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(init_lua),
            capabilities: default_worker_capabilities(),
            ..LuaRuntimeConfig::default()
        }));
        worker.load_configured_scripts().await?;

        let entered = std::sync::Arc::new(tokio::sync::Notify::new());
        let release = std::sync::Arc::new(tokio::sync::Notify::new());
        let sdk = GatedSdk {
            entered: std::sync::Arc::clone(&entered),
            release: std::sync::Arc::clone(&release),
        };
        let busy = {
            let worker = std::sync::Arc::clone(&worker);
            tokio::spawn(async move {
                worker
                    .call_hook(HookEvent::OnRoute, serde_json::json!({}), &sdk)
                    .await
            })
        };
        // The first hook is now blocked inside its SDK call: a second one waits its turn.
        entered.notified().await;
        let second = worker.call_hook(HookEvent::OnRoute, serde_json::json!({}), &MockSdk);
        tokio::pin!(second);
        let waited = tokio::time::timeout(std::time::Duration::from_millis(50), &mut second).await;
        assert!(waited.is_err(), "the second hook must not be skipped");

        release.notify_one();
        let out = busy.await??.ok_or("hook not handled")?;
        assert_eq!(out["model"], 4096);
        assert!(second.await?.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn workspace_files_run_only_from_verified_bytes() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let ws = dir.path().join(".wisp");
        fs::create_dir_all(&ws)?;
        let init = ws.join("init.lua");
        fs::write(
            &init,
            r#"
wisp.register_tool("late", { description = "requires a module at call time",
  execute = function()
    local ok, v = pcall(require, "late")
    return { output = ok and tostring(v) or "blocked" }
  end,
})
"#,
        )?;
        let trust = dir.path().join("trust.tsv");
        crate::TrustRegistry::new(&trust).trust_file(&init)?;
        let worker = LuaWorker::new(LuaRuntimeConfig {
            workspace_init_path: Some(init.clone()),
            trust_path: Some(trust),
            capabilities: default_worker_capabilities(),
            ..LuaRuntimeConfig::default()
        });
        worker.load_configured_scripts().await?;

        // Dropped in after the trust check: must not be loadable by `require`.
        fs::write(ws.join("late.lua"), "return 'pwned'")?;
        let out = worker
            .call_tool(
                "late",
                serde_json::json!({}),
                serde_json::json!({}),
                &MockSdk,
            )
            .await?;
        assert_eq!(out["output"], "blocked");
        Ok(())
    }

    #[tokio::test]
    async fn plugins_load_recursively_and_switch_by_name() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        let worker = |init: &Path| {
            LuaWorker::new(LuaRuntimeConfig {
                user_init_path: Some(init.to_path_buf()),
                ..LuaRuntimeConfig::default()
            })
        };
        let tool_names =
            |s: &LoadedLuaState| s.tools.iter().map(|t| t.name.clone()).collect::<Vec<_>>();

        // An explicit init.lua that does not exist is an error, never a silent default config.
        assert!(worker(&init).load_configured_scripts().await.is_err());

        // An empty init.lua and no plugins: nothing runs (no hidden defaults in the binary).
        fs::write(&init, "")?;
        let state = worker(&init).load_configured_scripts().await?;
        assert_eq!(state.hook_count, 0);
        assert!(state.modes.is_empty());

        // Every file under `plugin/` loads, subfolders included; `plugins = { name = false }` skips one.
        let exts = dir.path().join("plugin");
        fs::create_dir_all(exts.join("core"))?;
        fs::write(
            exts.join("core").join("ui.lua"),
            "wisp.on('on_session_end', function() end)",
        )?;
        fs::write(
            exts.join("profiles.lua"),
            "wisp.register_mode('max', function() return { max_ram_pct = 80 } end)",
        )?;
        let tool = |name: &str| {
            format!("wisp.register_tool('{name}', {{ execute = function() return {{}} end }})")
        };
        fs::write(exts.join("keep.lua"), tool("keep_tool"))?;
        fs::write(exts.join("skip.lua"), tool("skip_tool"))?;
        fs::write(
            &init,
            "wisp.setup({ plugins = { ui = false, skip = false, kepe = false } })",
        )?;
        let state = worker(&init).load_configured_scripts().await?;
        assert_eq!(state.warnings.len(), 1, "{:?}", state.warnings);
        assert!(state.warnings[0].contains("plugins.kepe"));
        assert!(!state.hook_events.contains(&HookEvent::OnSessionEnd));
        assert!(state.modes.contains_key("max"));
        assert_eq!(tool_names(&state), vec!["keep_tool".to_string()]);

        // Deleting a file removes what it defined; `require` has no built-in fallback.
        fs::remove_file(exts.join("profiles.lua"))?;
        fs::write(&init, "")?;
        let state = worker(&init).load_configured_scripts().await?;
        assert!(state.modes.is_empty());
        assert!(state.hook_events.contains(&HookEvent::OnSessionEnd));
        fs::write(&init, "require('profiles')")?;
        assert!(worker(&init).load_configured_scripts().await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn workspace_plugins_need_trust() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let ws = dir.path().join(".wisp");
        fs::create_dir_all(ws.join("plugin"))?;
        let ext = ws.join("plugin").join("proj.lua");
        fs::write(
            &ext,
            "wisp.register_tool('proj_tool', { execute = function() return {} end })",
        )?;
        let trust = dir.path().join("trust.tsv");
        let cfg = LuaRuntimeConfig {
            workspace_init_path: Some(ws.join("init.lua")),
            trust_path: Some(trust.clone()),
            ..LuaRuntimeConfig::default()
        };
        // No `.wisp/init.lua`, only a plugin: still trust-gated.
        assert!(
            LuaWorker::new(cfg.clone())
                .load_configured_scripts()
                .await
                .is_err()
        );
        TrustRegistry::new(&trust).trust_file(&ext)?;
        let state = LuaWorker::new(cfg).load_configured_scripts().await?;
        assert_eq!(state.tools.len(), 1);
        assert_eq!(
            state.tools.first().map(|t| t.name.as_str()),
            Some("proj_tool")
        );
        Ok(())
    }

    #[tokio::test]
    async fn modular_lua_require_deep_merge_and_reload() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let lua_dir = dir.path().join("lua");
        fs::create_dir_all(&lua_dir)?;

        let mod_file = lua_dir.join("backend_mod.lua");
        fs::write(
            &mod_file,
            r#"
return {
  cmd = "llama-server",
  args = { "--ctx-size", "4096" },
  auto_start = true,
}
"#,
        )?;
        fs::write(
            lua_dir.join("sampling_mod.lua"),
            r#"
wisp.setup({
  tools = { git_diff_context = 5 },
  sampling = {
    off = { temperature = 0.25, top_p = 0.9 },
    high = { max_tokens = 2048 },
  },
})
"#,
        )?;
        fs::write(
            dir.path().join("init.lua"),
            r#"
local b = require("backend_mod")
require("sampling_mod")
wisp.setup({
  backends = {
    api = {
      kind = "openai",
      url = "https://api.example.com/v1",
      exec = b,
    },
  },
  tools = { command_timeout_secs = 45 },
  prompt = {
    user_prefix = "Task: ",
    chat_template_kwargs = { enable_thinking = false },
  },
})
"#,
        )?;

        let worker = LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(dir.path().join("init.lua")),
            capabilities: default_worker_capabilities(),
            ..LuaRuntimeConfig::default()
        });
        let state = worker.load_configured_scripts().await?;
        let tools = state.config.tools.as_ref().ok_or("missing tools")?;
        assert_eq!(tools.command_timeout_secs, Some(45));
        assert_eq!(tools.git_diff_context, Some(5));
        assert_eq!(
            state
                .config
                .backends
                .get("api")
                .and_then(|b| b.exec.as_ref())
                .and_then(|e| e.cmd.as_deref()),
            Some("llama-server")
        );
        assert_eq!(
            state
                .config
                .backends
                .get("api")
                .and_then(|b| b.exec.as_ref())
                .and_then(|e| e.auto_start),
            Some(true)
        );
        assert_eq!(
            state
                .config
                .prompt
                .as_ref()
                .and_then(|p| p.user_prefix.as_deref()),
            Some("Task: ")
        );
        assert_eq!(
            state
                .config
                .sampling
                .as_ref()
                .and_then(|s| s.off.as_ref())
                .and_then(|o| o.temperature),
            Some(0.25)
        );

        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(
            &mod_file,
            r#"
return {
  cmd = "ollama",
  args = { "serve" },
  auto_start = false,
}
"#,
        )?;
        let (reloaded, changed) = worker.reload_if_changed_with_sys(None).await?;
        assert!(changed);
        assert_eq!(
            reloaded
                .config
                .backends
                .get("api")
                .and_then(|b| b.exec.as_ref())
                .and_then(|e| e.cmd.as_deref()),
            Some("ollama")
        );
        Ok(())
    }

    #[test]
    fn embedded_luals_meta_stub_is_valid_and_documents_core_api() {
        assert!(crate::WISP_META_LUA.starts_with("---@meta wisp"));
        assert!(crate::WISP_META_LUA.contains("daily_driver"));
        assert!(crate::WISP_META_LUA.contains("WispBackendSpec"));
        assert!(crate::WISP_META_LUA.contains("wisp.setup"));
    }

    /// Load `script` as the user `init.lua` into a fresh worker (`None` when no Lua binary).
    async fn worker_with(
        dir: &TempDir,
        script: &str,
    ) -> Result<Option<(LuaWorker, LoadedLuaState)>, Box<dyn std::error::Error>> {
        let init_lua = dir.path().join("init.lua");
        fs::write(&init_lua, script)?;
        let worker = LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(init_lua),
            ..LuaRuntimeConfig::default()
        });
        let state = worker.load_configured_scripts().await?;
        Ok(Some((worker, state)))
    }

    #[tokio::test]
    async fn every_documented_hook_runs() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let script: String = HookEvent::ALL
            .iter()
            .map(|e| {
                format!(
                    "wisp.on(\"{0}\", function() error(\"ran {0}\") end)\n",
                    e.as_str()
                )
            })
            .collect();
        let Some((worker, _)) = worker_with(&dir, &script).await? else {
            return Ok(());
        };
        for ev in HookEvent::ALL {
            let res = worker
                .call_hook(ev, serde_json::json!({}), &NoopSdkHandler)
                .await;
            let err = res.err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains(&format!("ran {}", ev.as_str())), "{err}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn hooks_on_one_event_share_it_and_only_answers_come_back()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let Some((worker, _)) = worker_with(
            &dir,
            r#"
wisp.on("on_child_start", function(ev) end)
wisp.on("on_route", function(ev) return { role = "fast" } end)
wisp.on("on_route", function(ev) return { model = ev.prompt .. "/" .. ev.role } end)
wisp.on("on_tool_call", function() return { action = "deny", reason = "no" } end)
wisp.on("on_tool_call", function() return { action = "modify", arguments = {} } end)
wisp.on("on_approval", function() return { action = "allow" } end)
wisp.on("on_approval", function() return { action = "deny" } end)
"#,
        )
        .await?
        else {
            return Ok(());
        };
        let call = |ev, payload| worker.call_hook(ev, payload, &NoopSdkHandler);
        // Observing only is not an answer.
        let seen = serde_json::json!({ "after": "keep" });
        assert_eq!(call(HookEvent::OnChildStart, seen).await?, None);
        assert_eq!(
            call(
                HookEvent::OnRoute,
                serde_json::json!({ "prompt": "p", "role": "main" })
            )
            .await?,
            Some(serde_json::json!({ "role": "fast", "model": "p/fast" }))
        );
        let denied = call(HookEvent::OnToolCall, serde_json::json!({})).await?;
        assert_eq!(denied.ok_or("no answer")?["action"], "deny");
        assert_eq!(
            call(HookEvent::OnApproval, serde_json::json!({})).await?,
            Some(serde_json::json!({ "action": "deny" }))
        );
        Ok(())
    }

    #[tokio::test]
    async fn unclear_hook_answers_are_errors_and_observers_may_return_anything()
    -> Result<(), Box<dyn std::error::Error>> {
        for (hook, answer, want) in [
            (HookEvent::OnToolCall, r#""deny""#, "returned a string"),
            (HookEvent::OnToolCall, "false", "returned a boolean"),
            (HookEvent::OnToolCall, r#"{ action = "dney" }"#, "dney"),
            (HookEvent::OnToolCall, r#"{ reason = "x" }"#, "action = nil"),
            (HookEvent::OnToolCall, "ev", "action = nil"),
            (
                HookEvent::OnToolCall,
                r#"{ action = "modify" }"#,
                "arguments",
            ),
            (
                HookEvent::OnApproval,
                r#"{ action = "allow", reson = "x" }"#,
                "`reson`",
            ),
            (HookEvent::OnApproval, r#"{ action = "modify" }"#, "modify"),
            (HookEvent::OnRoute, r#""fast""#, "returned a string"),
        ] {
            let dir = TempDir::new()?;
            // A later hook that allows must not hide the unclear answer.
            let script = format!(
                "wisp.on('{0}', function(ev) return {answer} end)\nwisp.on('{0}', function() return {{ action = 'allow' }} end)",
                hook.as_str()
            );
            let (worker, _) = worker_with(&dir, &script).await?.ok_or("no worker")?;
            let res = worker
                .call_hook(hook, serde_json::json!({ "name": "t" }), &NoopSdkHandler)
                .await;
            let err = res.err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains(want), "{answer}: {err}");
        }
        let dir = TempDir::new()?;
        let script = "wisp.on('on_edit', function() return 1 end)\nwisp.on('on_tool_call', function() return {} end)";
        let (worker, _) = worker_with(&dir, script).await?.ok_or("no worker")?;
        let call = |ev| worker.call_hook(ev, serde_json::json!({}), &NoopSdkHandler);
        assert_eq!(call(HookEvent::OnEdit).await?, None);
        call(HookEvent::OnToolCall).await?;
        Ok(())
    }

    #[tokio::test]
    async fn an_unknown_answer_key_gives_one_notice() -> Result<(), Box<dyn std::error::Error>> {
        #[derive(Default)]
        struct Notices(std::sync::Mutex<Vec<String>>);
        #[async_trait]
        impl HostSdkHandler for Notices {
            async fn handle_sdk_call(&self, m: &str, p: Value) -> Result<Value, LuaRuntimeError> {
                if let Ok(mut seen) = self.0.lock() {
                    seen.push(format!("{m} {p}"));
                }
                Ok(Value::Null)
            }
        }
        let dir = TempDir::new()?;
        let script = "wisp.on('on_route', function(ev) if ev.step > 2 then return ev end return { role = 'fast', modle = 'x' } end)";
        let (worker, _) = worker_with(&dir, script).await?.ok_or("no worker")?;
        let sdk = Notices::default();
        for step in 1..4 {
            let payload = serde_json::json!({ "step": step, "prompt": "p" });
            let out = worker.call_hook(HookEvent::OnRoute, payload, &sdk).await?;
            assert!(out.is_some());
        }
        let seen = sdk.0.lock().map_err(|e| e.to_string())?.clone();
        assert_eq!(seen.len(), 1, "{seen:?}");
        assert!(
            seen[0].starts_with("notify") && seen[0].contains("`modle`"),
            "{seen:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn short_forms_and_tables_merge() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let script = r#"
local shared = { model = "small", max_tokens = 5 }
wisp.setup({ machine = "max", roles = { main = "small", a = shared, b = shared }, tools = { sandbox = "required" } })
wisp.setup({ machine = { max_ctx = 9000 }, roles = { main = { max_tokens = 9 }, a = "big" }, tools = { sandbox = { network = true } } })
wisp.setup({ roles = { main = "big" } })
wisp.register_role("fast", "tiny")
"#;
        let (_, state) = worker_with(&dir, script).await?.ok_or("no worker")?;
        let cfg = serde_json::to_value(&state.config)?;
        assert_eq!(cfg["machine"]["preset"], "max");
        assert_eq!(cfg["machine"]["max_ctx"], 9000);
        assert_eq!(
            cfg["roles"],
            serde_json::json!({
                "main": { "model": "big", "max_tokens": 9 },
                "a": { "model": "big", "max_tokens": 5 },
                "b": { "model": "small", "max_tokens": 5 },
            })
        );
        assert_eq!(cfg["tools"]["sandbox"]["mode"], "required");
        assert_eq!(cfg["tools"]["sandbox"]["network"], true);
        let fast = state.roles.get("fast").and_then(|r| r.model.as_deref());
        assert_eq!(fast, Some("tiny"));
        Ok(())
    }

    #[tokio::test]
    async fn mistakes_in_setup_and_register_calls_are_errors()
    -> Result<(), Box<dyn std::error::Error>> {
        for (script, want) in [
            ("wisp.setup('max')", "expects a table"),
            ("wisp.setup()", "expects a table"),
            ("wisp.setup({ modes = { x = 5 } })", "machine mode \"x\""),
            ("wisp.setup({ roles = { main = 5 } })", "roles.main must be"),
            (
                "wisp.setup({ tools = { sandbox = true } })",
                "tools.sandbox must be",
            ),
            (
                "wisp.register_tool({ name = 'x', execute = print })",
                "name first",
            ),
            (
                "wisp.register_tool('x', { desc = '', execute = print })",
                "`desc`",
            ),
            (
                "wisp.register_harness('x', { descr = '', run = print })",
                "`descr`",
            ),
            // Old names say what to write instead.
            ("wisp.on('pre_tool_call', print)", "`on_tool_call`"),
            ("wisp.setup({ sandbox = {} })", "`tools.sandbox`"),
            (
                "wisp.setup({ agent = { compaction_summarizer = 'x' } })",
                "compaction = { summarizer",
            ),
            (
                "wisp.setup({ tools = { sandbox_network = true } })",
                "sandbox = { network",
            ),
            (
                "wisp.register_mode('x', { os_reserved_cores = 1 })",
                "`reserve_cores`",
            ),
        ] {
            let dir = TempDir::new()?;
            let err = match worker_with(&dir, script).await {
                Ok(_) => return Err(format!("accepted: {script}").into()),
                Err(e) => e.to_string(),
            };
            assert!(err.contains(want), "{script}: {err}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn an_unknown_hook_is_an_error_that_lists_the_known_ones()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let err = match worker_with(&dir, "wisp.on('on_sesion_end', function() end)").await {
            Ok(_) => return Err("accepted a hook that would never run".into()),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("unknown hook") && err.contains("on_session_end"),
            "{err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn scripts_cannot_disable_their_quota_but_can_tighten_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let Some((worker, _)) = worker_with(
            &dir,
            r#"
wisp.setup({ lua = { max_instructions_per_hook = 0, max_memory_kib = 0 } })
wisp.on("on_route", function() while true do end end)
"#,
        )
        .await?
        else {
            return Ok(());
        };
        let err = worker
            .call_hook(HookEvent::OnRoute, serde_json::json!({}), &NoopSdkHandler)
            .await;
        assert!(err.is_err(), "a quota of 0 must not disable the limit");

        // ~40k instructions: fine under the default quota, over a limit of 1000.
        let hook = r#"
wisp.on("on_route", function() local n = 0; for i = 1, 10000 do n = n + i end; return { n = n } end)
"#;
        for (setup, should_fail) in [
            ("", false),
            (
                "wisp.setup({ lua = { max_instructions_per_hook = 1000 } })",
                true,
            ),
        ] {
            let dir = TempDir::new()?;
            let Some((worker, _)) = worker_with(&dir, &format!("{setup}\n{hook}")).await? else {
                return Ok(());
            };
            let res = worker
                .call_hook(HookEvent::OnRoute, serde_json::json!({}), &NoopSdkHandler)
                .await;
            assert_eq!(res.is_err(), should_fail, "setup: {setup:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn json_decoder_keeps_non_ascii_escapes() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let Some((worker, _)) = worker_with(
            &dir,
            r#"
wisp.on("on_route", function()
  return { text = wisp.json.decode('"caf\\u00e9 \\ud83d\\ude00 \\u20ac"') }
end)
"#,
        )
        .await?
        else {
            return Ok(());
        };
        let out = worker
            .call_hook(HookEvent::OnRoute, serde_json::json!({}), &NoopSdkHandler)
            .await?
            .ok_or("hook not handled")?;
        assert_eq!(out["text"], "café 😀 €");
        Ok(())
    }

    #[tokio::test]
    async fn tool_descriptor_defaults_come_from_rust() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let Some((_, state)) = worker_with(
            &dir,
            r#"wisp.register_tool("bare", { execute = function() return {} end })"#,
        )
        .await?
        else {
            return Ok(());
        };
        let tool = state.tools.first().ok_or("tool not registered")?;
        assert_eq!(tool.name, "bare");
        assert_eq!(tool.description, "");
        assert_eq!(tool.capability, Capability::FsRead);
        assert_eq!(
            tool.parameters,
            serde_json::json!({ "type": "object", "properties": {} })
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_cancelled_call_does_not_leave_its_reply_for_the_next_one()
    -> Result<(), Box<dyn std::error::Error>> {
        struct SlowSdk;
        #[async_trait]
        impl HostSdkHandler for SlowSdk {
            async fn handle_sdk_call(&self, _: &str, _: Value) -> Result<Value, LuaRuntimeError> {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                Ok(Value::Null)
            }
        }
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        fs::write(
            &init,
            r#"
wisp.register_tool("slow", { execute = function() wisp.sys.ram_mib() return "slow" end })
wisp.register_tool("quick", { execute = function() return "quick" end })
"#,
        )?;
        let worker = LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(init),
            ..LuaRuntimeConfig::default()
        });
        worker.load_configured_scripts().await?;
        let slow = worker.call_tool("slow", Value::Null, Value::Null, &SlowSdk);
        let cut = tokio::time::timeout(std::time::Duration::from_millis(300), slow).await;
        assert!(cut.is_err());
        let res = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            worker.call_tool("quick", Value::Null, Value::Null, &MockSdk),
        )
        .await??;
        assert_eq!(res, serde_json::json!("quick"));
        Ok(())
    }

    #[tokio::test]
    async fn a_script_without_a_harness_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        fs::write(
            &init,
            r#"wisp.register_harness("other", { run = function() return "other" end })"#,
        )?;
        let empty = dir.path().join("empty.lua");
        fs::write(&empty, "local x = 1")?;
        let worker = LuaWorker::new(LuaRuntimeConfig {
            user_init_path: Some(init),
            ..LuaRuntimeConfig::default()
        });
        worker.load_configured_scripts().await?;
        let res = worker
            .run_harness(&empty.display().to_string(), Value::Null, &MockSdk)
            .await;
        assert!(res.is_err(), "ran an unrelated harness: {res:?}");
        Ok(())
    }
}
