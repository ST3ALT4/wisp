//! Pure safe Rust `/usr/bin/luajit` NDJSON worker and bidirectional Host SDK bridge.

mod paths;
mod process;
mod state;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::SystemTime;

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

use self::paths::{collect_script_mtimes, resolve_script_paths, trusted_source};
use self::process::{
    WorkerProcess, read_bounded_line, required_capability_for_sdk, spawn_lua_worker,
};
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

/// Pure safe Rust manager for a `taskset`-pinned `luajit` worker process.
pub struct LuaWorker {
    runtime_cfg: LuaRuntimeConfig,
    hook_mask: AtomicU32,
    /// Instruction quota sent with each `load`: the host config, or `wisp.setup({ sandbox })`.
    max_instructions: AtomicU32,
    /// Heap quota (KiB) sent with each `load`, chosen like `max_instructions`.
    max_memory_kib: AtomicUsize,
    inner: Mutex<Option<WorkerProcess>>,
    /// The last `load` request that worked, replayed when a killed or crashed worker is replaced
    /// so its successor has the same hooks, tools and harnesses.
    last_load: Mutex<Option<Value>>,
    loaded: Mutex<LoadedLuaState>,
    loaded_mtimes: Mutex<Vec<(PathBuf, Option<SystemTime>)>>,
}

impl LuaWorker {
    /// Create a new lazy Lua worker manager (spawns `luajit` only when scripts exist or are requested).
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
        if resolved.scripts.is_empty() {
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
            "package_paths": resolved.package_paths,
            "sources": resolved.sources,
            "locked_dirs": resolved.locked_dirs,
            "sys_info": sys_info.unwrap_or_default(),
            "max_instructions": self.max_instructions.load(Ordering::Relaxed),
            "max_memory_kib": self.max_memory_kib.load(Ordering::Relaxed),
        });
        let noop = NoopSdkHandler;
        let mut state = parse_loaded_state(&self.exec_worker_op(req.clone(), &noop).await?)?;
        // The worker enforces quotas but never sets them: limits from `wisp.setup({ sandbox })`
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

    /// Quotas for the next load: positive `sandbox` overrides from `config`, else the host's.
    fn quotas_for(&self, config: &LuaConfigOverrides) -> (u32, usize) {
        let sb = config.sandbox.as_ref();
        (
            sb.and_then(|s| s.max_instructions_per_hook)
                .filter(|n| *n > 0)
                .unwrap_or(self.runtime_cfg.max_instructions_per_hook),
            sb.and_then(|s| s.max_memory_kib)
                .filter(|n| *n > 0)
                .unwrap_or(self.runtime_cfg.max_memory_kib),
        )
    }

    /// Reload scripts only when their filesystem paths or modification times changed.
    pub async fn reload_if_changed(&self) -> Result<(LoadedLuaState, bool), LuaRuntimeError> {
        self.reload_if_changed_with_sys(None).await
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

    /// Invoke any registered Lua hook handlers for `event`, returning `Some(modified)` if handled.
    pub async fn call_hook(
        &self,
        event: HookEvent,
        payload: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Option<Value>, LuaRuntimeError> {
        if !self.has_hook(event) {
            return Ok(None);
        }
        let req = serde_json::json!({
            "op": "call_hook",
            "event": event.as_str(),
            "payload": payload,
        });
        let res = self.exec_worker_op(req, sdk).await?;
        if res.get("handled").and_then(Value::as_bool) == Some(true) {
            Ok(Some(res.get("result").cloned().unwrap_or(Value::Null)))
        } else {
            Ok(None)
        }
    }

    /// Like [`Self::call_hook`], but returns `Ok(None)` without waiting when the worker is busy
    /// (e.g. the call comes from a Lua tool or harness whose SDK request is still in flight,
    /// where waiting for the worker would deadlock).
    pub async fn try_call_hook(
        &self,
        event: HookEvent,
        payload: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Option<Value>, LuaRuntimeError> {
        if !self.has_hook(event) {
            return Ok(None);
        }
        let Ok(guard) = self.inner.try_lock() else {
            return Ok(None);
        };
        let req = serde_json::json!({
            "op": "call_hook",
            "event": event.as_str(),
            "payload": payload,
        });
        let res = self.exec_with_guard(guard, req, sdk).await?;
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
        mut guard: tokio::sync::MutexGuard<'_, Option<WorkerProcess>>,
        req: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Value, LuaRuntimeError> {
        let line = serde_json::to_string(&req)
            .map_err(|e| LuaRuntimeError::Runtime(format!("JSON encode error: {e}")))?;
        // The process leaves the slot while it works and returns only after answering. If this
        // future is dropped mid-call (the client went away) or the protocol breaks, the process
        // is killed with it; otherwise its late reply would answer the next caller.
        let mut proc = match guard.take() {
            Some(p) => p,
            None => self.start_worker(&req).await?,
        };
        let answer = self.exchange(&mut proc, &line, sdk).await?;
        *guard = Some(proc);
        answer.map_err(LuaRuntimeError::Runtime)
    }

    /// Start a worker process; unless `req` itself loads scripts, load the last ones again.
    async fn start_worker(&self, req: &Value) -> Result<WorkerProcess, LuaRuntimeError> {
        let mut proc = spawn_lua_worker(&self.runtime_cfg)?;
        proc.send_runtime().await?;
        if req["op"] != "load"
            && let Some(load) = self.last_load.lock().await.clone()
        {
            self.exchange(&mut proc, &load.to_string(), &NoopSdkHandler)
                .await?
                .map_err(LuaRuntimeError::Runtime)?;
        }
        Ok(proc)
    }

    /// Send one request and serve its SDK calls until the worker answers. The outer error means
    /// the process is unusable; the inner one is a Lua error it reported itself.
    async fn exchange(
        &self,
        proc: &mut WorkerProcess,
        line: &str,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Result<Value, String>, LuaRuntimeError> {
        write_ndjson_line(&mut proc.stdin, line).await?;
        loop {
            let reply_line = read_bounded_line(&mut proc.stdout).await?;
            let msg: Value = serde_json::from_str(&reply_line).map_err(|e| {
                LuaRuntimeError::Runtime(format!("invalid JSON from Lua worker: {e}"))
            })?;

            if msg.get("sdk_rpc").is_some() {
                let method = msg
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let params = msg.get("params").cloned().unwrap_or(Value::Null);

                let cap_check = required_capability_for_sdk(&method, &params);
                let sdk_res = match cap_check {
                    Some(cap) if !self.runtime_cfg.capabilities.allows(cap) => {
                        Err(LuaRuntimeError::PermissionDenied(cap))
                    }
                    _ => sdk.handle_sdk_call(&method, params).await,
                };

                let reply = match sdk_res {
                    Ok(val) => serde_json::json!({ "ok": true, "result": val }),
                    Err(err) => serde_json::json!({ "ok": false, "error": err.to_string() }),
                };
                let reply_str = serde_json::to_string(&reply)
                    .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
                write_ndjson_line(&mut proc.stdin, &reply_str).await?;
                continue;
            }

            if msg.get("done").and_then(Value::as_bool) == Some(true) {
                if msg.get("ok").and_then(Value::as_bool) == Some(true) {
                    return Ok(Ok(msg.get("result").cloned().unwrap_or(Value::Null)));
                }
                let err_msg = msg
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Lua runtime error");
                return Ok(Err(err_msg.to_string()));
            }
        }
    }
}

async fn write_ndjson_line(
    stdin: &mut tokio::process::ChildStdin,
    line: &str,
) -> Result<(), LuaRuntimeError> {
    stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
    stdin
        .write_all(b"\n")
        .await
        .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
    stdin
        .flush()
        .await
        .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
    Ok(())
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

    use super::process::find_lua_binary;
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
        if find_lua_binary().is_none() {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.register_mode("gaming", function(sys)
  return {
    description = "Leaves half of physical cores and 25% RAM free for gaming",
    os_reserved_cores = math.max(2, math.floor(sys.physical_cores / 2)),
    min_avail_ram_mib = math.floor(sys.total_ram_mib / 4),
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

wisp.register_tool({
  name = "echo_tool",
  description = "Echoes input",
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
        assert!(!worker.has_hook(HookEvent::PreToolCall));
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
            Some(&serde_json::json!("small"))
        );
        let gaming = state
            .modes
            .get("gaming")
            .ok_or("expected gaming mode registered")?;
        assert_eq!(
            gaming.description.as_deref(),
            Some("Leaves half of physical cores and 25% RAM free for gaming")
        );
        assert_eq!(gaming.os_reserved_cores, Some(4));
        assert_eq!(gaming.min_avail_ram_mib, Some(4096));
        assert_eq!(gaming.max_ram_pct, Some(55));
        assert_eq!(gaming.nice_level, Some(15));
        assert_eq!(gaming.concurrency_gate.as_deref(), Some("mutual_exclusion"));

        let (_, changed) = worker.reload_if_changed().await?;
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
        if find_lua_binary().is_none() {
            return Ok(());
        }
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
        if find_lua_binary().is_none() {
            return Ok(());
        }
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
local function escaped(fn)
  local ok, v = pcall(fn)
  return ok and v ~= nil
end
wisp.register_tool({
  name = "probe",
  description = "reports which escape routes are reachable",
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
    async fn workspace_files_run_only_from_verified_bytes() -> Result<(), Box<dyn std::error::Error>>
    {
        if find_lua_binary().is_none() {
            return Ok(());
        }
        let dir = TempDir::new()?;
        let ws = dir.path().join(".wisp");
        fs::create_dir_all(&ws)?;
        let init = ws.join("init.lua");
        fs::write(
            &init,
            r#"
wisp.register_tool({
  name = "late",
  description = "requires a module at call time",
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
    async fn modular_lua_require_deep_merge_and_reload() -> Result<(), Box<dyn std::error::Error>> {
        if find_lua_binary().is_none() {
            return Ok(());
        }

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
        let (reloaded, changed) = worker.reload_if_changed().await?;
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
        if find_lua_binary().is_none() {
            return Ok(None);
        }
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
                    "wisp.on(\"{0}\", function() return \"{0}\" end)\n",
                    e.as_str()
                )
            })
            .collect();
        let Some((worker, _)) = worker_with(&dir, &script).await? else {
            return Ok(());
        };
        for ev in HookEvent::ALL {
            let out = worker
                .call_hook(ev, serde_json::json!({}), &NoopSdkHandler)
                .await?;
            assert_eq!(out, Some(serde_json::json!(ev.as_str())));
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
wisp.on("pre_tool_call", function() return { action = "deny", reason = "no" } end)
wisp.on("pre_tool_call", function() return { action = "modify" } end)
wisp.on("on_approval", function() return false end)
wisp.on("on_approval", function() return "allow" end)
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
        let denied = call(HookEvent::PreToolCall, serde_json::json!({})).await?;
        assert_eq!(denied.ok_or("no answer")?["action"], "deny");
        assert_eq!(
            call(HookEvent::OnApproval, serde_json::json!({})).await?,
            Some(serde_json::json!(false))
        );
        Ok(())
    }

    #[tokio::test]
    async fn renamed_and_unknown_names_are_errors_that_name_the_fix()
    -> Result<(), Box<dyn std::error::Error>> {
        for (script, want) in [
            (
                "wisp.setup({ profile = 'eco', resources = {} })",
                vec![
                    "`profile` is now `machine = ",
                    "`resources` is now `machine = {",
                ],
            ),
            (
                "wisp.setup({ roles = { advisor = { model = 'm', on = { 'ask' } } } })",
                vec![
                    "`roles.advisor` is now `roles.assistant`",
                    "`roles.advisor.on` is now",
                ],
            ),
            (
                "wisp.register_role('fast', { lifeline = 'idle_ttl', idle_ttl_secs = 5 })",
                vec!["`roles.fast.after`", "`roles.fast.keep_warm_secs`"],
            ),
            (
                "wisp.on('on_advice', function() end)",
                vec!["renamed to \"on_assistant\""],
            ),
            (
                "wisp.on('on_sesion_end', function() end)",
                vec!["unknown hook", "on_session_end"],
            ),
        ] {
            let dir = TempDir::new()?;
            let err = match worker_with(&dir, script).await {
                Ok(None) => return Ok(()),
                Ok(Some(_)) => return Err(format!("accepted: {script}").into()),
                Err(e) => e.to_string(),
            };
            for w in want {
                assert!(err.contains(w), "{script}: {err}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn scripts_cannot_disable_their_quota_but_can_tighten_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let Some((worker, _)) = worker_with(
            &dir,
            r#"
wisp.setup({ sandbox = { max_instructions_per_hook = 0, max_memory_kib = 0 } })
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
                "wisp.setup({ sandbox = { max_instructions_per_hook = 1000 } })",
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
            r#"wisp.register_tool({ name = "bare", execute = function() return {} end })"#,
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
        if find_lua_binary().is_none() {
            return Ok(());
        }
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        fs::write(
            &init,
            r#"
wisp.register_tool({ name = "slow", execute = function() wisp.sys.ram_mib() return "slow" end })
wisp.register_tool({ name = "quick", execute = function() return "quick" end })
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
        if find_lua_binary().is_none() {
            return Ok(());
        }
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
