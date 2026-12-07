//! Pure safe Rust `/usr/bin/luajit` NDJSON worker and bidirectional Host SDK bridge.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::SystemTime;

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::{
    Capability, CapabilitySet, HarnessDescriptor, HookEvent, LuaConfigOverrides, LuaRoleSpec,
    LuaRuntimeConfig, LuaRuntimeError, LuaToolDescriptor, TrustRegistry,
};

/// Embedded pure-Lua runtime bootstrapper and Host SDK.
const WISP_RUNTIME_LUA: &str = include_str!("wisp_runtime.lua");

/// Maximum NDJSON line size accepted from the Lua worker (1 MiB).
const MAX_LUA_LINE_BYTES: usize = 1024 * 1024;

static WORKER_COUNTER: AtomicU64 = AtomicU64::new(1);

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
    /// Named custom child/subagent roles (`setup.orchestrator.roles` + `wisp.register_role`).
    pub roles: BTreeMap<String, LuaRoleSpec>,
}

/// Host SDK callbacks exposed to Lua tools and custom harnesses (`wisp.infer`, `wisp.tool`, etc.).
#[async_trait]
pub trait HostSdkHandler: Send + Sync {
    /// Handle one SDK RPC (`infer`, `tool`, `nvim_snapshot`, `nvim_propose_diff`, `truncate`, `estimate_tokens`, `ram_mib`, `cpus`, `erase_slot`, `emit`).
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
    inner: Mutex<Option<WorkerProcess>>,
    loaded: Mutex<LoadedLuaState>,
    loaded_mtimes: Mutex<Vec<(PathBuf, Option<SystemTime>)>>,
}

struct WorkerProcess {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    bootstrap_path: PathBuf,
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        let _ = self._child.start_kill();
        let _ = fs::remove_file(&self.bootstrap_path);
    }
}

impl LuaWorker {
    /// Create a new lazy Lua worker manager (spawns `luajit` only when scripts exist or are requested).
    #[must_use]
    pub fn new(runtime_cfg: LuaRuntimeConfig) -> Self {
        Self {
            runtime_cfg,
            hook_mask: AtomicU32::new(0),
            inner: Mutex::new(None),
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
        let scripts = self.resolve_script_paths()?;
        let mtimes = collect_script_mtimes(&scripts);
        if scripts.is_empty() {
            let empty = LoadedLuaState::default();
            self.hook_mask.store(0, Ordering::Relaxed);
            *self.loaded.lock().await = empty.clone();
            *self.loaded_mtimes.lock().await = mtimes;
            return Ok(empty);
        }

        let req = serde_json::json!({
            "op": "load",
            "scripts": scripts,
            "max_instructions": self.runtime_cfg.max_instructions_per_hook,
            "max_memory_kib": self.runtime_cfg.max_memory_kib,
        });
        let noop = NoopSdkHandler;
        let res = self.exec_worker_op(req, &noop).await?;
        let state = parse_loaded_state(&res)?;
        let mask = compute_hook_mask(&state.hook_events);
        self.hook_mask.store(mask, Ordering::Relaxed);
        *self.loaded.lock().await = state.clone();
        *self.loaded_mtimes.lock().await = mtimes;
        Ok(state)
    }

    /// Reload scripts only when their filesystem paths or modification times changed.
    pub async fn reload_if_changed(&self) -> Result<(LoadedLuaState, bool), LuaRuntimeError> {
        let scripts = self.resolve_script_paths()?;
        let mtimes = collect_script_mtimes(&scripts);
        if *self.loaded_mtimes.lock().await == mtimes {
            let cached = self.loaded.lock().await.clone();
            return Ok((cached, false));
        }
        let refreshed = self.load_configured_scripts().await?;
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
                    TrustRegistry::new(trust_file).verify_trusted(candidate_path)?;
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
            "ctx": ctx,
        });
        self.exec_worker_op(req, sdk).await
    }

    fn resolve_script_paths(&self) -> Result<Vec<String>, LuaRuntimeError> {
        let mut scripts = Vec::new();
        if let Some(user_path) = &self.runtime_cfg.user_init_path
            && user_path.is_file()
        {
            scripts.push(user_path.display().to_string());
        }
        if let Some(ws_path) = &self.runtime_cfg.workspace_init_path
            && ws_path.is_file()
        {
            if let Some(trust_file) = &self.runtime_cfg.trust_path {
                TrustRegistry::new(trust_file).verify_trusted(ws_path)?;
            } else {
                return Err(LuaRuntimeError::UntrustedWorkspaceScript(
                    ws_path.display().to_string(),
                ));
            }
            scripts.push(ws_path.display().to_string());
        }
        Ok(scripts)
    }

    async fn exec_worker_op(
        &self,
        req: Value,
        sdk: &dyn HostSdkHandler,
    ) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.inner.lock().await;
        if guard.is_none() {
            *guard = Some(spawn_lua_worker(&self.runtime_cfg)?);
        }
        let proc = guard
            .as_mut()
            .ok_or_else(|| LuaRuntimeError::Runtime("missing Lua worker process".to_string()))?;

        let line = serde_json::to_string(&req)
            .map_err(|e| LuaRuntimeError::Runtime(format!("JSON encode error: {e}")))?;
        if let Err(e) = proc.stdin.write_all(line.as_bytes()).await {
            *guard = None;
            return Err(LuaRuntimeError::Io(e.to_string()));
        }
        if let Err(e) = proc.stdin.write_all(b"\n").await {
            *guard = None;
            return Err(LuaRuntimeError::Io(e.to_string()));
        }
        if let Err(e) = proc.stdin.flush().await {
            *guard = None;
            return Err(LuaRuntimeError::Io(e.to_string()));
        }

        loop {
            let reply_line = match read_bounded_line(&mut proc.stdout).await {
                Ok(l) => l,
                Err(err) => {
                    *guard = None;
                    return Err(err);
                }
            };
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
                proc.stdin
                    .write_all(reply_str.as_bytes())
                    .await
                    .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
                proc.stdin
                    .write_all(b"\n")
                    .await
                    .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
                proc.stdin
                    .flush()
                    .await
                    .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
                continue;
            }

            if msg.get("done").and_then(Value::as_bool) == Some(true) {
                if msg.get("ok").and_then(Value::as_bool) == Some(true) {
                    return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
                }
                let err_msg = msg
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Lua runtime error");
                return Err(LuaRuntimeError::Runtime(err_msg.to_string()));
            }
        }
    }
}

/// Build default capability set allowing safe read, IDE/Neovim RPC, and local inference.
#[must_use]
pub fn default_worker_capabilities() -> CapabilitySet {
    CapabilitySet::from_iter_caps([Capability::FsRead, Capability::IdeRpc, Capability::Infer])
}

fn required_capability_for_sdk(method: &str, params: &Value) -> Option<Capability> {
    match method {
        "infer" | "erase_slot" | "child_run" | "child_release" | "models_unload" => {
            Some(Capability::Infer)
        }
        "nvim_snapshot" | "nvim_propose_diff" | "nvim_approve" | "nvim_reload" | "ide_snapshot"
        | "ide_propose_diff" | "ide_approve" | "ide_reload" => Some(Capability::IdeRpc),
        "verify_run" => Some(Capability::Shell),
        "tool" => match params.get("name").and_then(Value::as_str) {
            Some("edit_file") => Some(Capability::FsWrite),
            Some("run_command") => Some(Capability::Shell),
            _ => Some(Capability::FsRead),
        },
        _ => None,
    }
}

fn collect_script_mtimes(scripts: &[String]) -> Vec<(PathBuf, Option<SystemTime>)> {
    scripts
        .iter()
        .map(|raw| {
            let path = PathBuf::from(raw);
            let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
            (path, mtime)
        })
        .collect()
}

fn compute_hook_mask(events: &BTreeSet<HookEvent>) -> u32 {
    events.iter().fold(0u32, |acc, ev| acc | ev.bit())
}

async fn read_bounded_line(reader: &mut BufReader<ChildStdout>) -> Result<String, LuaRuntimeError> {
    let mut buf = Vec::new();
    let n = reader
        .read_until(b'\n', &mut buf)
        .await
        .map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
    if n == 0 {
        return Err(LuaRuntimeError::Runtime(
            "Lua worker exited unexpectedly".to_string(),
        ));
    }
    if buf.len() > MAX_LUA_LINE_BYTES {
        return Err(LuaRuntimeError::Runtime(format!(
            "Lua worker line exceeded {MAX_LUA_LINE_BYTES} bytes"
        )));
    }
    String::from_utf8(buf)
        .map(|s| s.trim_end_matches(['\r', '\n']).to_string())
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid UTF-8 from Lua worker: {e}")))
}

fn spawn_lua_worker(cfg: &LuaRuntimeConfig) -> Result<WorkerProcess, LuaRuntimeError> {
    let lua_bin = find_lua_binary().ok_or_else(|| {
        LuaRuntimeError::Runtime("no 'luajit' or 'lua' binary found in PATH".to_string())
    })?;

    let seq = WORKER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let bootstrap_path =
        std::env::temp_dir().join(format!("wisp-runtime-{}-{seq}.lua", std::process::id()));
    fs::write(&bootstrap_path, WISP_RUNTIME_LUA)
        .map_err(|e| LuaRuntimeError::Io(format!("failed writing runtime bootstrap: {e}")))?;

    let mut cmd = build_lua_pinned_command(&lua_bin, &cfg.harness_cpus);
    cmd.arg(&bootstrap_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let mut child = cmd
        .spawn()
        .map_err(|e| LuaRuntimeError::Io(format!("failed spawning Lua worker: {e}")))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| LuaRuntimeError::Runtime("Lua worker stdin unavailable".to_string()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| LuaRuntimeError::Runtime("Lua worker stdout unavailable".to_string()))?;

    Ok(WorkerProcess {
        _child: child,
        stdin,
        stdout: BufReader::new(stdout),
        bootstrap_path,
    })
}

fn build_lua_pinned_command(lua_bin: &Path, harness_cpus: &[usize]) -> Command {
    #[cfg(target_os = "linux")]
    {
        if !harness_cpus.is_empty() && find_binary_in_path("taskset").is_some() {
            let cpu_list: String = harness_cpus
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let mut cmd = Command::new("taskset");
            cmd.arg("-c").arg(cpu_list).arg(lua_bin);
            return cmd;
        }
    }
    let _ = harness_cpus;
    Command::new(lua_bin)
}

fn find_lua_binary() -> Option<PathBuf> {
    find_binary_in_path("luajit").or_else(|| find_binary_in_path("lua"))
}

fn find_binary_in_path(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn parse_loaded_state(val: &Value) -> Result<LoadedLuaState, LuaRuntimeError> {
    let config: LuaConfigOverrides = val
        .get("config")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid wisp.setup config: {e}")))?
        .unwrap_or_default();

    let hook_count = val
        .get("hook_count")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);

    let hook_events: BTreeSet<HookEvent> = val
        .get("registered_hooks")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .filter_map(HookEvent::from_name)
                .collect()
        })
        .unwrap_or_default();

    let tools: Vec<LuaToolDescriptor> = val
        .get("tools")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid Lua tool descriptor: {e}")))?
        .unwrap_or_default();

    let harnesses: Vec<HarnessDescriptor> = val
        .get("harnesses")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid Lua harness descriptor: {e}")))?
        .unwrap_or_default();

    let mut roles = config
        .orchestrator
        .as_ref()
        .map(|o| o.roles.clone())
        .unwrap_or_default();
    if let Some(extra_roles) = val
        .get("roles")
        .cloned()
        .map(serde_json::from_value::<BTreeMap<String, LuaRoleSpec>>)
        .transpose()
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid Lua role descriptor: {e}")))?
    {
        for (name, spec) in extra_roles {
            roles.insert(name, spec);
        }
    }

    Ok(LoadedLuaState {
        config,
        hook_count,
        hook_events,
        tools,
        harnesses,
        roles,
    })
}

/// Wrapper sharing a [`LuaWorker`] safely across tasks.
pub type SharedLuaWorker = Arc<LuaWorker>;

#[cfg(test)]
mod tests {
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
wisp.setup({
  warmup = "ping",
  llama = { port = 8095, lazy_mode = true, extra_args = { "--jinja" } }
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
        let state = worker.load_configured_scripts().await?;
        assert_eq!(state.hook_count, 1);
        assert!(worker.has_hook(HookEvent::OnRoute));
        assert!(!worker.has_hook(HookEvent::OnChildDone));
        assert!(!worker.has_hook(HookEvent::PreToolCall));
        assert_eq!(state.tools.len(), 1);
        assert_eq!(state.harnesses.len(), 1);
        assert_eq!(state.config.warmup.as_deref(), Some("ping"));
        assert_eq!(state.config.llama.as_ref().and_then(|l| l.port), Some(8095));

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
}
