//! In-process LuaJIT (`mlua`) runtime on its own OS thread.
//!
//! The `Lua` state never leaves the `wisp-lua` thread. The async side sends one [`Job`] at a
//! time over a bounded channel; while a job runs, the native `__wisp_host.rpc` function hands
//! Host SDK calls back to the async side over a bounded channel (capacity 1, one call pending
//! at a time, like the old stdio pipe) and blocks the Lua thread until the reply arrives.
//!
//! Values cross the boundary as `serde_json::Value` converted straight to and from Lua tables
//! (see `convert.rs`), so there is no JSON text and no process start-up. The thread inherits
//! the daemon's CPU affinity (the daemon itself runs pinned to the harness cores).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use mlua::{Function, HookTriggers, Lua, Value as LuaValue, VmState};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::convert::{install_array_metatable, json_to_lua, lua_to_json};
use crate::{Capability, LuaRuntimeError};

/// Embedded pure-Lua runtime bootstrapper and Host SDK.
const WISP_RUNTIME_LUA: &str = include_str!("../wisp_runtime.lua");

/// One Host SDK call made by Lua while a job runs.
pub(super) struct SdkCall {
    /// SDK method name (`infer`, `tool`, ...).
    pub(super) method: String,
    /// Call parameters.
    pub(super) params: Value,
    /// Where the result goes (`Err` = message raised as a Lua error).
    pub(super) reply: oneshot::Sender<Result<Value, String>>,
}

/// One request for the runtime (`load`, `call_hook`, `call_tool`, `run_harness`).
struct Job {
    req: Value,
    sdk_tx: mpsc::Sender<SdkCall>,
    done: oneshot::Sender<Result<Value, String>>,
}

/// Where a job's result arrives (`Err` = the Lua error message).
pub(super) type JobResult = oneshot::Receiver<Result<Value, String>>;

/// SDK channel of the job that is running now (`None` between jobs).
type CurrentSdk = Rc<RefCell<Option<mpsc::Sender<SdkCall>>>>;

/// Handle to the running Lua thread; dropping it ends the thread after its current job.
pub(super) struct LuaEngine {
    jobs: SyncSender<Job>,
}

impl LuaEngine {
    /// Start the Lua thread and load the runtime.
    pub(super) async fn start() -> Result<Self, LuaRuntimeError> {
        let (jobs_tx, jobs_rx) = sync_channel::<Job>(1);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), String>>();
        std::thread::Builder::new()
            .name("wisp-lua".to_string())
            .spawn(move || run_thread(jobs_rx, ready_tx))
            .map_err(|e| LuaRuntimeError::Io(format!("failed starting the Lua thread: {e}")))?;
        match ready_rx.await {
            Ok(Ok(())) => Ok(Self { jobs: jobs_tx }),
            Ok(Err(e)) => Err(LuaRuntimeError::Runtime(format!(
                "Lua runtime failed to start: {e}"
            ))),
            Err(_) => Err(LuaRuntimeError::Runtime(
                "Lua thread exited during start-up".to_string(),
            )),
        }
    }

    /// Queue `req`; SDK calls arrive on the returned receiver, the result on `done`.
    pub(super) fn submit(
        &self,
        req: Value,
    ) -> Result<(mpsc::Receiver<SdkCall>, JobResult), LuaRuntimeError> {
        let (sdk_tx, sdk_rx) = mpsc::channel(1);
        let (done_tx, done_rx) = oneshot::channel();
        self.jobs
            .try_send(Job {
                req,
                sdk_tx,
                done: done_tx,
            })
            .map_err(|_| LuaRuntimeError::Runtime("Lua runtime is not running".to_string()))?;
        Ok((sdk_rx, done_rx))
    }
}

fn run_thread(jobs: Receiver<Job>, ready: oneshot::Sender<Result<(), String>>) {
    let lua = Lua::new();
    let current: CurrentSdk = Rc::default();
    let handle = match init(&lua, Rc::clone(&current)) {
        Ok(h) => h,
        Err(e) => {
            // Nobody is left to tell if the starter gave up; the thread just ends.
            let _ = ready.send(Err(e.to_string()));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    while let Ok(job) = jobs.recv() {
        current.replace(Some(job.sdk_tx));
        let res = run_job(&lua, &handle, &job.req);
        current.replace(None);
        // A quota hook left behind by an aborted call must not hit the next job.
        lua.remove_hook();
        // The caller may have stopped waiting (its future was dropped); nothing to report.
        let _ = job.done.send(res);
    }
}

/// Install the host functions, run the runtime script, and return its request handler.
fn init(lua: &Lua, current: CurrentSdk) -> mlua::Result<Function> {
    install_array_metatable(lua)?;
    let host = lua.create_table()?;

    host.set(
        "rpc",
        lua.create_function(move |lua, (method, params): (String, LuaValue)| {
            let params = lua_to_json(&params)?;
            let tx = current.borrow().clone().ok_or_else(|| {
                mlua::Error::runtime(format!("SDK call `{method}` outside a host request"))
            })?;
            let gone = || mlua::Error::runtime(format!("host went away during SDK call: {method}"));
            let (reply_tx, reply_rx) = oneshot::channel();
            tx.blocking_send(SdkCall {
                method: method.clone(),
                params,
                reply: reply_tx,
            })
            .map_err(|_| gone())?;
            match reply_rx.blocking_recv() {
                Ok(Ok(v)) => json_to_lua(lua, &v),
                Ok(Err(e)) => Err(mlua::Error::runtime(e)),
                Err(_) => Err(gone()),
            }
        })?,
    )?;

    // Instruction quota (the `debug` library is not loaded in a safe state, so the runtime
    // arms and clears mlua's hook through these instead of `debug.sethook`).
    host.set(
        "set_quota",
        lua.create_function(|lua, n: u32| {
            if n == 0 {
                lua.remove_hook();
                return Ok(());
            }
            lua.set_hook(HookTriggers::new().every_nth_instruction(n), |_, _| {
                Err::<VmState, _>(mlua::Error::runtime("Lua instruction quota exceeded"))
            })
        })?,
    )?;
    host.set(
        "clear_quota",
        lua.create_function(|lua, ()| {
            lua.remove_hook();
            Ok(())
        })?,
    )?;

    // `wisp.json.encode` / `wisp.json.decode` for scripts.
    host.set(
        "json_encode",
        lua.create_function(|_, v: LuaValue| {
            serde_json::to_string(&lua_to_json(&v)?)
                .map_err(|e| mlua::Error::runtime(format!("json.encode: {e}")))
        })?,
    )?;
    host.set(
        "json_decode",
        lua.create_function(|lua, raw: mlua::LuaString| {
            let v: Value = serde_json::from_slice(&raw.as_bytes())
                .map_err(|e| mlua::Error::runtime(format!("json.decode: {e}")))?;
            json_to_lua(lua, &v)
        })?,
    )?;

    lua.globals().set("__wisp_host", host)?;
    lua.load(WISP_RUNTIME_LUA)
        .set_name("=wisp_runtime")
        .exec()?;
    lua.globals().get::<Function>("__wisp_handle")
}

/// Run one request through `__wisp_handle`, which returns `(ok, result_or_message)`.
fn run_job(lua: &Lua, handle: &Function, req: &Value) -> Result<Value, String> {
    let arg = json_to_lua(lua, req).map_err(|e| e.to_string())?;
    let (ok, out): (bool, LuaValue) = handle.call(arg).map_err(|e| e.to_string())?;
    if ok {
        lua_to_json(&out).map_err(|e| e.to_string())
    } else {
        Err(match out {
            LuaValue::String(s) => s.to_string_lossy(),
            _ => "unknown Lua runtime error".to_string(),
        })
    }
}

/// Capability an SDK call needs (`None` = always allowed).
pub(super) fn required_capability_for_sdk(method: &str, params: &Value) -> Option<Capability> {
    match method {
        "infer" | "erase_slot" | "child_run" | "child_release" | "models_unload" => {
            Some(Capability::Infer)
        }
        "ide_snapshot" | "ide_propose_diff" | "ide_approve" | "ide_reload" => {
            Some(Capability::IdeRpc)
        }
        "verify_run" => Some(Capability::Shell),
        "http_get" => Some(Capability::Net),
        "tool" => match params.get("name").and_then(Value::as_str) {
            Some("edit_file" | "write_file") => Some(Capability::FsWrite),
            Some("run_command") => Some(Capability::Shell),
            _ => Some(Capability::FsRead),
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_calls_map_to_their_capability() {
        let none = Value::Null;
        assert_eq!(
            required_capability_for_sdk("http_get", &none),
            Some(Capability::Net)
        );
        assert_eq!(
            required_capability_for_sdk("verify_run", &none),
            Some(Capability::Shell)
        );
        assert_eq!(
            required_capability_for_sdk("tool", &serde_json::json!({"name": "write_file"})),
            Some(Capability::FsWrite)
        );
        assert_eq!(required_capability_for_sdk("ram_mib", &none), None);
    }
}
