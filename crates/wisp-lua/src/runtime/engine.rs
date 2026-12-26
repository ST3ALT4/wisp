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
//!
//! A hook that runs every few instructions stops a job that is over its quota or whose caller has
//! gone. Once it trips it raises on every instruction, so `pcall` cannot keep the script going.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Duration;

use mlua::{Function, HookTriggers, Lua, Value as LuaValue, VmState};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::convert::{install_array_metatable, json_to_lua, lua_to_json};
use crate::{Capability, LuaRuntimeError};

/// Embedded pure-Lua runtime bootstrapper and Host SDK.
const WISP_RUNTIME_LUA: &str = include_str!("../wisp_runtime.lua");

/// Instructions between two looks at the quota and at whether the caller is still there.
const CHECK_EVERY: u32 = 1000;

/// Longest wait for a cancelled job to end before its thread is given up. Only a single long
/// call into a C function (a slow pattern match) can take that long.
const STOP_GRACE: Duration = Duration::from_secs(2);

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
type JobResult = oneshot::Receiver<Result<Value, String>>;

/// SDK channel of the job that is running now (`None` between jobs).
type CurrentSdk = Rc<RefCell<Option<mpsc::Sender<SdkCall>>>>;

/// Decides when the running job has to stop.
#[derive(Default)]
struct Guard {
    sdk: CurrentSdk,
    /// Instruction quota of the running callback (`0` = none) and what it is called in errors.
    limit: Cell<u32>,
    what: RefCell<String>,
    used: Cell<u32>,
    /// Why the job was stopped; it cannot continue after this.
    stopped: RefCell<Option<String>>,
}

impl Guard {
    /// Count `step` more instructions; the reason when the job has to stop.
    fn check(&self, step: u32) -> Option<String> {
        // The caller drops its end of the SDK channel when it stops waiting.
        if self.sdk.borrow().as_ref().is_some_and(|tx| tx.is_closed()) {
            return Some("Lua script stopped: the request was cancelled".to_string());
        }
        let limit = self.limit.get();
        self.used.set(self.used.get().saturating_add(step));
        (limit > 0 && self.used.get() >= limit)
            .then(|| format!("Lua instruction quota exceeded in {}", self.what.borrow()))
    }
}

/// Look at `guard` every `step` instructions, in every coroutine.
fn arm(lua: &Lua, guard: &Rc<Guard>, step: u32) -> mlua::Result<()> {
    let guard = Rc::clone(guard);
    let every = |n| HookTriggers::new().every_nth_instruction(n);
    lua.set_global_hook(every(step), move |lua, _| {
        let Some(why) = guard.check(step) else {
            return Ok(VmState::Continue);
        };
        let error = mlua::Error::runtime(&why);
        guard.stopped.replace(Some(why.clone()));
        lua.set_global_hook(every(1), move |_, _| Err(mlua::Error::runtime(&why)))?;
        Err(error)
    })
}

/// Remove the hook `arm` set.
fn disarm(lua: &Lua) {
    lua.remove_global_hook();
    lua.remove_hook();
}

/// Handle to the running Lua thread; dropping it ends the thread after its current job.
pub(super) struct LuaEngine {
    jobs: SyncSender<Job>,
    /// Result of the job that runs now. Still set after a cancelled call, until the job ended.
    running: Option<JobResult>,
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
            Ok(Ok(())) => Ok(Self {
                jobs: jobs_tx,
                running: None,
            }),
            Ok(Err(e)) => Err(LuaRuntimeError::Runtime(format!(
                "Lua runtime failed to start: {e}"
            ))),
            Err(_) => Err(LuaRuntimeError::Runtime(
                "Lua thread exited during start-up".to_string(),
            )),
        }
    }

    /// Wait for a cancelled job to end. `false` when it does not, or the thread is gone: the
    /// engine is then of no use.
    pub(super) async fn settle(&mut self) -> bool {
        let Some(done) = self.running.as_mut() else {
            return true;
        };
        let ended = matches!(tokio::time::timeout(STOP_GRACE, done).await, Ok(Ok(_)));
        if ended {
            self.running = None;
        }
        ended
    }

    /// Wait for the result of the submitted job (the outer error: the thread is gone).
    pub(super) async fn result(&mut self) -> Result<Result<Value, String>, LuaRuntimeError> {
        let gone = || LuaRuntimeError::Runtime("Lua runtime exited unexpectedly".to_string());
        let res = self.running.as_mut().ok_or_else(gone)?.await;
        self.running = None;
        res.map_err(|_| gone())
    }

    /// Queue `req`; SDK calls arrive on the returned receiver, the result through
    /// [`Self::result`]. Dropping the receiver early cancels the job.
    pub(super) fn submit(
        &mut self,
        req: Value,
    ) -> Result<mpsc::Receiver<SdkCall>, LuaRuntimeError> {
        let (sdk_tx, sdk_rx) = mpsc::channel(1);
        let (done_tx, done_rx) = oneshot::channel();
        self.jobs
            .try_send(Job {
                req,
                sdk_tx,
                done: done_tx,
            })
            .map_err(|_| LuaRuntimeError::Runtime("Lua runtime is not running".to_string()))?;
        self.running = Some(done_rx);
        Ok(sdk_rx)
    }
}

fn run_thread(jobs: Receiver<Job>, ready: oneshot::Sender<Result<(), String>>) {
    let lua = Lua::new();
    let guard = Rc::<Guard>::default();
    let handle = match init(&lua, &guard) {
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
        guard.sdk.replace(Some(job.sdk_tx));
        let res = run_job(&lua, &handle, &guard, &job.req);
        guard.sdk.replace(None);
        // The caller may have stopped waiting (its future was dropped); nothing to report.
        let _ = job.done.send(res);
    }
}

/// Install the host functions, run the runtime script, and return its request handler.
fn init(lua: &Lua, guard: &Rc<Guard>) -> mlua::Result<Function> {
    install_array_metatable(lua)?;
    let host = lua.create_table()?;

    let current = Rc::clone(&guard.sdk);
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

    // Instruction quota of one callback: `set_quota(instructions, name)`.
    let quota = Rc::clone(guard);
    host.set(
        "set_quota",
        lua.create_function(move |lua, (limit, what): (u32, String)| {
            quota.limit.set(limit);
            quota.used.set(0);
            quota.what.replace(what);
            arm(lua, &quota, limit.clamp(1, CHECK_EVERY))
        })?,
    )?;
    let quota = Rc::clone(guard);
    host.set(
        "clear_quota",
        lua.create_function(move |_, ()| {
            quota.limit.set(0);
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
fn run_job(lua: &Lua, handle: &Function, guard: &Rc<Guard>, req: &Value) -> Result<Value, String> {
    let arg = json_to_lua(lua, req).map_err(|e| e.to_string())?;
    guard.limit.set(0);
    guard.stopped.replace(None);
    arm(lua, guard, CHECK_EVERY).map_err(|e| e.to_string())?;
    let answer = handle.call::<(bool, LuaValue)>(arg);
    disarm(lua);
    if let Some(why) = guard.stopped.take() {
        return Err(why);
    }
    let (ok, out) = answer.map_err(|e| e.to_string())?;
    if ok {
        lua_to_json(&out).map_err(|e| e.to_string())
    } else {
        Err(match out {
            LuaValue::String(s) => s.to_string_lossy(),
            _ => "unknown Lua runtime error".to_string(),
        })
    }
}

/// Every capability an SDK call needs (none = always allowed).
pub(super) fn required_capabilities_for_sdk(method: &str, params: &Value) -> &'static [Capability] {
    match method {
        "infer" | "erase_slot" | "child_release" | "models_unload" => &[Capability::Infer],
        "ide_snapshot" | "ide_approve" | "ide_reload" => &[Capability::IdeRpc],
        // The editor writes the file when the diff is accepted.
        "ide_propose_diff" => &[Capability::IdeRpc, Capability::FsWrite],
        "verify_run" => &[Capability::Shell],
        "http_get" => &[Capability::Net],
        "tool" => match params.get("name").and_then(Value::as_str) {
            Some("edit_file" | "write_file") => &[Capability::FsWrite],
            Some("run_command") => &[Capability::Shell],
            _ => &[Capability::FsRead],
        },
        _ => &[],
    }
}

/// An SDK call as scripts write it, for errors.
pub(super) fn sdk_call_name(method: &str, params: &Value) -> String {
    match method {
        "tool" => format!(
            "wisp.tool(\"{}\")",
            params["name"].as_str().unwrap_or_default()
        ),
        "erase_slot" => "wisp.llama.erase_slot".to_string(),
        other => format!("wisp.{}", other.replacen('_', ".", 1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_calls_map_to_their_capabilities() {
        let none = Value::Null;
        let write = serde_json::json!({ "name": "write_file" });
        for (method, params, want) in [
            ("http_get", &none, &[Capability::Net][..]),
            ("verify_run", &none, &[Capability::Shell]),
            ("tool", &write, &[Capability::FsWrite]),
            (
                "ide_propose_diff",
                &none,
                &[Capability::IdeRpc, Capability::FsWrite],
            ),
            ("sys_info", &none, &[]),
        ] {
            assert_eq!(
                required_capabilities_for_sdk(method, params),
                want,
                "{method}"
            );
        }
    }
}
