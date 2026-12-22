//! `luajit` child worker process spawning, bounded NDJSON I/O, and capability gating.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::{Capability, LuaRuntimeConfig, LuaRuntimeError};

/// Embedded pure-Lua runtime bootstrapper and Host SDK.
const WISP_RUNTIME_LUA: &str = include_str!("../wisp_runtime.lua");

/// Maximum NDJSON line size accepted from the Lua worker (1 MiB).
const MAX_LUA_LINE_BYTES: usize = 1024 * 1024;

static WORKER_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(super) struct WorkerProcess {
    pub(super) _child: Child,
    pub(super) stdin: ChildStdin,
    pub(super) stdout: BufReader<ChildStdout>,
    pub(super) bootstrap_path: PathBuf,
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        let _ = self._child.start_kill();
        let _ = fs::remove_file(&self.bootstrap_path);
    }
}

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

pub(super) async fn read_bounded_line(
    reader: &mut BufReader<ChildStdout>,
) -> Result<String, LuaRuntimeError> {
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

pub(super) fn spawn_lua_worker(cfg: &LuaRuntimeConfig) -> Result<WorkerProcess, LuaRuntimeError> {
    let lua_bin = find_lua_binary().ok_or_else(|| {
        LuaRuntimeError::Runtime(
            "no 'luajit' or 'lua' binary found in PATH; install luajit (it runs init.lua)"
                .to_string(),
        )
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

pub(super) fn find_lua_binary() -> Option<PathBuf> {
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
