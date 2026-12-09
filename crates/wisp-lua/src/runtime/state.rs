//! Parsing loaded Lua extension descriptors and computing hook bitmasks.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use super::LoadedLuaState;
use crate::{
    HarnessDescriptor, HookEvent, LuaConfigOverrides, LuaModeSpec, LuaRoleSpec, LuaRuntimeError,
    LuaToolDescriptor,
};

pub(super) fn compute_hook_mask(events: &BTreeSet<HookEvent>) -> u32 {
    events.iter().fold(0u32, |acc, ev| acc | ev.bit())
}

pub(super) fn parse_loaded_state(val: &Value) -> Result<LoadedLuaState, LuaRuntimeError> {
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

    let mut modes = config.modes.clone();
    if let Some(extra_modes) = val
        .get("modes")
        .cloned()
        .map(serde_json::from_value::<BTreeMap<String, LuaModeSpec>>)
        .transpose()
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid Lua mode descriptor: {e}")))?
    {
        for (name, spec) in extra_modes {
            let key = name.to_ascii_lowercase();
            modes
                .entry(key)
                .and_modify(|existing| merge_lua_mode_spec(existing, &spec))
                .or_insert(spec);
        }
    }

    Ok(LoadedLuaState {
        config,
        hook_count,
        hook_events,
        tools,
        harnesses,
        roles,
        modes,
    })
}

fn merge_lua_mode_spec(dst: &mut LuaModeSpec, src: &LuaModeSpec) {
    if src.description.is_some() {
        dst.description = src.description.clone();
    }
    if src.os_reserved_cores.is_some() {
        dst.os_reserved_cores = src.os_reserved_cores;
    }
    if src.min_avail_ram_mib.is_some() {
        dst.min_avail_ram_mib = src.min_avail_ram_mib;
    }
    if src.max_ram_pct.is_some() {
        dst.max_ram_pct = src.max_ram_pct;
    }
    if src.max_threads.is_some() {
        dst.max_threads = src.max_threads;
    }
    if src.max_ctx_cap.is_some() {
        dst.max_ctx_cap = src.max_ctx_cap;
    }
    if src.nice_level.is_some() {
        dst.nice_level = src.nice_level;
    }
    if src.daemon_worker_threads.is_some() {
        dst.daemon_worker_threads = src.daemon_worker_threads;
    }
    if src.concurrency_gate.is_some() {
        dst.concurrency_gate = src.concurrency_gate.clone();
    }
}
