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
            modes.insert(name.to_ascii_lowercase(), spec);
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
