//! Parsing loaded Lua extension descriptors and computing hook bitmasks.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use super::LoadedLuaState;
use crate::renames::{explain_renamed, renamed};
use crate::{
    HarnessDescriptor, HookEvent, LuaConfigOverrides, LuaModeSpec, LuaRoleSpec, LuaRuntimeError,
    LuaToolDescriptor,
};

fn load_error(msg: String) -> LuaRuntimeError {
    LuaRuntimeError::Runtime(explain_renamed(msg))
}

pub(super) fn compute_hook_mask(events: &BTreeSet<HookEvent>) -> u32 {
    events.iter().fold(0u32, |acc, ev| acc | ev.bit())
}

/// Hooks that have callbacks. An unknown name is an error: such a hook would never run.
fn parse_hook_events(val: &Value) -> Result<BTreeSet<HookEvent>, LuaRuntimeError> {
    let names = val
        .get("registered_hooks")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str);
    names
        .map(|name| {
            HookEvent::from_name(name).ok_or_else(|| {
                let known: Vec<_> = HookEvent::ALL.iter().map(|e| e.as_str()).collect();
                let known = known.join(", ");
                let hint = renamed(name)
                    .map_or_else(String::new, |new| format!("`{name}` is now called {new}: "));
                LuaRuntimeError::Runtime(format!(
                    "{hint}wisp.on(\"{name}\"): unknown hook (hooks: {known})"
                ))
            })
        })
        .collect()
}

pub(super) fn parse_loaded_state(val: &Value) -> Result<LoadedLuaState, LuaRuntimeError> {
    let config: LuaConfigOverrides = val
        .get("config")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| load_error(format!("invalid wisp.setup config: {e}")))?
        .unwrap_or_default();

    let hook_count = val
        .get("hook_count")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);

    let hook_events = parse_hook_events(val)?;

    let tools: Vec<LuaToolDescriptor> = val
        .get("tools")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| load_error(format!("invalid Lua tool descriptor: {e}")))?
        .unwrap_or_default();

    let harnesses: Vec<HarnessDescriptor> = val
        .get("harnesses")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| load_error(format!("invalid Lua harness descriptor: {e}")))?
        .unwrap_or_default();

    let mut roles = BTreeMap::new();
    if let Some(extra_roles) = val
        .get("roles")
        .cloned()
        .map(serde_json::from_value::<BTreeMap<String, LuaRoleSpec>>)
        .transpose()
        .map_err(|e| load_error(format!("invalid Lua role descriptor: {e}")))?
    {
        for (name, spec) in extra_roles {
            roles.insert(name, spec);
        }
    }

    // The worker already merged every `setup({ modes })` and `register_mode` call.
    let modes: BTreeMap<String, LuaModeSpec> = val
        .get("modes")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| load_error(format!("invalid Lua mode descriptor: {e}")))?
        .unwrap_or_default();

    let warnings = val
        .get("warnings")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|w| w.as_str().map(str::to_string))
        .collect();

    Ok(LoadedLuaState {
        config,
        hook_count,
        hook_events,
        tools,
        harnesses,
        roles,
        modes,
        warnings,
    })
}
