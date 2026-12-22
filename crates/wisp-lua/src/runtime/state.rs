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

/// Renamed `wisp.setup` / `wisp.register_role` fields: `(section, old, new)`. A role section is
/// `roles.<name>`, written `roles.*`.
const RENAMED: &[(&str, &str, &str)] = &[
    ("", "profile", "machine = \"<preset>\""),
    ("", "resources", "machine = { ... }"),
    ("machine", "os_reserved_cores", "reserve_cores"),
    ("machine", "min_avail_ram_mib", "keep_free_ram_mib"),
    ("roles", "advisor", "assistant"),
    ("roles.*", "lifeline", "after"),
    ("roles.*", "idle_ttl_secs", "keep_warm_secs"),
    ("roles.*", "on", "when"),
];

/// Fail when the config still uses renamed fields, naming every replacement at once.
fn reject_renamed_fields(val: &Value) -> Result<(), LuaRuntimeError> {
    let mut found = Vec::new();
    let mut check = |section: &str, path: &str, table: Option<&Value>| {
        let Some(Value::Object(map)) = table else {
            return;
        };
        for (s, old, new) in RENAMED {
            if *s == section && map.contains_key(*old) {
                found.push(format!("`{path}{old}` is now `{path}{new}`"));
            }
        }
    };
    let config = val.get("config");
    let section = |name: &str| config.and_then(|c| c.get(name));
    check("", "", config);
    check("machine", "machine.", section("machine"));
    check("roles", "roles.", section("roles"));
    for roles in [section("roles"), val.get("roles")] {
        for (name, role) in roles.and_then(Value::as_object).into_iter().flatten() {
            check("roles.*", &format!("roles.{name}."), Some(role));
        }
    }
    if found.is_empty() {
        return Ok(());
    }
    Err(LuaRuntimeError::Runtime(format!(
        "renamed settings: {}",
        found.join("; ")
    )))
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
                let hint = if name == "on_advice" {
                    "it was renamed to \"on_assistant\"".to_string()
                } else {
                    let known: Vec<_> = HookEvent::ALL.iter().map(|e| e.as_str()).collect();
                    format!("hooks: {}", known.join(", "))
                };
                LuaRuntimeError::Runtime(format!("wisp.on(\"{name}\"): unknown hook ({hint})"))
            })
        })
        .collect()
}

pub(super) fn parse_loaded_state(val: &Value) -> Result<LoadedLuaState, LuaRuntimeError> {
    reject_renamed_fields(val)?;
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

    let hook_events = parse_hook_events(val)?;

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

    let mut roles = BTreeMap::new();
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

    // The worker already merged every `setup({ modes })` and `register_mode` call.
    let modes: BTreeMap<String, LuaModeSpec> = val
        .get("modes")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| LuaRuntimeError::Runtime(format!("invalid Lua mode descriptor: {e}")))?
        .unwrap_or_default();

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
