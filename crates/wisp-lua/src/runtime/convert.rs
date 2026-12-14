//! `serde_json::Value` <-> Lua value conversion for the in-process runtime.
//!
//! The rules mirror the JSON codec the out-of-process worker used, so hooks see and return
//! exactly what they did over the pipe: JSON `null` becomes `nil`, arrays carry the
//! `{ __is_array = true }` metatable (so an empty array stays an array on the way back), a
//! table is an array when it has that metatable or its keys are exactly `1..n`, object keys
//! are stringified, and values JSON cannot hold (functions, NaN, coroutines) become `null`.

use mlua::{Lua, Table, Value as LuaValue};
use serde_json::{Map, Number, Value};

/// Deepest table nesting converted back to JSON (guards against self-referencing tables).
const MAX_DEPTH: usize = 128;

/// Registry key of the shared `{ __is_array = true }` metatable.
const ARRAY_MT_KEY: &str = "wisp.array_mt";

/// Create (once) the shared array metatable.
pub(super) fn install_array_metatable(lua: &Lua) -> mlua::Result<()> {
    let mt = lua.create_table()?;
    mt.raw_set("__is_array", true)?;
    lua.set_named_registry_value(ARRAY_MT_KEY, mt)
}

/// Convert a JSON value into a Lua value.
pub(super) fn json_to_lua(lua: &Lua, value: &Value) -> mlua::Result<LuaValue> {
    Ok(match value {
        Value::Null => LuaValue::Nil,
        Value::Bool(b) => LuaValue::Boolean(*b),
        Value::Number(n) => match n.as_i64() {
            Some(i) => LuaValue::Integer(i),
            None => LuaValue::Number(n.as_f64().unwrap_or(0.0)),
        },
        Value::String(s) => LuaValue::String(lua.create_string(s)?),
        Value::Array(items) => {
            let t = lua.create_table_with_capacity(items.len(), 0)?;
            for (i, item) in items.iter().enumerate() {
                t.raw_set(i + 1, json_to_lua(lua, item)?)?;
            }
            let mt: Table = lua.named_registry_value(ARRAY_MT_KEY)?;
            t.set_metatable(Some(mt))?;
            LuaValue::Table(t)
        }
        Value::Object(map) => {
            let t = lua.create_table_with_capacity(0, map.len())?;
            for (k, v) in map {
                t.raw_set(k.as_str(), json_to_lua(lua, v)?)?;
            }
            LuaValue::Table(t)
        }
    })
}

/// Convert a Lua value into JSON.
pub(super) fn lua_to_json(value: &LuaValue) -> mlua::Result<Value> {
    to_json(value, 0)
}

fn to_json(value: &LuaValue, depth: usize) -> mlua::Result<Value> {
    Ok(match value {
        LuaValue::Nil => Value::Null,
        LuaValue::Boolean(b) => Value::Bool(*b),
        LuaValue::Integer(i) => Value::Number((*i).into()),
        LuaValue::Number(f) => number(*f),
        LuaValue::String(s) => Value::String(s.to_string_lossy()),
        LuaValue::Table(t) => {
            if depth >= MAX_DEPTH {
                return Err(mlua::Error::runtime(format!(
                    "value nested deeper than {MAX_DEPTH} tables (a table that contains itself?)"
                )));
            }
            table_to_json(t, depth + 1)?
        }
        _ => Value::Null,
    })
}

/// LuaJIT numbers are doubles: whole ones go out as integers, like `tostring` printed them.
fn number(f: f64) -> Value {
    if !f.is_finite() {
        return Value::Null;
    }
    // 2^53: every whole double below it is an exact integer.
    if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 {
        return Value::Number((f as i64).into());
    }
    Number::from_f64(f).map_or(Value::Null, Value::Number)
}

fn table_to_json(t: &Table, depth: usize) -> mlua::Result<Value> {
    let marked = t
        .metatable()
        .map(|mt| mt.raw_get::<bool>("__is_array").unwrap_or(false))
        .unwrap_or(false);
    if marked {
        let n = t.raw_len();
        let mut out = Vec::with_capacity(n);
        for i in 1..=n {
            out.push(to_json(&t.raw_get::<LuaValue>(i)?, depth)?);
        }
        return Ok(Value::Array(out));
    }

    // Keys exactly `1..n` (and at least one): an array. Anything else: an object.
    let mut entries: Vec<(LuaValue, LuaValue)> = Vec::new();
    let mut max_idx = 0usize;
    let mut all_indices = true;
    for pair in t.pairs::<LuaValue, LuaValue>() {
        let (k, v) = pair?;
        match index_of(&k) {
            Some(i) => max_idx = max_idx.max(i),
            None => all_indices = false,
        }
        entries.push((k, v));
    }
    if all_indices && !entries.is_empty() && max_idx == entries.len() {
        let mut out = vec![Value::Null; max_idx];
        for (k, v) in &entries {
            if let Some(i) = index_of(k) {
                out[i - 1] = to_json(v, depth)?;
            }
        }
        return Ok(Value::Array(out));
    }

    let mut map = Map::with_capacity(entries.len());
    for (k, v) in &entries {
        let key = match k {
            LuaValue::String(s) => s.to_string_lossy(),
            LuaValue::Integer(i) => i.to_string(),
            LuaValue::Number(f) => match number(*f) {
                Value::Number(n) => n.to_string(),
                _ => continue,
            },
            // Only string and number keys are kept (same as the old encoder).
            _ => continue,
        };
        map.insert(key, to_json(v, depth)?);
    }
    Ok(Value::Object(map))
}

/// A positive whole-number key as a 1-based index.
fn index_of(k: &LuaValue) -> Option<usize> {
    match k {
        LuaValue::Integer(i) if *i >= 1 => usize::try_from(*i).ok(),
        LuaValue::Number(f) if *f >= 1.0 && f.fract() == 0.0 && *f < 9_007_199_254_740_992.0 => {
            usize::try_from(*f as i64).ok()
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn roundtrip(lua: &Lua, v: &Value) -> mlua::Result<Value> {
        lua_to_json(&json_to_lua(lua, v)?)
    }

    #[test]
    fn json_round_trips_through_lua() -> Result<(), Box<dyn std::error::Error>> {
        let lua = Lua::new();
        install_array_metatable(&lua)?;
        let v = json!({
            "s": "héllo", "i": 3, "f": 1.5, "b": true,
            "arr": [1, "two", { "k": [] }], "empty_arr": [], "empty_obj": {}
        });
        assert_eq!(roundtrip(&lua, &v)?, v);
        // `null` inside an object is dropped (it is `nil` in Lua), like the old codec.
        assert_eq!(
            roundtrip(&lua, &json!({ "a": null, "b": 1 }))?,
            json!({ "b": 1 })
        );
        Ok(())
    }

    #[test]
    fn lua_tables_follow_the_old_encoder_rules() -> Result<(), Box<dyn std::error::Error>> {
        let lua = Lua::new();
        install_array_metatable(&lua)?;
        let v: LuaValue = lua
            .load(
                r#"return {
                    seq = { "a", "b" },
                    sparse = { [1] = "a", [3] = "c" },
                    mixed = { "a", x = 1 },
                    empty = {},
                    whole = 3.0,
                    nan = 0/0,
                    fn = function() end,
                }"#,
            )
            .eval()?;
        let out = lua_to_json(&v)?;
        assert_eq!(out["seq"], json!(["a", "b"]));
        assert_eq!(out["sparse"], json!({ "1": "a", "3": "c" }));
        assert_eq!(out["mixed"], json!({ "1": "a", "x": 1 }));
        assert_eq!(out["empty"], json!({}));
        assert_eq!(out["whole"], json!(3));
        assert_eq!(out["nan"], Value::Null);
        assert_eq!(out["fn"], Value::Null);
        Ok(())
    }

    #[test]
    fn self_referencing_tables_are_an_error_not_a_hang() -> Result<(), Box<dyn std::error::Error>> {
        let lua = Lua::new();
        let v: LuaValue = lua.load("local t = {}; t.self = t; return t").eval()?;
        assert!(lua_to_json(&v).is_err());
        Ok(())
    }
}
