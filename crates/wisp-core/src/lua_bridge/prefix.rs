//! `on_prefix`: Lua edits the static start of the prompt (system text, project instructions,
//! tool descriptions) before it is sent and cached.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use wisp_lua::HookEvent;
use wisp_lua::runtime::{LuaWorker, NoopSdkHandler};

use crate::error::CoreError;

/// What the prefix is for, as the hook sees it.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct PrefixTarget<'a> {
    /// `"run"` (the agent, also `wisp chat` and `wisp warm`) or `"ask"`.
    pub(crate) kind: &'static str,
    /// Session working directory.
    pub(crate) cwd: &'a str,
    /// Main's model name.
    pub(crate) model: &'a str,
    /// Context window in tokens.
    pub(crate) ctx: u32,
    /// Plan mode.
    pub(crate) read_only: bool,
}

/// The parts of a prefix that Lua may change. `instructions` follows `system` in the prompt.
#[derive(Debug, Clone, Default)]
pub(crate) struct PrefixParts {
    pub(crate) system: String,
    pub(crate) instructions: String,
    pub(crate) tools: Vec<Value>,
}

/// What the hook may change about one tool. The Rust code relies on the parameters.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolAnswer {
    description: Option<String>,
}

/// Let `on_prefix` edit `parts`. On an error `parts` is unchanged.
///
/// SDK calls are unavailable: the hook also runs for warm-ups, which have no session, and must
/// answer the same there as in the run that follows.
pub(crate) async fn apply_prefix_hook(
    worker: &LuaWorker,
    target: PrefixTarget<'_>,
    parts: &mut PrefixParts,
) -> Result<(), CoreError> {
    if !worker.has_hook(HookEvent::OnPrefix) {
        return Ok(());
    }
    let described: serde_json::Map<String, Value> = parts
        .tools
        .iter()
        .filter_map(|t| {
            let f = &t["function"];
            let name = f["name"].as_str()?.to_string();
            Some((name, serde_json::json!({ "description": f["description"] })))
        })
        .collect();
    let mut event = serde_json::to_value(target)?;
    event["system"] = parts.system.as_str().into();
    event["instructions"] = parts.instructions.as_str().into();
    event["tools"] = described.into();
    let Some(answer) = worker
        .call_hook(HookEvent::OnPrefix, event.clone(), &NoopSdkHandler)
        .await?
    else {
        return Ok(());
    };

    // Lua reports a misspelled field through the SDK, which is missing here. `return ev` is fine.
    if let Some(unknown) = answer
        .as_object()
        .and_then(|a| a.keys().find(|k| event.get(k).is_none()))
    {
        return Err(CoreError::Config(format!(
            "unknown field `{unknown}` in the answer (use {})",
            HookEvent::OnPrefix.answer_fields().join(", ")
        )));
    }
    let bad = |field: &str, e: serde_json::Error| CoreError::Config(format!("{field}: {e}"));
    let text = |field: &str| match answer.get(field) {
        Some(v) => Option::<String>::deserialize(v).map_err(|e| bad(field, e)),
        None => Ok(None),
    };
    let (system, instructions) = (text("system")?, text("instructions")?);
    let mut described = BTreeMap::new();
    // An empty Lua table arrives as an empty list.
    if let Some(tools) = answer
        .get("tools")
        .filter(|t| !t.as_array().is_some_and(Vec::is_empty))
    {
        described =
            BTreeMap::<String, ToolAnswer>::deserialize(tools).map_err(|e| bad("tools", e))?;
    }

    if let Some(system) = system {
        parts.system = system;
    }
    if let Some(instructions) = instructions {
        parts.instructions = instructions;
    }
    // A tool that is not offered this time (plan mode, small models) is skipped.
    for tool in &mut parts.tools {
        let function = &mut tool["function"];
        if let Some(description) = function["name"]
            .as_str()
            .and_then(|name| described.remove(name))
            .and_then(|answer| answer.description)
        {
            function["description"] = description.into();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::config::WispConfig;

    async fn run_hooks(lua: &str) -> Result<(PrefixParts, Result<(), CoreError>), CoreError> {
        let dir = TempDir::new()?;
        let init = dir.path().join("init.lua");
        std::fs::write(&init, lua)?;
        let mut cfg = WispConfig::baseline();
        cfg.sandbox.init_path = Some(init);
        let worker = LuaWorker::new(super::super::build_lua_runtime_config(&cfg, None, true));
        worker.load_configured_scripts_with_sys(None).await?;
        let tool = |name: &str| {
            serde_json::json!({
                "type": "function",
                "function": { "name": name, "description": "old", "parameters": { "type": "object" } }
            })
        };
        let mut parts = PrefixParts {
            system: "BASE".to_string(),
            instructions: "RULES".to_string(),
            tools: vec![tool("read_file"), tool("run_command")],
        };
        let target = PrefixTarget {
            kind: "run",
            cwd: "/ws",
            model: "coder",
            ctx: 8192,
            read_only: false,
        };
        let done = apply_prefix_hook(&worker, target, &mut parts).await;
        Ok((parts, done))
    }

    #[tokio::test]
    async fn hooks_edit_every_part_and_build_on_each_other() -> Result<(), CoreError> {
        let (parts, done) = run_hooks(
            r#"
wisp.on("on_prefix", function(ev)
  return {
    system = ev.instructions .. "|" .. ev.system .. "|" .. ev.kind .. ev.model .. ev.ctx,
    instructions = "",
    tools = { run_command = { description = "first" }, not_offered = { description = "x" } },
  }
end)
wisp.on("on_prefix", function(ev)
  assert(ev.tools.run_command.description == "first")
  return {
    system = ev.system .. "|second" .. ev.instructions,
    tools = { read_file = { description = "was " .. ev.tools.read_file.description } },
  }
end)
"#,
        )
        .await?;
        done?;
        assert_eq!(parts.system, "RULES|BASE|runcoder8192|second");
        assert_eq!(parts.instructions, "");
        assert_eq!(parts.tools[0]["function"]["description"], "was old");
        assert_eq!(parts.tools[1]["function"]["description"], "first");
        assert_eq!(
            parts.tools[1]["function"]["parameters"]["type"], "object",
            "parameters stay"
        );
        Ok(())
    }

    #[tokio::test]
    async fn returning_the_event_or_an_empty_table_changes_nothing() -> Result<(), CoreError> {
        for lua in [
            r#"wisp.on("on_prefix", function(ev) return ev end)"#,
            r#"wisp.on("on_prefix", function() return { tools = {} } end)"#,
            r#"wisp.on("on_prefix", function() end)"#,
        ] {
            let (parts, done) = run_hooks(lua).await?;
            done?;
            assert_eq!(parts.system, "BASE", "{lua}");
            assert_eq!(parts.instructions, "RULES", "{lua}");
            assert_eq!(parts.tools[0]["function"]["description"], "old", "{lua}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_wrong_answer_is_an_error_and_changes_nothing() -> Result<(), CoreError> {
        for answer in [
            r#"{ system = "x", tools = { read_file = { parameters = {} } } }"#,
            r#"{ system = "x", tools = { read_file = "text" } }"#,
            r#"{ system = {} }"#,
            r#"{ sytem = "x" }"#,
            r#"{ system = wisp.sys.info() }"#,
        ] {
            let lua = format!(r#"wisp.on("on_prefix", function() return {answer} end)"#);
            let (parts, done) = run_hooks(&lua).await?;
            assert!(done.is_err(), "{answer}");
            assert_eq!(parts.system, "BASE", "{answer}");
        }
        Ok(())
    }
}
