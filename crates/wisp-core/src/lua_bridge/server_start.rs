//! `on_server_start`: Lua chooses the flags of a model server once wisp knows where it will run.

use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use wisp_lua::runtime::{LuaWorker, NoopSdkHandler};
use wisp_lua::{HookEvent, LlamaOverrides, LuaRuntimeConfig, LuaSpeculativeSpec};

use super::limits::{at_least, in_range};
use super::roles::{apply_llama, speculative_from_spec};
use crate::config::{BackendConfig, LlamaServerConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::llamacpp::{ServerStart, ServerTuner};

/// Longest wait for the user's scripts before a server starts without them.
const HOOK_WAIT: Duration = Duration::from_secs(5);

/// Asks the user's `on_server_start` hook in a Lua state of its own: a server may start while the
/// shared state waits for that very server (`wisp.infer` inside a hook).
#[derive(Debug, Clone)]
pub struct LuaServerTuner {
    runtime: LuaRuntimeConfig,
}

impl LuaServerTuner {
    /// Tuner for the user's own scripts. Project scripts are left out, because a server is shared
    /// by all projects.
    #[must_use]
    pub fn new(config: &WispConfig) -> Self {
        Self {
            runtime: super::build_lua_runtime_config(config, None, false),
        }
    }

    async fn ask(&self, start: &ServerStart) -> Result<Option<Value>, CoreError> {
        let worker = LuaWorker::new(self.runtime.clone());
        worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        let event = serde_json::to_value(start)?;
        let answer = worker
            .call_hook(HookEvent::OnServerStart, event.clone(), &NoopSdkHandler)
            .await?;
        Ok(answer.map(|answer| without_event(answer, &event)))
    }
}

#[async_trait]
impl ServerTuner for LuaServerTuner {
    async fn tune(
        &self,
        backend: &BackendConfig,
        start: &ServerStart,
    ) -> Result<LlamaServerConfig, String> {
        let answer = tokio::time::timeout(HOOK_WAIT, self.ask(start))
            .await
            .map_err(|_| "no answer in time".to_string())?
            .map_err(|e| e.to_string())?;
        match answer {
            Some(answer) => apply_answer(&backend.llama, answer).map_err(|e| e.to_string()),
            None => Ok(backend.llama.clone()),
        }
    }
}

/// `answer` without the event's own facts, which `return ev` hands back. A changed one stays and
/// is refused: wisp decides those.
fn without_event(mut answer: Value, event: &Value) -> Value {
    if let Some(fields) = answer.as_object_mut() {
        // An empty Lua table may come back as `{}` instead of `[]`.
        let empty = |v: &Value| {
            v.as_array().is_some_and(Vec::is_empty) || v.as_object().is_some_and(|o| o.is_empty())
        };
        fields.retain(|key, value| {
            !event
                .get(key)
                .is_some_and(|sent| sent == value || (empty(sent) && empty(value)))
        });
    }
    answer
}

/// What the hook may return.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    speculative: Option<LuaSpeculativeSpec>,
    threads: Option<usize>,
    threads_batch: Option<usize>,
    llama: Option<Value>,
}

/// `base` with the answer applied, except for the fields the model's own config sets.
fn apply_answer(base: &LlamaServerConfig, answer: Value) -> Result<LlamaServerConfig, CoreError> {
    let bad = |e: serde_json::Error| CoreError::Config(e.to_string());
    let answer: Answer = serde_json::from_value(answer).map_err(bad)?;
    let free = |field: &str| !base.set_by_user.iter().any(|f| f == field);
    let mut next = base.clone();
    if let Some(ref spec) = answer.speculative
        && free("speculative")
    {
        next.speculative = Some(speculative_from_spec("speculative", spec)?);
    }
    if let Some(n) = at_least("threads", answer.threads, 1)?
        && free("threads")
    {
        next.threads = Some(n);
    }
    if let Some(n) = at_least("threads_batch", answer.threads_batch, 1)?
        && free("threads_batch")
    {
        next.threads_batch = Some(n);
    }
    if let Some(mut llama) = answer.llama {
        if let Some(fields) = llama.as_object_mut() {
            // wisp already chose the address and counts on the number of slots.
            for fixed in ["bin", "host", "port", "parallel"] {
                if fields.contains_key(fixed) {
                    return Err(CoreError::Config(format!(
                        "llama.{fixed} cannot be changed here; set it on the model in init.lua"
                    )));
                }
            }
            fields.retain(|name, _| free(name));
        }
        let llama: LlamaOverrides = serde_json::from_value(llama).map_err(bad)?;
        in_range("llama.poll", llama.poll, 0, 100)?;
        apply_llama(&mut next, &llama);
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn tune(lua: &str) -> Result<LlamaServerConfig, Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let init = dir.path().join("init.lua");
        std::fs::write(&init, lua)?;
        let mut cfg = WispConfig::baseline();
        cfg.sandbox.init_path = Some(init);
        let start = ServerStart {
            model: "m".to_string(),
            main: true,
            runs_on: "cpu",
            devices: Vec::new(),
            dedicated: false,
            ctx: Some(4096),
        };
        Ok(LuaServerTuner::new(&cfg).tune(&cfg.backend, &start).await?)
    }

    #[tokio::test]
    async fn several_hooks_add_up_and_may_return_the_event()
    -> Result<(), Box<dyn std::error::Error>> {
        let next = tune(
            r#"
wisp.on("on_server_start", function() return { llama = { batch_size = 1024, ubatch_size = 256 } } end)
wisp.on("on_server_start", function() return { llama = { ubatch_size = 128 } } end)
wisp.on("on_server_start", function(ev) ev.threads = 3 return ev end)
"#,
        )
        .await?;
        assert_eq!(
            (next.batch_size, next.ubatch_size, next.threads),
            (Some(1024), Some(128), Some(3))
        );
        let moved =
            tune(r#"wisp.on("on_server_start", function(ev) ev.runs_on = "gpu" return ev end)"#)
                .await;
        assert!(moved.is_err(), "the place is not the hook's to choose");
        Ok(())
    }

    #[test]
    fn the_models_own_settings_win() -> Result<(), CoreError> {
        let mut base = LlamaServerConfig::primary_default();
        base.threads = Some(3);
        base.batch_size = Some(1024);
        base.set_by_user = vec!["threads".to_string(), "batch_size".to_string()];
        let next = apply_answer(
            &base,
            serde_json::json!({
                "threads": 8,
                "speculative": { "type": "ngram-mod" },
                "llama": { "batch_size": 2048, "ubatch_size": 512 }
            }),
        )?;
        assert_eq!(next.threads, Some(3));
        assert_eq!(next.batch_size, Some(1024));
        assert_eq!(next.ubatch_size, Some(512));
        assert_eq!(
            next.speculative.and_then(|s| s.kind).as_deref(),
            Some("ngram-mod")
        );
        Ok(())
    }

    #[test]
    fn a_wrong_answer_is_an_error() {
        let base = LlamaServerConfig::primary_default();
        for wrong in [
            serde_json::json!({ "speed": "fast" }),
            serde_json::json!({ "llama": { "port": 1 } }),
            serde_json::json!({ "llama": { "batch": 1 } }),
            serde_json::json!({ "threads": 0 }),
        ] {
            assert!(apply_answer(&base, wrong.clone()).is_err(), "{wrong}");
        }
    }
}
