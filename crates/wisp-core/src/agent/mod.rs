//! Multi-turn CPU-first agent loop wiring orchestration, Lua hooks, prefix caching, tools, and IDE LSP.

mod setup;
mod step;
mod tools_dispatch;
mod verify;

use std::sync::Arc;

use tokio::sync::{Mutex, Semaphore};
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AdaptiveProfile, AgentEvent, DelegationRole, InferenceStats, RunRequest};

use self::setup::{PrepareSessionParams, prepare_agent_session};
use self::step::{TurnExecutionInput, execute_routed_turn, mitigate_memory_and_compact};
use self::tools_dispatch::{ToolDispatchInput, dispatch_tool_calls};
use self::verify::{SdkDrain, call_hook_draining};
use crate::child_manager::ChildLifecycleManager;
use crate::config::WispConfig;
use crate::context::prefix::PrefixManager;
use crate::error::CoreError;
use crate::ide_adapters::connect_ide_bridge;
use crate::inference::InferenceProvider;
use crate::lua_bridge::{CustomHarnessRequest, run_custom_lua_harness};
use crate::router::strip_reasoning_from_history;
use crate::sysprobe::probe_host_for_config;

/// Dependencies and runtime configuration passed to [`run_agent_loop`].
pub struct AgentLoopContext<'a> {
    /// Unique session ID correlating transcripts and emitted events.
    pub session_id: &'a str,
    /// Original run request (`prompt`, `cwd`, overrides, and step limits).
    pub req: &'a RunRequest,
    /// Effective layered configuration (defaults + env + Lua `wisp.setup`).
    pub config: &'a WispConfig,
    /// Pre-computed adaptive hardware/model profile.
    pub profile: &'a AdaptiveProfile,
    /// Logical CPU IDs reserved for harness and tool child processes.
    pub harness_cpus: &'a [usize],
    /// Primary `Think` inference provider.
    pub think_provider: Arc<dyn InferenceProvider>,
    /// Optional co-resident `Fast` sidecar inference provider.
    pub fast_provider: Option<Arc<dyn InferenceProvider>>,
    /// Primary `Think` model identifier.
    pub think_model: String,
    /// Optional `Fast` model identifier.
    pub fast_model: Option<String>,
    /// Concurrency permit bounding primary `Think` inference turns.
    pub inference_semaphore: Arc<Semaphore>,
    /// Concurrency permit bounding concurrent `Fast` worker turns.
    pub fast_semaphore: Arc<Semaphore>,
    /// Optional LuaJIT worker handling hooks, tools, and custom harnesses.
    pub lua_worker: Option<Arc<LuaWorker>>,
    /// Optional orchestrator child lifecycle manager.
    pub child_manager: Option<Arc<ChildLifecycleManager>>,
}

/// Execution result returned once an agent run finishes.
#[derive(Debug, Clone)]
pub struct AgentRunResult {
    /// Total inference steps executed.
    pub steps: u32,
    /// Statistics from the final inference step, if reported.
    pub final_stats: Option<InferenceStats>,
    /// Recorded events emitted during the run.
    pub log_events: Vec<AgentEvent>,
}

/// Execute either a custom Lua harness (`--harness`) or the built-in CPU-first Rust agent loop.
pub async fn run_agent_loop<F>(
    ctx: AgentLoopContext<'_>,
    mut emit: F,
) -> Result<AgentRunResult, CoreError>
where
    F: FnMut(AgentEvent) -> Result<(), CoreError>,
{
    let AgentLoopContext {
        session_id,
        req,
        config,
        profile,
        harness_cpus,
        think_provider,
        fast_provider,
        think_model,
        fast_model,
        inference_semaphore,
        fast_semaphore,
        lua_worker,
        child_manager,
    } = ctx;

    let host = probe_host_for_config(config);
    let child_mgr = child_manager.unwrap_or_else(|| Arc::new(ChildLifecycleManager::new()));
    let ide_conn: Option<DynIdeBridge> = connect_ide_bridge(config, req).await;
    let ide = Arc::new(Mutex::new(ide_conn));
    let initial_snap = {
        let mut guard = ide.lock().await;
        match guard.as_deref_mut() {
            Some(bridge) => bridge.fetch_snapshot().await.ok(),
            None => None,
        }
    };

    let selected_harness = req
        .harness
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or(config.agent.default_harness.as_deref());
    if let Some(harness_name) = selected_harness {
        let worker = lua_worker.ok_or_else(|| {
            CoreError::Config(format!(
                "custom harness '{harness_name}' requested but Lua runtime is disabled"
            ))
        })?;
        let out = run_custom_lua_harness(
            CustomHarnessRequest {
                session_id,
                harness_name,
                run_req: req,
                config,
                host: &host,
                profile,
                harness_cpus,
                think_provider,
                fast_provider,
                think_model,
                fast_model,
                inference_semaphore,
                fast_semaphore,
                worker,
                ide,
                child_manager: child_mgr,
                initial_snap: initial_snap.as_ref(),
            },
            emit,
        )
        .await?;
        return Ok(AgentRunResult {
            steps: out.steps,
            final_stats: out.final_stats,
            log_events: out.log_events,
        });
    }

    let mut sess = prepare_agent_session(
        PrepareSessionParams {
            session_id,
            req,
            config,
            host: &host,
            profile,
            harness_cpus,
            think_provider: Arc::clone(&think_provider),
            fast_provider,
            think_model,
            fast_model,
            inference_semaphore: Arc::clone(&inference_semaphore),
            fast_semaphore: Arc::clone(&fast_semaphore),
            lua_worker: lua_worker.as_ref(),
            ide: Arc::clone(&ide),
            child_manager: Arc::clone(&child_mgr),
            initial_snap: initial_snap.as_ref(),
        },
        &mut emit,
    )
    .await?;

    let mut final_stats: Option<InferenceStats> = None;
    let mut repair_attempt = 0u32;
    let mut last_role: Option<DelegationRole> = None;
    let mut steps_taken = 0u32;

    for step in 1..=sess.max_steps {
        steps_taken = step;
        mitigate_memory_and_compact(
            session_id,
            config,
            profile,
            &think_provider,
            &child_mgr,
            &mut sess,
            &mut emit,
        )
        .await?;

        let (role, collected) = execute_routed_turn(
            TurnExecutionInput {
                session_id,
                step,
                repair_attempt,
                req,
                config,
                host: &host,
                profile,
                lua_worker: lua_worker.as_ref(),
                child_mgr: &child_mgr,
                inference_semaphore: &inference_semaphore,
                fast_semaphore: &fast_semaphore,
                last_role: &mut last_role,
            },
            &mut sess,
            &mut emit,
        )
        .await?;

        if let Some(ref st) = collected.stats {
            sess.budgeter
                .record_backend_usage(st.prompt_tokens, &sess.messages);
            final_stats = Some(st.clone());
        }
        if !collected.reasoning.is_empty() {
            sess.log_events.push(AgentEvent::ReasoningDelta {
                session_id: session_id.to_string(),
                text: collected.reasoning.clone(),
            });
        }
        if !collected.text.is_empty() {
            sess.log_events.push(AgentEvent::TokenDelta {
                session_id: session_id.to_string(),
                text: collected.text.clone(),
            });
        }

        let reasoning_opt = (!collected.reasoning.is_empty()).then_some(collected.reasoning);
        if collected.tool_calls.is_empty() {
            PrefixManager::push_assistant_turn(
                &mut sess.messages,
                collected.text,
                reasoning_opt,
                Vec::new(),
            );
            let _ = strip_reasoning_from_history(&mut sess.messages);
            break;
        }

        PrefixManager::push_assistant_turn(
            &mut sess.messages,
            collected.text,
            reasoning_opt,
            collected.tool_calls.clone(),
        );

        dispatch_tool_calls(
            ToolDispatchInput {
                session_id,
                cwd: &req.cwd,
                config,
                profile,
                harness_cpus,
                ide: &ide,
                lua_worker: lua_worker.as_ref(),
                role,
                tool_calls: &collected.tool_calls,
            },
            &mut sess,
            &mut repair_attempt,
            &mut emit,
        )
        .await?;
    }

    if let Some(ref stats) = final_stats {
        let ev_stats = AgentEvent::InferenceCompleted {
            session_id: session_id.to_string(),
            stats: stats.clone(),
        };
        emit(ev_stats.clone())?;
        sess.log_events.push(ev_stats);
    }

    if let Some(worker) = lua_worker.as_ref()
        && worker.has_hook(HookEvent::OnSessionEnd)
    {
        let _ = call_hook_draining(
            worker,
            HookEvent::OnSessionEnd,
            serde_json::json!({
                "session_id": session_id,
                "steps": steps_taken,
                "stats": final_stats.as_ref().map(|st| serde_json::json!({
                    "model": st.model,
                    "ttft_ms": st.ttft_ms,
                    "prompt_tokens": st.prompt_tokens,
                    "prompt_eval_ms": st.prompt_eval_ms,
                    "decode_tokens": st.decode_tokens,
                    "decode_ms": st.decode_ms,
                    "decode_tok_s": st.decode_tok_per_sec(),
                    "cache_hit_tokens": st.cache_hit_tokens,
                })),
                "profile": {
                    "threads": profile.inference_threads,
                    "ctx": profile.max_num_ctx,
                },
            }),
            sess.sdk_bridge.as_ref(),
            &mut SdkDrain {
                rx: &mut sess.sdk_rx,
                emit: &mut emit,
                log_events: &mut sess.log_events,
            },
        )
        .await;
    }

    Ok(AgentRunResult {
        steps: steps_taken,
        final_stats,
        log_events: sess.log_events,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;
    use wisp_proto::{
        BackendKind, ChildLifelinePolicy, ConcurrencyGate, ModelClass, ModelProfile,
        OrchestrationMode, ResidencyPolicy, SubagentSchedulingMode, TokenBudget,
    };

    use super::*;
    use crate::inference::{MockProvider, MockTurn, ToolCall};

    fn sample_profile() -> AdaptiveProfile {
        AdaptiveProfile {
            inference_threads: 5,
            subagent_threads: 2,
            subagent_mode: SubagentSchedulingMode::ReservedCoreConcurrent,
            max_build_jobs: 2,
            max_num_ctx: 8192,
            max_tools_exposed: 4,
            residency_policy: ResidencyPolicy::CoResident,
            concurrency_gate: ConcurrencyGate::ThrottledConcurrent,
            token_budget: TokenBudget {
                system: 500,
                repo_map: 1000,
                target_ast: 2000,
                diagnostics: 800,
                history: 2000,
            },
            selected_fast_model: Some("mock-fast:0.6b".to_string()),
            selected_think_model: Some("mock-think:4b".to_string()),
            notes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn agent_loop_executes_search_replace_tool_and_completes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let target = dir.path().join("lib.rs");
        fs::write(&target, "pub fn val() -> i32 {\n    1\n}\n")?;

        let think_model = ModelProfile {
            name: "mock-think:4b".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: Some("Q4_K_M".to_string()),
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            class: ModelClass::Small,
            supports_tools: true,
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![think_model],
            vec![
                MockTurn {
                    reasoning_chunks: vec!["need to return 2".to_string()],
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "edit_file".to_string(),
                        arguments: r#"{"path":"lib.rs","blocks":[{"search":"    1\n","replace":"    2\n"}]}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["Updated val() to return 2.".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));

        let req = RunRequest {
            prompt: "Debug and fix lib.rs to return 2".to_string(),
            stdin_context: None,
            cwd: dir.path().display().to_string(),
            tier: Some(wisp_proto::ModelTier::Think),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-run-1",
                req: &req,
                config: &WispConfig::default(),
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: provider.clone(),
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: None,
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert_eq!(res.steps, 2);
        assert!(fs::read_to_string(&target)?.contains("    2\n"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::EditProposed { applied: true, .. }))
        );
        assert!(events.iter().any(
            |e| matches!(e, AgentEvent::TokenDelta { text, .. } if text.contains("Updated val()"))
        ));

        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].id_slot, Some(0));
        assert!(reqs[0].preserve_thinking);
        assert_eq!(
            reqs[1].messages[2].reasoning_content.as_deref(),
            Some("need to return 2")
        );
        Ok(())
    }

    #[tokio::test]
    async fn agent_runs_custom_lua_harness_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
        let has_lua = std::env::var_os("PATH")
            .map(|p| {
                std::env::split_paths(&p)
                    .any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
            })
            .unwrap_or(false);
        if !has_lua {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let target = dir.path().join("app.rs");
        fs::write(&target, "let v = 1;\n")?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.register_harness("lua_editor", {
  description = "Custom Lua harness editing via Rust SEARCH/REPLACE tool",
  run = function(ctx)
    local inf = wisp.infer({
      role = "think",
      id_slot = 0,
      reasoning_effort = "off",
      messages = { { role = "user", content = ctx.prompt } },
    })
    local tool_res = wisp.tool("edit_file", {
      path = "app.rs",
      blocks = { { search = "let v = 1;", replace = "let v = 99;" } }
    })
    return { text = inf.text .. " | " .. tool_res.summary }
  end
})
"#,
        )?;

        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init_lua);
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, &[], true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let _ = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;

        let provider = Arc::new(MockProvider::sample(vec!["lua-ok".to_string()]));
        let req = RunRequest {
            prompt: "bump v".to_string(),
            cwd: dir.path().display().to_string(),
            harness: Some("lua_editor".to_string()),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-lua-1",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: provider,
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: Some(worker),
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(fs::read_to_string(&target)?.contains("let v = 99;"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::EditProposed { applied: true, .. }))
        );
        Ok(())
    }

    #[tokio::test]
    async fn lua_on_child_done_and_child_sdk_control_lifelines()
    -> Result<(), Box<dyn std::error::Error>> {
        let has_lua = std::env::var_os("PATH")
            .map(|p| {
                std::env::split_paths(&p)
                    .any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
            })
            .unwrap_or(false);
        if !has_lua {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.setup({
  orchestrator = {
    mode = "orchestrator",
    child_lifeline = "wait_for_user",
  },
})

wisp.on("on_child_done", function(ev)
  if ev.child_id == "fast_sidecar" then
    return { action = "free" }
  end
end)
"#,
        )?;

        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init_lua);
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, &[], true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(&mut cfg, &state);
        assert_eq!(cfg.orchestrator.mode, OrchestrationMode::Orchestrator);
        assert_eq!(
            cfg.orchestrator.child_lifeline,
            ChildLifelinePolicy::WaitForUser
        );

        let think = Arc::new(MockProvider::sample(vec!["think".to_string()]));
        let fast = Arc::new(MockProvider::sample(vec!["commit: add tests".to_string()]));
        let child_mgr = Arc::new(ChildLifecycleManager::new());

        let req = RunRequest {
            prompt: "Write a commit message".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-child-1",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: think,
                fast_provider: Some(fast),
                think_model: "mock-think:4b".to_string(),
                fast_model: Some("mock-fast:0.6b".to_string()),
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: Some(worker),
                child_manager: Some(Arc::clone(&child_mgr)),
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::ChildReleased {
                child_id,
                reason,
                ..
            } if child_id == "fast_sidecar" && reason == "free_immediately"
        )));
        assert!(child_mgr.list_children().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn on_session_end_receives_stats_and_notifies_stderr_channel()
    -> Result<(), Box<dyn std::error::Error>> {
        let has_lua = std::env::var_os("PATH")
            .map(|p| {
                std::env::split_paths(&p)
                    .any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
            })
            .unwrap_or(false);
        if !has_lua {
            return Ok(());
        }

        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_session_end", function(ev)
  local st = ev.stats or {}
  wisp.notify(string.format("done %s steps=%d threads=%d", tostring(st.model), ev.steps, ev.profile.threads))
end)
"#,
        )?;

        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init_lua);
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, &[], true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(&mut cfg, &state);

        let think = Arc::new(MockProvider::sample(vec!["answer".to_string()]));
        let req = RunRequest {
            prompt: "hello".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 1,
            ..RunRequest::default()
        };
        let profile = sample_profile();

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-notice-1",
                req: &req,
                config: &cfg,
                profile: &profile,
                harness_cpus: &[],
                think_provider: think,
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: Some(worker),
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        let notice = events.iter().find_map(|e| match e {
            AgentEvent::Notice { text, .. } => Some(text.clone()),
            _ => None,
        });
        let expected = format!(
            "done mock-think:4b steps=1 threads={}",
            profile.inference_threads
        );
        assert_eq!(notice.as_deref(), Some(expected.as_str()));
        Ok(())
    }

    #[tokio::test]
    async fn agent_respects_explicit_max_steps_and_bounds_verify_output()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let target = dir.path().join("lib.rs");
        fs::write(&target, "pub fn x() -> i32 { 1 }\n")?;

        let mut cfg = WispConfig::default();
        cfg.agent.max_steps = 16;
        cfg.verify.auto_verify = true;
        cfg.verify.command = Some(
            "awk 'BEGIN { for (i = 1; i <= 500; i++) printf \"verify_err_%d_abcdefghijklmnopqrstuvwxyz0123456789\\n\", i; exit 1 }'".to_string(),
        );

        let think_model = ModelProfile {
            name: "mock-think:4b".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: Some("Q4_K_M".to_string()),
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            class: ModelClass::Small,
            supports_tools: true,
        };
        let edit_turn = MockTurn {
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "edit_file".to_string(),
                arguments: r#"{"path":"lib.rs","blocks":[{"search":"{ 1 }","replace":"{ 2 }"}]}"#
                    .to_string(),
            }],
            ..MockTurn::default()
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![think_model],
            vec![edit_turn.clone(), edit_turn.clone(), edit_turn],
        ));

        let req = RunRequest {
            prompt: "update lib.rs".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };

        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-steps-bound",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                think_provider: provider.clone(),
                fast_provider: None,
                think_model: "mock-think:4b".to_string(),
                fast_model: None,
                inference_semaphore: Arc::new(Semaphore::new(1)),
                fast_semaphore: Arc::new(Semaphore::new(1)),
                lua_worker: None,
                child_manager: None,
            },
            |_| Ok(()),
        )
        .await?;

        assert_eq!(res.steps, 2);
        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 2);
        let tool_msg = reqs[1]
            .messages
            .iter()
            .find(|m| m.role == "tool")
            .ok_or("missing tool message with verify suffix")?;
        assert!(tool_msg.content.contains("omitted") || tool_msg.content.contains("truncated"));
        assert!(tool_msg.content.len() <= crate::context::budget::DEFAULT_MAX_TOOL_BYTES + 1024);
        Ok(())
    }
}
