//! Multi-turn CPU-first agent loop wiring role routing, Lua hooks, prefix caching, tools, and IDE LSP.

mod advisor;
mod setup;
mod step;
mod tools_dispatch;
mod verify;

use std::sync::Arc;

use tokio::sync::Mutex;
use wisp_ide::DynIdeBridge;
use wisp_lua::HookEvent;
use wisp_lua::runtime::LuaWorker;
use wisp_proto::{AdaptiveProfile, AgentEvent, InferenceStats, RunRequest};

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
use crate::inference::sampling::strip_reasoning_from_history;
use crate::lua_bridge::{CustomHarnessRequest, run_custom_lua_harness};
use crate::routing::{InferenceGates, RoleRegistry};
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
    /// Provider of `roles.main` (custom roles get their own from `config.roles`).
    pub main_provider: Arc<dyn InferenceProvider>,
    /// Model identifier of `roles.main`.
    pub main_model: String,
    /// Provider for `roles.advisor` (`config.advisor` holds its settings).
    pub advisor_provider: Option<Arc<dyn InferenceProvider>>,
    /// Daemon-wide permits for main's cores and the reserved side core.
    pub gates: InferenceGates,
    /// Optional LuaJIT worker handling hooks, tools, and custom harnesses.
    pub lua_worker: Option<Arc<LuaWorker>>,
    /// On-demand role servers shared across runs (the daemon passes its own).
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
    let ide_conn: Option<DynIdeBridge> = connect_ide_bridge(ctx.config, ctx.req).await;
    let wants_events = ide_conn.as_ref().is_some_and(|b| b.capabilities().events);
    let ide = Arc::new(Mutex::new(ide_conn));
    if !wants_events {
        return run_agent_loop_inner(ctx, ide, emit).await;
    }

    // Coarse progress for the editor's statusline; never blocks the agent (drops when full).
    let (tx, mut rx) = tokio::sync::mpsc::channel::<serde_json::Value>(32);
    let fwd_ide = Arc::clone(&ide);
    let forwarder = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            let mut guard = fwd_ide.lock().await;
            if let Some(bridge) = guard.as_deref_mut() {
                let _ = bridge.notify_event(&ev).await;
            }
        }
    });
    let prompt: String = ctx.req.prompt.chars().take(80).collect();
    let _ = tx.try_send(serde_json::json!({
        "type": "run_started",
        "session_id": ctx.session_id,
        "prompt": prompt,
    }));
    let ev_tx = tx.clone();
    let result = run_agent_loop_inner(ctx, ide, move |ev: AgentEvent| {
        if let Some(v) = crate::ide_adapters::ide_event_summary(&ev) {
            let _ = ev_tx.try_send(v);
        }
        emit(ev)
    })
    .await;
    let finished = match &result {
        Ok(r) => serde_json::json!({ "type": "run_finished", "ok": true, "steps": r.steps }),
        Err(e) => {
            serde_json::json!({ "type": "run_finished", "ok": false, "error": e.to_string() })
        }
    };
    let _ = tx.try_send(finished);
    drop(tx);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), forwarder).await;
    result
}

async fn run_agent_loop_inner<F>(
    ctx: AgentLoopContext<'_>,
    ide: Arc<Mutex<Option<DynIdeBridge>>>,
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
        main_provider,
        main_model,
        advisor_provider,
        gates,
        lua_worker,
        child_manager,
    } = ctx;
    let inference_semaphore = Arc::clone(&gates.main);

    let host = probe_host_for_config(config);
    let child_mgr = child_manager.unwrap_or_else(|| Arc::new(ChildLifecycleManager::new()));
    let roles = Arc::new(RoleRegistry::build(
        config,
        profile,
        main_provider,
        main_model,
        &gates,
    )?);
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
                roles: Arc::clone(&roles),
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
            roles,
            advisor_provider,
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
    let mut last_role: Option<String> = None;
    let mut steps_taken = 0u32;

    for step in 1..=sess.max_steps {
        steps_taken = step;
        mitigate_memory_and_compact(
            session_id,
            config,
            profile,
            lua_worker.as_ref(),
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
                lua_worker: lua_worker.as_ref(),
                child_mgr: &child_mgr,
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
                role: &role,
                tool_calls: &collected.tool_calls,
                inference_semaphore: &inference_semaphore,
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
        BackendKind, ChildLifelinePolicy, ConcurrencyGate, ModelClass, ModelProfile, TokenBudget,
    };

    use super::*;
    use crate::inference::{MockProvider, MockTurn, ToolCall};

    fn test_advisor_cfg(on_ask: bool) -> crate::config::AdvisorConfig {
        crate::config::AdvisorConfig {
            model_key: "big".to_string(),
            backend: crate::config::BackendConfig::primary_default(),
            on_ask,
            on_stuck: true,
            max_calls: 3,
            max_tokens: 256,
            reasoning: wisp_proto::ReasoningEffort::High,
            context_tokens: 4096,
        }
    }

    fn sample_profile() -> AdaptiveProfile {
        AdaptiveProfile {
            inference_threads: 5,
            side_threads: 2,
            max_build_jobs: 2,
            max_num_ctx: 8192,
            max_tools_exposed: 4,
            concurrency_gate: ConcurrencyGate::ThrottledConcurrent,
            token_budget: TokenBudget {
                system: 500,
                repo_map: 1000,
                target_ast: 2000,
                diagnostics: 800,
                history: 2000,
            },
            selected_model: Some("mock-think:4b".to_string()),
            notes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn ask_advisor_tool_returns_advice_from_advisor_model()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let main = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "call_a".to_string(),
                        name: "ask_advisor".to_string(),
                        arguments: r#"{"question":"which file holds the parser?"}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["done".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let advisor = Arc::new(MockProvider::sample(vec![
            "look in src/parse.rs".to_string(),
        ]));

        let cfg = WispConfig {
            advisor: Some(test_advisor_cfg(true)),
            ..WispConfig::default()
        };
        let req = RunRequest {
            prompt: "fix the parser".to_string(),
            cwd: dir.path().display().to_string(),
            max_steps: 4,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-adv",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: main.clone(),
                main_model: "small".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: Some(advisor.clone()),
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
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::AdvisorStarted { trigger, .. } if trigger == "ask"
        )));
        assert!(res.log_events.iter().any(|e| matches!(
            e,
            AgentEvent::AdvisorConsulted { advice, question, .. }
                if advice.contains("src/parse.rs") && question.contains("parser")
        )));

        // The main model saw the tool schema and then the advice as the tool result.
        let main_reqs = main.recorded_requests()?;
        assert!(
            main_reqs[0]
                .tools
                .iter()
                .any(|t| t["function"]["name"] == "ask_advisor")
        );
        let last = main_reqs.last().ok_or("no requests")?;
        assert!(
            last.messages
                .iter()
                .any(|m| m.role == "tool" && m.content.contains("src/parse.rs"))
        );

        // The advisor got the transcript, not the main system prompt.
        let adv_reqs = advisor.recorded_requests()?;
        assert_eq!(adv_reqs.len(), 1);
        assert!(adv_reqs[0].messages[1].content.contains("fix the parser"));
        assert!(adv_reqs[0].tools.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn repeated_verify_failures_consult_the_advisor() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("a.txt"), "one\n")?;
        let edit = |id: &str, from: &str, to: &str| MockTurn {
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "edit_file".to_string(),
                arguments: format!(
                    r#"{{"path":"a.txt","blocks":[{{"search":"{from}\n","replace":"{to}\n"}}]}}"#
                ),
            }],
            ..MockTurn::default()
        };
        let main = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                edit("c1", "one", "two"),
                edit("c2", "two", "three"),
                MockTurn {
                    chunks: vec!["ok".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let advisor = Arc::new(MockProvider::sample(vec![
            "revert and check b.txt".to_string(),
        ]));

        let mut cfg = WispConfig {
            advisor: Some(test_advisor_cfg(false)),
            ..WispConfig::default()
        };
        cfg.verify.auto_verify = true;
        cfg.verify.lsp_diagnostics = false;
        cfg.verify.command = Some("false".to_string());
        let req = RunRequest {
            prompt: "change a.txt".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };

        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-stuck",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: main.clone(),
                main_model: "small".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: Some(advisor.clone()),
                lua_worker: None,
                child_manager: None,
            },
            |_| Ok(()),
        )
        .await?;

        assert!(res.log_events.iter().any(|e| matches!(
            e,
            AgentEvent::AdvisorConsulted { trigger, .. } if trigger == "stuck"
        )));
        assert_eq!(advisor.recorded_requests()?.len(), 1);
        let main_reqs = main.recorded_requests()?;
        assert!(
            !main_reqs[0]
                .tools
                .iter()
                .any(|t| t["function"]["name"] == "ask_advisor")
        );
        let last = main_reqs.last().ok_or("no requests")?;
        assert!(
            last.messages
                .iter()
                .any(|m| m.role == "user"
                    && m.content.starts_with("[advisor] revert and check b.txt"))
        );
        Ok(())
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
                main_provider: provider.clone(),
                main_model: "mock-think:4b".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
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
      role = "main",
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
                main_provider: provider,
                main_model: "mock-think:4b".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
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
    async fn lua_on_route_sends_a_turn_to_a_custom_role_on_its_own_backend()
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
  backends = {
    here = { kind = "mock", url = "http://127.0.0.1:1" },
    there = { kind = "mock", url = "http://127.0.0.1:2" },
  },
  models = { coder = { backend = "here", name = "coder" }, tiny = { backend = "there", name = "tiny" } },
  roles = {
    main = "coder",
    fast = { model = "tiny", lifeline = "wait_for_user", reasoning_effort = "off" },
  },
})

wisp.on("on_route", function(ev)
  if ev.prompt:match("commit") then
    return { role = "fast" }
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
        crate::lua_bridge::apply_lua_state(&mut cfg, &state)?;
        let fast = cfg.roles.custom.get("fast").ok_or("fast role missing")?;
        assert_eq!(fast.lifeline, Some(ChildLifelinePolicy::WaitForUser));

        let main = Arc::new(MockProvider::sample(vec!["from main".to_string()]));
        let req = RunRequest {
            prompt: "Write a commit message".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 1,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-route-1",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: main,
                main_model: "coder".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Delegated { role, model, reasoning, .. }
                if role == "fast" && model == "tiny" && *reasoning == wisp_proto::ReasoningEffort::Off
        )));
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::TokenDelta { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "mock response");
        Ok(())
    }

    fn lua_on_path() -> bool {
        std::env::var_os("PATH").is_some_and(|p| {
            std::env::split_paths(&p).any(|d| d.join("luajit").is_file() || d.join("lua").is_file())
        })
    }

    async fn load_lua(
        cfg: &mut WispConfig,
        init_lua: std::path::PathBuf,
    ) -> Result<Arc<LuaWorker>, Box<dyn std::error::Error>> {
        cfg.sandbox.init_path = Some(init_lua);
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(cfg, None, &[], true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(cfg, &state)?;
        Ok(worker)
    }

    #[tokio::test]
    async fn lua_on_compact_summary_replaces_the_deterministic_digest()
    -> Result<(), Box<dyn std::error::Error>> {
        if !lua_on_path() {
            return Ok(());
        }
        let dir = TempDir::new()?;
        fs::write(dir.path().join("notes.txt"), "hello\n")?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.setup({
  backends = {
    here = { kind = "mock", url = "http://127.0.0.1:1" },
    there = { kind = "mock", url = "http://127.0.0.1:2" },
  },
  models = { coder = { backend = "here", name = "coder" }, tiny = { backend = "there", name = "tiny" } },
  roles = { main = "coder", fast = "tiny" },
})

wisp.on("on_compact", function(ev)
  local r = wisp.infer({ role = "fast", messages = { { role = "user", content = ev.digest } } })
  return { summary = "LUA SUMMARY of " .. #ev.messages .. " messages: " .. r.text }
end)
"#,
        )?;
        let mut cfg = WispConfig::default();
        cfg.agent.compaction_trigger_tokens = Some(1);
        let worker = load_lua(&mut cfg, init_lua).await?;

        let read_turn = MockTurn {
            tool_calls: vec![ToolCall {
                id: "call_r".to_string(),
                name: "read_file".to_string(),
                arguments: r#"{"path":"notes.txt"}"#.to_string(),
            }],
            ..MockTurn::default()
        };
        let model = ModelProfile {
            name: "coder".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: None,
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            class: ModelClass::Small,
            supports_tools: true,
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![model],
            vec![
                read_turn.clone(),
                read_turn.clone(),
                read_turn.clone(),
                read_turn,
            ],
        ));
        let req = RunRequest {
            prompt: "read notes".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-compact-1",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "coder".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::ContextCompacted { lua_summary: true, dropped_turns, .. } if *dropped_turns > 0
        )));
        let last = provider.recorded_requests()?;
        let last = last.last().ok_or("no requests recorded")?;
        assert!(
            last.messages
                .iter()
                .any(|m| m.content.contains("LUA SUMMARY of")
                    && m.content.contains("messages: mock response")),
            "compacted history should carry the Lua summary"
        );
        Ok(())
    }

    #[tokio::test]
    async fn managed_custom_role_is_started_on_demand_and_freed_by_on_child_done()
    -> Result<(), Box<dyn std::error::Error>> {
        if !lua_on_path() {
            return Ok(());
        }
        let has_python = std::env::var_os("PATH")
            .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join("python3").is_file()));
        if !has_python {
            return Ok(());
        }
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();

        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        let script = r#"
local stub = [[
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"data":[]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
]]
wisp.setup({
  backends = {
    here = { kind = "mock", url = "http://127.0.0.1:1" },
    side = {
      kind = "mock",
      url = "http://127.0.0.1:PORT",
      exec = { cmd = "python3", args = { "-c", stub, "PORT" }, ready_timeout_secs = 10 },
    },
  },
  models = { coder = { backend = "here", name = "coder" }, tiny = { backend = "side", name = "tiny" } },
  roles = {
    main = "coder",
    fast = { model = "tiny", lifeline = "wait_for_user" },
  },
})

wisp.on("on_route", function() return { role = "fast" } end)
wisp.on("on_child_done", function(ev)
  if ev.child_id == "role:fast" then
    return { action = "free" }
  end
end)
"#
        .replace("PORT", &port.to_string());
        fs::write(&init_lua, script)?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;

        let child_mgr = Arc::new(ChildLifecycleManager::new());
        let req = RunRequest {
            prompt: "write a commit message".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 1,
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
                main_provider: Arc::new(MockProvider::sample(vec!["coder".to_string()])),
                main_model: "coder".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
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
            AgentEvent::ChildSpawned { child_id, managed_pid: Some(_), .. } if child_id == "role:fast"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::ChildReleased { child_id, reason, .. }
                if child_id == "role:fast" && reason == "free_immediately"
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
        crate::lua_bridge::apply_lua_state(&mut cfg, &state)?;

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
                main_provider: think,
                main_model: "mock-think:4b".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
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
                main_provider: provider.clone(),
                main_model: "mock-think:4b".to_string(),
                gates: InferenceGates::default(),
                advisor_provider: None,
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
