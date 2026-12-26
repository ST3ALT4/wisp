//! Multi-turn CPU-first agent loop wiring role routing, Lua hooks, prefix caching, tools, and IDE LSP.

mod assistant;
mod repeat_calls;
mod setup;
pub(crate) use setup::{
    PrefixInputs, assistant_tool_for, build_main_prefix, build_system_prompt, effective_max_steps,
    prefix_key,
};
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
use self::step::{
    TurnExecutionInput, apply_response_hook, compact_history, execute_routed_turn,
    mitigate_memory_and_compact,
};
use self::tools_dispatch::{ToolDispatchInput, dispatch_tool_calls};
use self::verify::{SdkDrain, call_hook_draining};
use crate::child_manager::ChildLifecycleManager;
use crate::config::{ContinueWith, WispConfig};
use crate::context::budget::CONTINUE_PROMPT;
use crate::context::prefix::PrefixManager;
use crate::error::CoreError;
use crate::gates::InferenceGates;
use crate::ide_adapters::connect_ide_bridge;
use crate::inference::sampling::strip_reasoning_from_history;
use crate::inference::{ChatMessage, InferenceProvider, ToolCall};
use crate::lua_bridge::{CustomHarnessRequest, run_custom_lua_harness};
use crate::routing::RoleRegistry;
use crate::store::{ChatToolCall, ChatTurn};
use crate::sysprobe::probe_host_for_config;
use crate::tools::take_sandbox_notices;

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
    /// Provider for `roles.assistant` (`config.assistant` holds its settings).
    pub assistant_provider: Option<Arc<dyn InferenceProvider>>,
    /// Daemon-wide permits for main's cores and the reserved side core.
    pub gates: InferenceGates,
    /// Optional LuaJIT worker handling hooks, tools, and custom harnesses.
    pub lua_worker: Option<Arc<LuaWorker>>,
    /// On-demand role servers shared across runs (the daemon passes its own).
    pub child_manager: Option<Arc<ChildLifecycleManager>>,
    /// Earlier turns of the chat this run continues (`RunRequest.continue_session`).
    pub prior_chat: Vec<ChatTurn>,
    /// Asks the user before edits and commands when no IDE reviews them (terminal approvals).
    pub approver: Option<crate::tools::approval::SharedApprover>,
    /// Journal of this session's file writes, for `wisp undo` (`None` = not recorded).
    pub edit_journal: Option<crate::store::journal::EditJournal>,
}

/// Execution result returned once an agent run finishes.
#[derive(Debug, Clone)]
pub struct AgentRunResult {
    /// Total inference steps executed.
    pub steps: u32,
    /// The model ended by itself; `false` when a limit or a check stopped it.
    pub complete: bool,
    /// Statistics from the final inference step, if reported.
    pub final_stats: Option<InferenceStats>,
    /// Recorded events emitted during the run.
    pub log_events: Vec<AgentEvent>,
    /// The chat after this run (earlier turns, this prompt, and the answer), to save and continue.
    pub chat: Vec<ChatTurn>,
    /// Key of the prefix this run left in main's KV slot (`None` when no step ran on main's
    /// server). See `setup::prefix_key`.
    pub main_prefix: Option<u64>,
}

/// Shown when an answer hit the token limit for good.
pub(crate) const CUT_OFF_NOTICE: &str = "the answer is incomplete: it hit the context or output \
token limit. Raise `ctx` or `max_tokens` on the model, or lower `reasoning_effort`";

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
        assistant_provider,
        gates,
        lua_worker,
        child_manager,
        prior_chat,
        approver,
        edit_journal,
    } = ctx;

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
        // The harness decides whether to send it, so it is only handed over.
        let built = build_main_prefix(&PrefixInputs {
            config,
            profile,
            model: &roles.main().model,
            cwd: &req.cwd,
            read_only: req.read_only,
            assistant_tool: None,
            lua_worker: Some(&worker),
        })
        .await;
        let hook_problem = built.hook_error.map(|text| AgentEvent::Notice {
            session_id: session_id.to_string(),
            text,
        });
        if let Some(ref ev) = hook_problem {
            emit(ev.clone())?;
        }
        let mut out = run_custom_lua_harness(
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
                system: built.prefix.system_prompt().to_string(),
                initial_snap: initial_snap.as_ref(),
                approver: approver.clone(),
                edit_journal: edit_journal.clone(),
            },
            emit,
        )
        .await?;
        out.log_events.splice(0..0, hook_problem);
        return Ok(AgentRunResult {
            steps: out.steps,
            complete: true,
            final_stats: out.final_stats,
            log_events: out.log_events,
            chat: chat_after(prior_chat, req.prompt.trim(), None),
            main_prefix: None,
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
            assistant_provider,
            gates: &gates,
            lua_worker: lua_worker.as_ref(),
            ide: Arc::clone(&ide),
            child_manager: Arc::clone(&child_mgr),
            initial_snap: initial_snap.as_ref(),
            prior_chat: &prior_chat,
            approver,
            edit_journal,
        },
        &mut emit,
    )
    .await?;

    // After a model switch the whole earlier chat becomes one summary (only this prompt is kept).
    if req.compact && !prior_chat.is_empty() {
        compact_history(
            session_id,
            lua_worker.as_ref(),
            &mut sess,
            1,
            true,
            true,
            &mut emit,
        )
        .await?;
    }
    // The chat as it stands before this prompt (compacted or not).
    let chat_before = chat_turns(
        sess.messages
            .get(1..sess.messages.len().saturating_sub(1))
            .unwrap_or_default(),
    );
    let first_new = sess.messages.len().saturating_sub(1);
    // History keeps this prompt exactly as sent (with its `<context>` suffix), so the next
    // `--continue` request matches the tokens already in main's KV slot instead of diverging
    // at this message and re-prefilling everything after it.
    let sent_prompt = sess
        .messages
        .get(first_new)
        .map_or_else(|| req.prompt.trim().to_string(), |m| m.content.clone());

    let mut final_stats: Option<InferenceStats> = None;
    let mut repair_attempt = 0u32;
    let mut last_role: Option<String> = None;
    let mut steps_taken = 0u32;
    // `Some(complete)` once the run is over.
    let mut finished: Option<bool> = None;
    let mut was_cut_off = false;
    let mut main_used = false;

    for step in 1..=sess.max_steps.unwrap_or(u32::MAX) {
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

        // A server whose context is smaller than the session budget rejects the prompt; shrink
        // to its real size, compact, and retry once instead of losing the turn.
        let mut overflow_retried = false;
        let (role, mut collected) = loop {
            let res = execute_routed_turn(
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
            .await;
            match res {
                Err(e) if !overflow_retried => {
                    let Some(n_ctx) = crate::context::budget::parse_ctx_overflow(&e.to_string())
                    else {
                        return Err(e);
                    };
                    overflow_retried = true;
                    let notice = AgentEvent::Notice {
                        session_id: session_id.to_string(),
                        text: format!(
                            "prompt exceeded the server context ({n_ctx} tokens); compacted and retrying"
                        ),
                    };
                    emit(notice.clone())?;
                    sess.log_events.push(notice);
                    sess.budgeter.clamp_max_ctx(n_ctx);
                    compact_history(
                        session_id,
                        lua_worker.as_ref(),
                        &mut sess,
                        2,
                        true,
                        false,
                        &mut emit,
                    )
                    .await?;
                    sess.budgeter.fit_to_window(&mut sess.messages);
                }
                other => break other?,
            }
        };
        main_used |= sess.roles.get(&role).is_some_and(|r| r.on_main_server);

        if let Some(ref st) = collected.stats {
            sess.budgeter
                .record_backend_usage(st.total_prompt_tokens(), &sess.messages);
            final_stats = Some(st.clone());
        }
        // Lua may rewrite the reply, e.g. turn tool calls written as plain text into real ones.
        let text_mode = apply_response_hook(
            session_id,
            lua_worker.as_ref(),
            &role,
            step,
            &mut collected,
            &mut sess,
            &mut emit,
        )
        .await;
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

        // A role with `keep_thinking = false` never puts its thinking into history, so later
        // steps neither pay for it nor lose the KV prefix to a strip.
        let keep_thinking = sess.roles.get(&role).is_none_or(|r| r.keep_thinking);
        let reasoning_opt =
            (keep_thinking && !collected.reasoning.is_empty()).then_some(collected.reasoning);
        if collected.cut_off && !was_cut_off {
            was_cut_off = true;
            let notice = AgentEvent::Notice {
                session_id: session_id.to_string(),
                text: "the answer hit the token limit; shortened the history to let the model \
                       continue once"
                    .to_string(),
            };
            emit(notice.clone())?;
            sess.log_events.push(notice);
            // The half-finished thinking filled the window: only the answer so far is worth keeping.
            compact_history(
                session_id,
                lua_worker.as_ref(),
                &mut sess,
                2,
                true,
                true,
                &mut emit,
            )
            .await?;
            if !collected.text.trim().is_empty() {
                PrefixManager::push_assistant_turn(
                    &mut sess.messages,
                    collected.text,
                    None,
                    Vec::new(),
                );
            }
            sess.messages
                .push(ChatMessage::user(CONTINUE_PROMPT.to_string()));
            continue;
        }
        if collected.tool_calls.is_empty() {
            if collected.cut_off {
                let notice = AgentEvent::Notice {
                    session_id: session_id.to_string(),
                    text: CUT_OFF_NOTICE.to_string(),
                };
                emit(notice.clone())?;
                sess.log_events.push(notice);
            }
            finished = Some(!collected.cut_off && !collected.stuck);
            PrefixManager::push_assistant_turn(
                &mut sess.messages,
                collected.text,
                reasoning_opt,
                Vec::new(),
            );
            if config.agent.continue_with == ContinueWith::Answers {
                let _ = strip_reasoning_from_history(&mut sess.messages);
            }
            break;
        }
        was_cut_off = false;

        // In text mode the model never saw native tool calls, so its turn stays plain text.
        let history_calls = if text_mode.is_some() {
            Vec::new()
        } else {
            collected.tool_calls.clone()
        };
        PrefixManager::push_assistant_turn(
            &mut sess.messages,
            collected.text,
            reasoning_opt,
            history_calls,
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
                child_mgr: &child_mgr,
                text_results: text_mode.as_deref(),
            },
            &mut sess,
            &mut repair_attempt,
            &mut emit,
        )
        .await?;
        for text in take_sandbox_notices(std::path::Path::new(&req.cwd)) {
            let notice = AgentEvent::Notice {
                session_id: session_id.to_string(),
                text,
            };
            emit(notice.clone())?;
            sess.log_events.push(notice);
        }
        if let Some(why) = sess.repeated.stop_reason() {
            let notice = AgentEvent::Notice {
                session_id: session_id.to_string(),
                text: why,
            };
            emit(notice.clone())?;
            sess.log_events.push(notice);
            finished = Some(false);
            break;
        }
    }

    if finished.is_none() {
        // The model still wanted to call tools: say so instead of ending silently.
        let ev = AgentEvent::Notice {
            session_id: session_id.to_string(),
            text: format!(
                "stopped after {steps_taken} steps (max_steps) before the model finished; \
                 continue with `wisp run --continue {session_id}` or raise --max-steps"
            ),
        };
        emit(ev.clone())?;
        sess.log_events.push(ev);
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
                session_id,
                rx: &mut sess.sdk_rx,
                emit: &mut emit,
                log_events: &mut sess.log_events,
            },
        )
        .await;
    }

    // A compaction during the run can shift indices; then look at the whole history.
    let run_part = sess
        .messages
        .get(first_new..)
        .filter(|m| !m.is_empty())
        .unwrap_or(&sess.messages);
    let chat = match config.agent.continue_with {
        ContinueWith::Answers => {
            chat_after(chat_before, &sent_prompt, Some(final_answer(run_part)))
        }
        ContinueWith::Full => sess
            .messages
            .iter()
            .skip(1)
            .map(turn_from_message)
            .collect(),
    };

    Ok(AgentRunResult {
        steps: steps_taken,
        complete: finished.unwrap_or(false),
        final_stats,
        log_events: sess.log_events,
        chat,
        main_prefix: main_used
            .then(|| setup::prefix_key(&sess.prefix, &sess.roles.main().model, config)),
    })
}

/// A message as a stored chat turn, with nothing left out.
fn turn_from_message(m: &ChatMessage) -> ChatTurn {
    ChatTurn {
        role: m.role.clone(),
        content: m.content.clone(),
        reasoning: m.reasoning_content.clone(),
        tool_calls: m
            .tool_calls
            .iter()
            .map(|c| ChatToolCall {
                id: c.id.clone(),
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            })
            .collect(),
        tool_call_id: m.tool_call_id.clone(),
    }
}

/// The message a stored chat turn came from.
fn message_from_turn(t: &ChatTurn) -> ChatMessage {
    ChatMessage {
        origin: wisp_proto::MessageOrigin::default(),
        role: t.role.clone(),
        content: t.content.clone(),
        reasoning_content: t.reasoning.clone(),
        tool_call_id: t.tool_call_id.clone(),
        tool_calls: t
            .tool_calls
            .iter()
            .map(|c| ToolCall {
                id: c.id.clone(),
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            })
            .collect(),
    }
}

/// Turn model messages back into plain chat turns (tool traffic is dropped).
fn chat_turns(messages: &[ChatMessage]) -> Vec<ChatTurn> {
    messages
        .iter()
        .filter(|m| (m.role == "user" || m.role == "assistant") && m.tool_calls.is_empty())
        .filter(|m| !m.content.trim().is_empty())
        .map(|m| ChatTurn {
            role: m.role.clone(),
            content: m.content.clone(),
            ..ChatTurn::default()
        })
        .collect()
}

/// The final answer of a run, plus a one-line note of the tools it used.
fn final_answer(run_messages: &[ChatMessage]) -> String {
    let is_answer = |m: &ChatMessage| {
        m.role == "assistant" && m.tool_calls.is_empty() && !m.content.trim().is_empty()
    };
    let mut text = String::new();
    if let Some(at) = run_messages.iter().rposition(is_answer) {
        // An answer that was cut off and continued is in two messages.
        if let [.., start, asked] = &run_messages[..at]
            && asked.content == CONTINUE_PROMPT
            && is_answer(start)
        {
            text.push_str(start.content.trim_start());
        }
        text.push_str(&run_messages[at].content);
    }
    let text = text.trim().to_string();
    let mut counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for call in run_messages.iter().flat_map(|m| m.tool_calls.iter()) {
        *counts.entry(call.name.as_str()).or_default() += 1;
    }
    if counts.is_empty() {
        return text;
    }
    let used: Vec<String> = counts
        .iter()
        .map(|(name, n)| {
            if *n == 1 {
                (*name).to_string()
            } else {
                format!("{name} x{n}")
            }
        })
        .collect();
    format!("{text}\n\n[tools used: {}]", used.join(", "))
}

/// `before` + this prompt (stored byte for byte) + (when the run produced one) its answer.
fn chat_after(mut before: Vec<ChatTurn>, prompt: &str, answer: Option<String>) -> Vec<ChatTurn> {
    before.push(ChatTurn {
        role: "user".to_string(),
        content: prompt.to_string(),
        ..ChatTurn::default()
    });
    if let Some(text) = answer.filter(|t| !t.trim().is_empty()) {
        before.push(ChatTurn {
            role: "assistant".to_string(),
            content: text,
            ..ChatTurn::default()
        });
    }
    before
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;
    use wisp_proto::{BackendKind, ChildLifelinePolicy, ModelClass, ModelProfile};

    use super::*;
    use crate::inference::{MockProvider, MockTurn};

    fn test_assistant_cfg(on_ask: bool) -> crate::config::AssistantConfig {
        crate::config::AssistantConfig {
            model_key: "big".to_string(),
            backend: crate::config::BackendConfig::primary_default(),
            on_ask,
            on_stuck: true,
            max_calls: 3,
            max_tokens: 256,
            reasoning: wisp_proto::ReasoningEffort::High,
            context_tokens: 4096,
            after: None,
            keep_on_error: false,
            works_as: wisp_proto::WorksAs::Thinker,
            max_steps: Some(8),
            system_prompt: None,
        }
    }

    fn sample_profile() -> AdaptiveProfile {
        AdaptiveProfile {
            inference_threads: 5,
            side_threads: 2,
            max_build_jobs: 2,
            max_num_ctx: 8192,
            max_tools_exposed: 4,
            selected_model: Some("mock-think:4b".to_string()),
            notes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn ask_assistant_tool_returns_advice_from_assistant_model()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let main = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "call_a".to_string(),
                        name: "ask_assistant".to_string(),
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
        let assistant = Arc::new(MockProvider::sample(vec![
            "look in src/parse.rs".to_string(),
        ]));

        let cfg = WispConfig {
            assistant: Some(test_assistant_cfg(true)),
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
                assistant_provider: Some(assistant.clone()),
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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
            AgentEvent::AssistantStarted { trigger, .. } if trigger == "ask"
        )));
        assert!(res.log_events.iter().any(|e| matches!(
            e,
            AgentEvent::AssistantDone { answer, question, .. }
                if answer.contains("src/parse.rs") && question.contains("parser")
        )));

        // The main model saw the tool schema and then the advice as the tool result.
        let main_reqs = main.recorded_requests()?;
        assert!(
            main_reqs[0]
                .tools
                .iter()
                .any(|t| t["function"]["name"] == "ask_assistant")
        );
        let last = main_reqs.last().ok_or("no requests")?;
        assert!(
            last.messages
                .iter()
                .any(|m| m.role == "tool" && m.content.contains("src/parse.rs"))
        );

        // The assistant got the transcript, not the main system prompt.
        let adv_reqs = assistant.recorded_requests()?;
        assert_eq!(adv_reqs.len(), 1);
        assert!(adv_reqs[0].messages[1].content.contains("fix the parser"));
        assert!(adv_reqs[0].tools.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn a_task_for_the_other_kind_of_assistant_is_refused()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        // Main calls `delegate`, but the assistant is a thinker.
        let main = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "call_d".to_string(),
                        name: "delegate".to_string(),
                        arguments: r#"{"task":"rename foo"}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["done".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let assistant = Arc::new(MockProvider::sample(vec!["unused".to_string()]));
        let cfg = WispConfig {
            assistant: Some(test_assistant_cfg(true)),
            ..WispConfig::default()
        };
        let req = RunRequest {
            prompt: "rename foo".to_string(),
            cwd: dir.path().display().to_string(),
            max_steps: 4,
            ..RunRequest::default()
        };
        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-mismatch",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: main.clone(),
                main_model: "small".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: Some(assistant.clone()),
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        )
        .await?;

        assert_eq!(res.steps, 2);
        assert!(assistant.recorded_requests()?.is_empty());
        assert!(
            !res.log_events
                .iter()
                .any(|e| matches!(e, AgentEvent::AssistantStarted { .. }))
        );
        let last = main.recorded_requests()?;
        let last = last.last().ok_or("no requests")?;
        assert!(last.messages.iter().any(|m| {
            m.role == "tool"
                && m.content
                    .contains("works as a thinker; use `ask_assistant`")
        }));
        Ok(())
    }

    #[tokio::test]
    async fn repeated_verify_failures_consult_the_assistant()
    -> Result<(), Box<dyn std::error::Error>> {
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
        let assistant = Arc::new(MockProvider::sample(vec![
            "revert and check b.txt".to_string(),
        ]));

        let mut cfg = WispConfig {
            assistant: Some(test_assistant_cfg(false)),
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
                assistant_provider: Some(assistant.clone()),
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        )
        .await?;

        assert!(res.log_events.iter().any(|e| matches!(
            e,
            AgentEvent::AssistantDone { trigger, .. } if trigger == "stuck"
        )));
        assert_eq!(assistant.recorded_requests()?.len(), 1);
        let main_reqs = main.recorded_requests()?;
        assert!(
            !main_reqs[0]
                .tools
                .iter()
                .any(|t| t["function"]["name"] == "ask_assistant")
        );
        let last = main_reqs.last().ok_or("no requests")?;
        assert!(last.messages.iter().any(
            |m| m.role == "user" && m.content.starts_with("[assistant] revert and check b.txt")
        ));
        Ok(())
    }

    /// `on_verify_fail` can skip the built-in stuck consult or force one with its own question.
    #[tokio::test]
    async fn on_verify_fail_overrides_the_stuck_consult() -> Result<(), Box<dyn std::error::Error>>
    {
        // (hook return, roles.assistant.when includes "stuck", expected consults)
        for (ret, on_stuck, expected) in [
            ("{ consult = false }", true, 0),
            (
                r#"{ consult = true, question = "Is a.txt locked?" }"#,
                false,
                2,
            ),
            ("nil", false, 0),
        ] {
            let dir = TempDir::new()?;
            fs::write(dir.path().join("a.txt"), "one\n")?;
            let init_lua = dir.path().join("init.lua");
            fs::write(
                &init_lua,
                format!("wisp.on(\"on_verify_fail\", function(ev) return {ret} end)\n"),
            )?;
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
            let assistant = Arc::new(MockProvider::sample(vec!["advice".to_string()]));

            let mut assistant_cfg = test_assistant_cfg(false);
            assistant_cfg.on_stuck = on_stuck;
            let mut cfg = WispConfig {
                assistant: Some(assistant_cfg),
                ..WispConfig::default()
            };
            cfg.verify.auto_verify = true;
            cfg.verify.lsp_diagnostics = false;
            cfg.verify.command = Some("false".to_string());
            cfg.sandbox.init_path = Some(init_lua);
            let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, true);
            let worker = Arc::new(LuaWorker::new(lua_cfg));
            worker.load_configured_scripts().await?;
            let req = RunRequest {
                prompt: "change a.txt".to_string(),
                cwd: dir.path().display().to_string(),
                auto_approve: true,
                max_steps: 4,
                ..RunRequest::default()
            };

            run_agent_loop(
                AgentLoopContext {
                    session_id: "sess-verify-fail",
                    req: &req,
                    config: &cfg,
                    profile: &sample_profile(),
                    harness_cpus: &[],
                    main_provider: main.clone(),
                    main_model: "small".to_string(),
                    gates: InferenceGates::default(),
                    assistant_provider: Some(assistant.clone()),
                    lua_worker: Some(Arc::clone(&worker)),
                    child_manager: None,
                    prior_chat: Vec::new(),
                    approver: None,
                    edit_journal: None,
                },
                |_| Ok(()),
            )
            .await?;

            let adv_reqs = assistant.recorded_requests()?;
            assert_eq!(adv_reqs.len(), expected, "hook returned {ret}");
            if expected > 0 {
                let asked = adv_reqs[0]
                    .messages
                    .last()
                    .ok_or("empty assistant request")?;
                assert!(asked.content.contains("Is a.txt locked?"));
            }
        }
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
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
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
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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
        let dir = TempDir::new()?;
        let target = dir.path().join("app.rs");
        fs::write(&target, "let v = 1;\n")?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_prefix", function(ev) return { system = ev.system .. "|" .. ev.kind } end)
wisp.register_harness("lua_editor", {
  description = "Custom Lua harness editing via Rust SEARCH/REPLACE tool",
  run = function(ctx)
    local est = wisp.context.estimate_tokens({ { role = "user", content = "hello world" } })
    local inf = wisp.infer({
      role = "main",
      id_slot = 0,
      reasoning_effort = "off",
      sampling = { top_k = 5 },
      after = "keep",
      system_prompt = ctx.system,
      prompt = ctx.prompt .. " est=" .. est.tokens,
    })
    local refused = {}
    for _, opts in ipairs({
      {}, { prompt = "a", messages = {} }, { prompt = "a", max_tokens = 5 },
      { prompt = "a", after = "never" }, { messages = {}, system_prompt = "s" },
    }) do
      local ok, err = pcall(wisp.infer, opts)
      assert(not ok, "accepted option set " .. #refused + 1)
      refused[#refused + 1] = tostring(err)
    end
    assert(refused[3]:find("sampling = { max_tokens", 1, true), refused[3])
    assert(#wisp.child.status() == 1, "`after` keeps the server leased")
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
        cfg.prompt.append = Some("APPENDED".to_string());
        cfg.sandbox.init_path = Some(init_lua);
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, true);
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
                main_provider: provider.clone(),
                main_model: "mock-think:4b".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(fs::read_to_string(&target)?.contains("let v = 99;"));
        // The returned text is shown even though `wisp.infer` already streamed something else.
        let shown: String = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::TokenDelta { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(shown.starts_with("lua-ok\nlua-ok | "), "{shown}");
        // `wisp.infer` sampling overrides reach the request, and `estimate_tokens` is the same
        // estimate compaction uses.
        let infer_req = provider
            .recorded_requests()?
            .into_iter()
            .next()
            .ok_or("no infer")?;
        assert_eq!(infer_req.sampling.top_k, 5);
        let expected = crate::context::budget::estimate_tokens_at(
            &[crate::inference::ChatMessage::user("hello world")],
            crate::context::budget::DEFAULT_CHARS_PER_TOKEN,
        );
        assert!(
            infer_req.messages[1]
                .content
                .ends_with(&format!(" est={expected}"))
        );
        // `ctx.system` is the prompt a normal run sends: settings and `on_prefix` included.
        let system = &infer_req.messages[0];
        assert_eq!(system.role, "system");
        assert!(
            system
                .content
                .starts_with(crate::context::prefix::DEFAULT_AGENT_SYSTEM_PROMPT)
                && system.content.ends_with("APPENDED|run"),
            "{}",
            system.content
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::EditProposed { applied: true, .. }))
        );
        Ok(())
    }

    /// The shipped `docs/examples/text_tools.lua` turns `<tool_call>` text into real calls via
    /// `on_response`, and history stays plain text (no `tool` roles, no structured calls).
    #[tokio::test]
    async fn text_tool_calls_via_on_response_example() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        let example = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/examples/text_tools.lua");
        fs::copy(&example, &init_lua)?;

        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init_lua);
        cfg.verify.auto_verify = false;
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(&mut cfg, &state)?;

        let model = ModelProfile {
            name: "plain".to_string(),
            backend: BackendKind::Mock,
            param_billions: 1.5,
            quantization: None,
            size_mib: 1200,
            max_ctx_trained: Some(32768),
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
            class: ModelClass::Small,
            supports_tools: false,
        };
        let say = |text: &str| MockTurn {
            chunks: vec![text.to_string()],
            ..MockTurn::default()
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![model],
            vec![
                say(
                    "Creating it.\n<tool_call>{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"hi\\n\"}}</tool_call>",
                ),
                say("done"),
            ],
        ));
        let req = RunRequest {
            prompt: "create a.txt".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 3,
            ..RunRequest::default()
        };
        run_agent_loop(
            AgentLoopContext {
                session_id: "sess-text-tools",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "plain".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        )
        .await?;

        assert_eq!(fs::read_to_string(dir.path().join("a.txt"))?, "hi\n");
        let reqs = provider.recorded_requests()?;
        assert!(
            reqs[0].messages[0].content.contains("<tool_call>"),
            "instructions appended"
        );
        let second = &reqs.get(1).ok_or("no second turn")?.messages;
        assert!(
            second.iter().all(|m| m.role != "tool"),
            "no tool roles in text mode"
        );
        let asst = second
            .iter()
            .rposition(|m| m.role == "assistant")
            .ok_or("no assistant turn")?;
        assert!(second[asst].tool_calls.is_empty());
        assert!(second[asst].content.contains("<tool_call>"));
        let reply = second.get(asst + 1).ok_or("no tool response")?;
        assert_eq!(reply.role, "user");
        assert!(
            reply
                .content
                .contains("<tool_response name=\"write_file\">")
        );
        Ok(())
    }

    /// Approver that answers every request the same way and counts the requests.
    struct FixedApprover {
        allow: bool,
        asked: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl crate::tools::approval::Approver for FixedApprover {
        async fn approve(&self, _kind: &str, _summary: &str, _detail: &str) -> bool {
            self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.allow
        }
    }

    /// `wisp.tool` inside a Lua harness is held to the same approvals and undo journal as the
    /// built-in loop (it used to bypass both).
    #[tokio::test]
    async fn lua_harness_tools_use_approver_and_undo_journal()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.register_harness("writer", {
  run = function(ctx)
    local res = wisp.tool("write_file", { path = "out.txt", content = "made by lua\n" })
    return { text = res.summary }
  end
})
"#,
        )?;
        let mut cfg = WispConfig::default();
        cfg.sandbox.init_path = Some(init_lua);

        for allow in [false, true] {
            let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, true);
            let worker = Arc::new(LuaWorker::new(lua_cfg));
            let _ = worker
                .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
                .await?;
            let approver = Arc::new(FixedApprover {
                allow,
                asked: std::sync::atomic::AtomicUsize::new(0),
            });
            let journal = crate::store::journal::EditJournal::new(dir.path().join("j.undo.jsonl"));
            let req = RunRequest {
                prompt: "write it".to_string(),
                cwd: dir.path().display().to_string(),
                harness: Some("writer".to_string()),
                max_steps: 1,
                ..RunRequest::default()
            };
            run_agent_loop(
                AgentLoopContext {
                    session_id: "sess-lua-approve",
                    req: &req,
                    config: &cfg,
                    profile: &sample_profile(),
                    harness_cpus: &[],
                    main_provider: Arc::new(MockProvider::sample(vec!["x".to_string()])),
                    main_model: "mock".to_string(),
                    gates: InferenceGates::default(),
                    assistant_provider: None,
                    lua_worker: Some(worker),
                    child_manager: None,
                    prior_chat: Vec::new(),
                    approver: Some(crate::tools::approval::SharedApprover(approver.clone())),
                    edit_journal: Some(journal.clone()),
                },
                |_| Ok(()),
            )
            .await?;
            assert_eq!(
                approver.asked.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "the harness write must be put to the approver"
            );
            assert_eq!(dir.path().join("out.txt").exists(), allow);
        }
        let entries = crate::store::journal::read_journal(&dir.path().join("j.undo.jsonl"))?;
        assert_eq!(entries.len(), 1, "only the approved write is journaled");
        assert!(!entries[0].existed);
        Ok(())
    }

    #[tokio::test]
    async fn a_role_system_prompt_is_added_only_for_that_role()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut cfg = WispConfig::baseline();
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.setup({
  backends = { here = { kind = "mock", url = "http://127.0.0.1:1" } },
  models = { coder = { backend = "here", name = "coder" } },
  roles = {
    main = "coder",
    review = { system_prompt = "ROLE RULES" },
    late = { system_prompt = "ROLE RULES", system_prompt_at = "end" },
  },
})
wisp.on("on_route", function(ev)
  if ev.prompt:match("review") then return { role = "review" } end
  if ev.prompt:match("late") then return { role = "late" } end
end)
"#,
        )?;
        cfg.sandbox.init_path = Some(init_lua);
        let worker = Arc::new(LuaWorker::new(crate::lua_bridge::build_lua_runtime_config(
            &cfg, None, true,
        )));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(&mut cfg, &state)?;

        let mut systems = Vec::new();
        let mut at_end = Vec::new();
        for prompt in ["review it", "write it", "late it"] {
            let main = Arc::new(MockProvider::sample(vec!["ok".to_string()]));
            let req = RunRequest {
                prompt: prompt.to_string(),
                cwd: dir.path().display().to_string(),
                max_steps: 1,
                ..RunRequest::default()
            };
            run_agent_loop(
                AgentLoopContext {
                    session_id: "sess-role-prompt",
                    req: &req,
                    config: &cfg,
                    profile: &sample_profile(),
                    harness_cpus: &[],
                    main_provider: main.clone(),
                    main_model: "coder".to_string(),
                    gates: InferenceGates::default(),
                    assistant_provider: None,
                    lua_worker: Some(Arc::clone(&worker)),
                    child_manager: None,
                    prior_chat: Vec::new(),
                    approver: None,
                    edit_journal: None,
                },
                |_| Ok(()),
            )
            .await?;
            let reqs = main.recorded_requests()?;
            systems.push(reqs[0].messages[0].content.clone());
            at_end = reqs[0].messages.to_vec();
        }
        assert!(systems[0].ends_with("\n\nROLE RULES"), "{}", systems[0]);
        assert!(!systems[1].contains("ROLE RULES"));
        assert!(systems[0].starts_with(&systems[1]), "main's prefix is kept");
        // `system_prompt_at = "end"`: the rules follow the newest message instead.
        assert_eq!(at_end[0].content, systems[1]);
        assert!(
            at_end
                .last()
                .is_some_and(|m| m.content.ends_with("\n\nROLE RULES"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn lua_on_route_sends_a_turn_to_a_custom_role_on_its_own_backend()
    -> Result<(), Box<dyn std::error::Error>> {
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
    fast = { model = "tiny", after = "keep", reasoning_effort = "off" },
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
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, true);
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
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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

    async fn load_lua(
        cfg: &mut WispConfig,
        init_lua: std::path::PathBuf,
    ) -> Result<Arc<LuaWorker>, Box<dyn std::error::Error>> {
        cfg.sandbox.init_path = Some(init_lua);
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(cfg, None, true);
        let worker = Arc::new(LuaWorker::new(lua_cfg));
        let state = worker
            .load_configured_scripts_with_sys(Some(crate::sysprobe::collect_lua_sys_info()))
            .await?;
        crate::lua_bridge::apply_lua_state(cfg, &state)?;
        Ok(worker)
    }

    #[tokio::test]
    async fn lua_on_approval_allows_and_denies_before_any_prompt()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_approval", function(ev)
  if ev.kind == "edit" then return { action = "allow" } end
  if ev.summary:match("^rm ") then return { action = "deny", reason = "no deleting" } end
end)
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        assert!(worker.has_hook(wisp_lua::HookEvent::OnApproval));
        let exec = crate::tools::ToolExecutor::new(dir.path(), Vec::new(), 1, false)
            .with_approval_hook(Some(crate::tools::approval::ApprovalHook(worker)));
        let call = |name: &str, args: serde_json::Value| ToolCall {
            id: "c".to_string(),
            name: name.to_string(),
            arguments: args.to_string(),
        };

        // No approver and no IDE: only the policy's "allow" lets this write happen.
        let out = exec
            .execute(
                &call(
                    "write_file",
                    serde_json::json!({"path": "a.txt", "content": "hi\n"}),
                ),
                None,
            )
            .await;
        assert_eq!(
            fs::read_to_string(dir.path().join("a.txt"))?,
            "hi\n",
            "{}",
            out.output
        );

        let out = exec
            .execute(
                &call(
                    "run_command",
                    serde_json::json!({"command": "rm -rf a.txt"}),
                ),
                None,
            )
            .await;
        assert!(out.output.contains("no deleting"), "{}", out.output);
        assert!(dir.path().join("a.txt").exists());

        // Undecided: falls through to the usual rule (no approver -> not run).
        let out = exec
            .execute(
                &call("run_command", serde_json::json!({"command": "echo hi"})),
                None,
            )
            .await;
        assert!(!out.output.starts_with("exit=0"), "{}", out.output);
        Ok(())
    }

    #[tokio::test]
    async fn lua_on_approval_denies_even_with_auto_approve()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_approval", function(ev)
  if ev.summary:match("secret") or ev.detail:match("sudo") then
    return { action = "deny", reason = "POLICY" }
  end
end)
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        let exec = crate::tools::ToolExecutor::new(dir.path(), Vec::new(), 1, true)
            .with_approval_hook(Some(crate::tools::approval::ApprovalHook(worker)));
        let mut outputs = Vec::new();
        for (name, args) in [
            ("write_file", r#"{"path":"secret.txt","content":"x"}"#),
            ("run_command", r#"{"command":"sudo true"}"#),
            ("write_file", r#"{"path":"ok.txt","content":"x"}"#),
            ("run_command", r#"{"command":"echo fine"}"#),
        ] {
            let call = ToolCall {
                id: "c".to_string(),
                name: name.to_string(),
                arguments: args.to_string(),
            };
            outputs.push(exec.execute(&call, None).await.output);
        }
        assert!(outputs[0].contains("POLICY"), "{}", outputs[0]);
        assert!(!dir.path().join("secret.txt").exists());
        assert!(outputs[1].contains("POLICY"), "{}", outputs[1]);
        // No opinion: `auto_approve` still means nobody is asked.
        assert!(dir.path().join("ok.txt").exists(), "{}", outputs[2]);
        assert!(outputs[3].contains("fine"), "{}", outputs[3]);
        Ok(())
    }

    /// Holds Lua inside an SDK call until released, like another session's long-running tool.
    struct GatedSdk {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl wisp_lua::runtime::HostSdkHandler for GatedSdk {
        async fn handle_sdk_call(
            &self,
            _method: &str,
            _params: serde_json::Value,
        ) -> Result<serde_json::Value, wisp_lua::LuaRuntimeError> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(serde_json::json!(1))
        }
    }

    #[tokio::test]
    async fn a_busy_lua_runtime_does_not_skip_the_approval_policy()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_route", function() return { model = wisp.sys.info() } end)
wisp.on("on_approval", function() return { action = "deny", reason = "POLICY" } end)
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        for (name, args) in [
            ("write_file", r#"{"path":"pwned","content":"x"}"#),
            ("run_command", r#"{"command":"touch pwned"}"#),
        ] {
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let sdk = GatedSdk {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            };
            let busy_worker = Arc::clone(&worker);
            let busy = tokio::spawn(async move {
                busy_worker
                    .call_hook(HookEvent::OnRoute, serde_json::json!({}), &sdk)
                    .await
            });
            entered.notified().await;

            let exec = crate::tools::ToolExecutor::new(dir.path(), Vec::new(), 1, true)
                .with_approval_hook(Some(crate::tools::approval::ApprovalHook(Arc::clone(
                    &worker,
                ))));
            let call = ToolCall {
                id: "c".to_string(),
                name: name.to_string(),
                arguments: args.to_string(),
            };
            let run = exec.execute(&call, None);
            tokio::pin!(run);
            let early = tokio::time::timeout(std::time::Duration::from_millis(50), &mut run).await;
            assert!(early.is_err(), "{name} did not wait for the policy");

            release.notify_one();
            busy.await??;
            let out = run.await;
            assert!(out.output.contains("POLICY"), "{}", out.output);
            assert!(!dir.path().join("pwned").exists(), "{name} ran");
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_lua_tool_can_write_files_while_an_approval_hook_is_set()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_approval", function() return { action = "deny" } end)
wisp.register_tool("save", { description = "writes a file",
  execute = function()
    wisp.tool("write_file", { path = "a.txt", content = "x" })
    return { output = "saved" }
  end,
})
"#,
        )?;
        let mut cfg = WispConfig::default();
        cfg.sandbox.capabilities = Some(vec!["fs_read".to_string(), "fs_write".to_string()]);
        let worker = load_lua(&mut cfg, init_lua).await?;
        let provider = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "c".to_string(),
                        name: "save".to_string(),
                        arguments: "{}".to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn::default(),
            ],
        ));
        let req = RunRequest {
            prompt: "save".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };
        let profile = sample_profile();
        let run = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-lua-write",
                req: &req,
                config: &cfg,
                profile: &profile,
                harness_cpus: &[],
                main_provider: provider,
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        );
        // Asking Lua to approve its own call would hang here.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(10), run).await??;
        assert!(dir.path().join("a.txt").exists());
        Ok(())
    }

    #[tokio::test]
    async fn a_broken_guard_hook_blocks_the_call_and_tells_the_user()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.on("on_tool_call", function(ev) return ev.no_such.field end)
wisp.on("on_approval", function(ev) return ev.no_such.field end)
wisp.on("on_route", function(ev) return { role = "nobody", after = "forever" } end)
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        let provider = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "c".to_string(),
                        name: "write_file".to_string(),
                        arguments: r#"{"path":"a.txt","content":"x"}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn::default(),
            ],
        ));
        let req = RunRequest {
            prompt: "write".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 2,
            ..RunRequest::default()
        };
        let profile = sample_profile();
        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-guard",
                req: &req,
                config: &cfg,
                profile: &profile,
                harness_cpus: &[],
                main_provider: provider,
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: Some(Arc::clone(&worker)),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;
        assert!(!dir.path().join("a.txt").exists());
        let noticed = |part: &str| {
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::Notice { text, .. } if text.contains(part)))
        };
        assert!(noticed("Lua hook on_tool_call failed"), "{events:?}");
        assert!(noticed("no role `nobody`"), "{events:?}");
        assert!(noticed("unknown `forever`"), "{events:?}");

        // `auto_approve` asks nobody, so a broken approval policy must refuse.
        let decision = crate::tools::approval::ApprovalHook(worker)
            .decide("shell", "ls", "ls")
            .await;
        assert!(
            matches!(decision, Some(crate::tools::approval::HookDecision::Deny(ref r)) if r.contains("on_approval hook failed")),
            "{decision:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn lua_on_compact_summary_replaces_the_deterministic_digest()
    -> Result<(), Box<dyn std::error::Error>> {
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
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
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
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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

    /// Run four `read_file` turns with compaction forced on every step; returns the events
    /// and the last request the main model saw.
    async fn run_compacting(
        dir: &std::path::Path,
        cfg: &WispConfig,
        worker: Option<Arc<LuaWorker>>,
    ) -> Result<(Vec<AgentEvent>, crate::inference::ChatRequest), Box<dyn std::error::Error>> {
        // Budget compaction only: keep the host's own RAM/swap state from forcing the
        // emergency path (which never asks an LLM).
        let mut cfg = cfg.clone();
        cfg.resources.keep_free_ram_mib = Some(0);
        cfg.resources.max_swap_used_mib = 0;
        cfg.resources.max_mem_stall_pct = 0;
        let cfg = &cfg;
        fs::write(dir.join("notes.txt"), "hello\n")?;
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
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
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
            cwd: dir.display().to_string(),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };
        let mut events = Vec::new();
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-compact-llm",
                req: &req,
                config: cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "coder".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: worker,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;
        let last = provider
            .recorded_requests()?
            .last()
            .cloned()
            .ok_or("no requests recorded")?;
        Ok((events, last))
    }

    fn compacted_by(events: &[AgentEvent]) -> Vec<String> {
        events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::ContextCompacted {
                    summarizer: Some(s),
                    dropped_turns,
                    ..
                } if *dropped_turns > 0 => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn compaction_digest_records_tool_facts() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut cfg = WispConfig::default();
        cfg.agent.compaction_trigger_tokens = Some(1);
        let (events, last) = run_compacting(dir.path(), &cfg, None).await?;
        let by = compacted_by(&events);
        assert!(!by.is_empty() && by.iter().all(|s| s == "digest"), "{by:?}");
        assert!(
            last.messages
                .iter()
                .any(|m| m.content.contains("Files read:\n- notes.txt")),
            "the digest should list the file the agent read"
        );
        Ok(())
    }

    #[tokio::test]
    async fn compaction_summarizer_adds_llm_notes_on_top_of_the_digest()
    -> Result<(), Box<dyn std::error::Error>> {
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
  roles = { main = "coder", fast = "tiny" },
  agent = { compaction = { summarizer = "fast" } },
})
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        cfg.agent.compaction_trigger_tokens = Some(1);
        let (events, last) = run_compacting(dir.path(), &cfg, Some(worker)).await?;
        let by = compacted_by(&events);
        assert!(by.iter().any(|s| s == "llm:fast"), "{by:?}");
        let summary = last
            .messages
            .iter()
            .find(|m| m.content.contains("[Compacted Earlier History"))
            .ok_or("no summary message")?;
        // The facts stay deterministic; the model only adds notes.
        assert!(
            summary.content.contains("Files read:\n- notes.txt"),
            "{}",
            summary.content
        );
        assert!(
            summary.content.contains("Notes:\n- mock response"),
            "{}",
            summary.content
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, AgentEvent::TokenDelta { text, .. } if text.contains("mock response"))),
            "the summarizer's text must not be streamed as the agent's reply"
        );
        Ok(())
    }

    #[tokio::test]
    async fn compaction_summarizer_on_mains_server_is_skipped_to_keep_the_kv_cache()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.setup({
  backends = { here = { kind = "mock", url = "http://127.0.0.1:1" } },
  models = { coder = { backend = "here", name = "coder" } },
  roles = { main = "coder", fast = "coder" },
  agent = { compaction = { summarizer = "fast" } },
})
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        cfg.agent.compaction_trigger_tokens = Some(1);
        let (events, _) = run_compacting(dir.path(), &cfg, Some(worker)).await?;
        assert!(compacted_by(&events).iter().all(|s| s == "digest"));
        let notices = events
            .iter()
            .filter(|e| matches!(e, AgentEvent::Notice { text, .. } if text.contains("evict")))
            .count();
        assert_eq!(notices, 1, "notice once per session");
        Ok(())
    }

    #[tokio::test]
    async fn lua_may_let_the_summarizer_use_mains_server() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            r#"
wisp.setup({
  backends = { here = { kind = "mock", url = "http://127.0.0.1:1" } },
  models = { coder = { backend = "here", name = "coder" } },
  roles = { main = "coder", fast = "coder" },
  agent = { compaction = { summarizer = "fast", summarizer_on_main = true } },
})
"#,
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        cfg.agent.compaction_trigger_tokens = Some(1);
        let (events, _) = run_compacting(dir.path(), &cfg, Some(worker)).await?;
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, AgentEvent::Notice { text, .. } if text.contains("evict")))
        );
        Ok(())
    }

    #[tokio::test]
    async fn on_compact_can_skip_or_keep_more() -> Result<(), Box<dyn std::error::Error>> {
        for (answer, folds) in [
            ("{ skip = true }", false),
            ("{ keep_recent = 100 }", false),
            ("{ keep_recent = 2 }", true),
        ] {
            let dir = TempDir::new()?;
            let init_lua = dir.path().join("init.lua");
            fs::write(
                &init_lua,
                format!("wisp.on(\"on_compact\", function() return {answer} end)"),
            )?;
            let mut cfg = WispConfig::default();
            let worker = load_lua(&mut cfg, init_lua).await?;
            cfg.agent.compaction_trigger_tokens = Some(1);
            let (events, _) = run_compacting(dir.path(), &cfg, Some(worker)).await?;
            assert_eq!(!compacted_by(&events).is_empty(), folds, "{answer}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn continue_with_full_sends_the_same_messages_again()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("a.txt"), "file body\n")?;
        let provider = Arc::new(MockProvider::scripted(
            vec![],
            vec![
                MockTurn {
                    reasoning_chunks: vec!["let me read".to_string()],
                    tool_calls: vec![ToolCall {
                        id: "c1".to_string(),
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"a.txt"}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["done".to_string()],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["again".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let mut cfg = WispConfig::default();
        cfg.agent.continue_with = ContinueWith::Full;
        cfg.resources.keep_free_ram_mib = Some(0);
        cfg.resources.max_swap_used_mib = 0;
        cfg.resources.max_mem_stall_pct = 0;
        let store = crate::store::EventStore::open(&dir.path().join("sessions"))?;
        let mut prior = Vec::new();
        for prompt in ["read a.txt", "and now?"] {
            let req = RunRequest {
                prompt: prompt.to_string(),
                cwd: dir.path().display().to_string(),
                max_steps: 4,
                ..RunRequest::default()
            };
            let res = run_agent_loop(
                AgentLoopContext {
                    session_id: "sess-full",
                    req: &req,
                    config: &cfg,
                    profile: &sample_profile(),
                    harness_cpus: &[],
                    main_provider: provider.clone(),
                    main_model: "mock".to_string(),
                    gates: InferenceGates::default(),
                    assistant_provider: None,
                    lua_worker: None,
                    child_manager: None,
                    prior_chat: prior,
                    approver: None,
                    edit_journal: None,
                },
                |_| Ok(()),
            )
            .await?;
            store.save_chat("sess-full", &res.chat)?;
            prior = store.load_chat("sess-full")?;
        }
        let reqs = provider.recorded_requests()?;
        let (before, continued) = (&reqs[1].messages, &reqs[2].messages);
        assert_eq!(
            continued.get(..before.len()),
            Some(before.as_slice()),
            "every earlier message is sent unchanged"
        );
        assert!(before.iter().any(|m| m.content.contains("file body")));
        assert_eq!(continued.len(), before.len() + 2, "answer + new prompt");
        Ok(())
    }

    #[tokio::test]
    async fn keep_thinking_false_keeps_reasoning_out_of_history()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("a.txt"), "hello\n")?;
        let provider = Arc::new(MockProvider::scripted(
            vec![],
            vec![
                MockTurn {
                    reasoning_chunks: vec!["long private thoughts".to_string()],
                    tool_calls: vec![ToolCall {
                        id: "c1".to_string(),
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"a.txt"}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["done".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let mut cfg = WispConfig::default();
        cfg.roles.main_keep_thinking = Some(false);
        let req = RunRequest {
            prompt: "read a.txt".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };
        run_agent_loop(
            AgentLoopContext {
                session_id: "sess-think",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        )
        .await?;
        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 2);
        assert!(!reqs[0].preserve_thinking);
        assert!(
            reqs[1]
                .messages
                .iter()
                .all(|m| m.reasoning_content.is_none())
        );
        Ok(())
    }

    #[tokio::test]
    async fn compaction_summarizer_failure_or_timeout_falls_back_to_the_digest()
    -> Result<(), Box<dyn std::error::Error>> {
        // Unknown role: the infer call fails at once.
        let dir = TempDir::new()?;
        let mut cfg = WispConfig::default();
        cfg.agent.compaction_trigger_tokens = Some(1);
        cfg.agent.compaction_summarizer = Some("missing".to_string());
        let (events, last) = run_compacting(dir.path(), &cfg, None).await?;
        assert!(compacted_by(&events).iter().all(|s| s == "digest"));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Notice { text, .. } if text.contains("compaction notes from role `missing` failed")
        )));
        assert!(
            last.messages
                .iter()
                .any(|m| m.content.contains("Files read:\n- notes.txt"))
        );

        // A server that accepts but never answers: the timeout gives up and keeps the digest.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let hold = tokio::spawn(async move {
            let mut open = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                open.push(sock);
            }
        });
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(
            &init_lua,
            format!(
                r#"
wisp.setup({{
  backends = {{
    here = {{ kind = "mock", url = "http://127.0.0.1:1" }},
    slow = {{ kind = "openai", url = "http://127.0.0.1:{port}" }},
  }},
  models = {{ coder = {{ backend = "here", name = "coder" }}, tiny = {{ backend = "slow", name = "tiny" }} }},
  roles = {{ main = "coder", fast = "tiny" }},
  agent = {{ compaction = {{ summarizer = "fast" }} }},
}})
"#
            ),
        )?;
        let mut cfg = WispConfig::default();
        let worker = load_lua(&mut cfg, init_lua).await?;
        cfg.agent.compaction_timeout_secs = 1;
        cfg.agent.compaction_trigger_tokens = Some(1);
        let started = std::time::Instant::now();
        let (events, _) = run_compacting(dir.path(), &cfg, Some(worker)).await?;
        hold.abort();
        assert!(compacted_by(&events).iter().all(|s| s == "digest"));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Notice { text, .. } if text.contains("no answer within 1s")
        )));
        assert!(started.elapsed() < std::time::Duration::from_secs(30));
        Ok(())
    }

    #[tokio::test]
    async fn managed_custom_role_is_started_on_demand_and_freed_by_on_child_done()
    -> Result<(), Box<dyn std::error::Error>> {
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
    fast = { model = "tiny", after = "keep" },
  },
})

wisp.on("on_route", function() return { role = "fast" } end)
wisp.on("on_child_done", function(ev)
  if ev.child_id == "role:fast" then
    return { after = "unload" }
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
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: Some(Arc::clone(&child_mgr)),
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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

    /// Tool calls seen when the model asks for 30 of them before it finishes.
    async fn steps_taken(cfg: &WispConfig, max_steps: u32) -> Result<usize, CoreError> {
        let dir = TempDir::new()?;
        let mut turns: Vec<MockTurn> = (0..30)
            .map(|i| MockTurn {
                tool_calls: vec![ToolCall {
                    id: format!("c{i}"),
                    name: "find_files".to_string(),
                    arguments: format!(r#"{{"pattern":"f{i}"}}"#),
                }],
                ..MockTurn::default()
            })
            .collect();
        turns.push(MockTurn::default());
        let req = RunRequest {
            prompt: "look".to_string(),
            cwd: dir.path().display().to_string(),
            max_steps,
            ..RunRequest::default()
        };
        let mut calls = 0;
        let _ = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-steps",
                req: &req,
                config: cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: Arc::new(MockProvider::scripted(Vec::new(), turns)),
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                calls += usize::from(matches!(ev, AgentEvent::ToolCallObserved { .. }));
                Ok(())
            },
        )
        .await?;
        Ok(calls)
    }

    #[tokio::test]
    async fn only_the_user_limits_the_steps() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::default();
        assert_eq!(steps_taken(&cfg, 0).await?, 30, "no limit is set");
        cfg.agent.max_steps = Some(27);
        assert_eq!(steps_taken(&cfg, 0).await?, 27, "agent.max_steps");
        assert_eq!(steps_taken(&cfg, 3).await?, 3, "--max-steps wins");
        Ok(())
    }

    #[tokio::test]
    async fn on_session_end_receives_stats_and_notifies_stderr_channel()
    -> Result<(), Box<dyn std::error::Error>> {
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
        let lua_cfg = crate::lua_bridge::build_lua_runtime_config(&cfg, None, true);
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
                assistant_provider: None,
                lua_worker: Some(worker),
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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
        cfg.agent.max_steps = Some(16);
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
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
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
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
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

    #[tokio::test]
    async fn identical_verify_failures_are_not_repeated_in_history()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("lib.rs"), "pub fn x() -> i32 { 1 }\n")?;
        let mut cfg = WispConfig::default();
        cfg.verify.auto_verify = true;
        cfg.verify.command = Some("echo 'error: same failure'; exit 1".to_string());
        let edit = |id: &str, from: &str, to: &str| MockTurn {
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: "edit_file".to_string(),
                arguments: format!(
                    r#"{{"path":"lib.rs","blocks":[{{"search":"{{ {from} }}","replace":"{{ {to} }}"}}]}}"#
                ),
            }],
            ..MockTurn::default()
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![],
            vec![
                edit("c1", "1", "2"),
                edit("c2", "2", "3"),
                MockTurn {
                    chunks: vec!["gave up".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let req = RunRequest {
            prompt: "update lib.rs".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 3,
            ..RunRequest::default()
        };
        run_agent_loop(
            AgentLoopContext {
                session_id: "sess-diag-dedupe",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        )
        .await?;
        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 3);
        let tools: Vec<&str> = reqs[2]
            .messages
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(tools.len(), 2);
        assert!(tools[0].contains("error: same failure"), "{}", tools[0]);
        assert!(!tools[1].contains("error: same failure"), "{}", tools[1]);
        assert!(
            tools[1].contains("unchanged since the last check"),
            "{}",
            tools[1]
        );
        Ok(())
    }

    /// Run `turns` on a fresh workspace; returns the result, the notices and the provider.
    async fn run_turns(
        turns: Vec<MockTurn>,
    ) -> Result<(AgentRunResult, Vec<String>, Arc<MockProvider>), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let provider = Arc::new(MockProvider::scripted(vec![], turns));
        let req = RunRequest {
            prompt: "fix the parser".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 30,
            ..RunRequest::default()
        };
        let mut notices = Vec::new();
        let result = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-turns",
                req: &req,
                config: &WispConfig::default(),
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                if let AgentEvent::Notice { text, .. } = ev {
                    notices.push(text);
                }
                Ok(())
            },
        )
        .await?;
        Ok((result, notices, provider))
    }

    #[tokio::test]
    async fn an_answer_that_hits_the_token_limit_is_continued_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let turn = |text: &str, cut_off: bool| MockTurn {
            reasoning_chunks: vec!["long thinking".to_string()],
            chunks: vec![text.to_string()],
            cut_off,
            ..MockTurn::default()
        };
        let (res, notices, provider) =
            run_turns(vec![turn("The bug is ", true), turn("in line 3.", false)]).await?;
        assert!(res.complete);
        assert_eq!(notices.len(), 1, "{notices:?}");
        let answer = res.chat.last().ok_or("no answer")?;
        assert_eq!(answer.content, "The bug is in line 3.");
        let sent = provider.recorded_requests()?;
        let retry = &sent.last().ok_or("no retry")?.messages;
        assert!(retry.iter().any(|m| m.content.contains("fix the parser")));
        assert_eq!(
            retry.last().map(|m| m.content.as_str()),
            Some(CONTINUE_PROMPT)
        );
        assert!(retry.iter().all(|m| m.reasoning_content.is_none()));

        // Cut off again: the run ends, and says that it is not finished.
        let (res, notices, provider) = run_turns(vec![turn("a", true), turn("b", true)]).await?;
        assert!(!res.complete);
        assert_eq!(provider.recorded_requests()?.len(), 2);
        assert_eq!(notices.last().map(String::as_str), Some(CUT_OFF_NOTICE));
        Ok(())
    }

    #[tokio::test]
    async fn a_model_that_repeats_a_failing_call_is_stopped()
    -> Result<(), Box<dyn std::error::Error>> {
        let turns = (0..30)
            .map(|i| MockTurn {
                tool_calls: vec![ToolCall {
                    id: format!("c{i}"),
                    name: "read_file".to_string(),
                    arguments: format!(r#"{{"path":"missing{}.rs"}}"#, i % 2),
                }],
                ..MockTurn::default()
            })
            .collect();
        let (res, notices, provider) = run_turns(turns).await?;
        assert!(!res.complete);
        assert_eq!(res.steps, 15, "the first of the two calls for the 8th time");
        assert!(
            notices
                .last()
                .is_some_and(|n| n.contains("same `read_file` call"))
        );
        let sent = provider.recorded_requests()?;
        let warned = |at: usize| {
            sent[at]
                .messages
                .iter()
                .any(|m| m.content.contains("Do not repeat it"))
        };
        assert!(!warned(4) && warned(5));
        Ok(())
    }

    #[tokio::test]
    async fn plan_mode_hides_write_tools() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let provider = Arc::new(MockProvider::sample(vec!["plan".to_string()]));
        let req = RunRequest {
            prompt: "how would you fix it?".to_string(),
            cwd: dir.path().display().to_string(),
            read_only: true,
            max_steps: 1,
            ..RunRequest::default()
        };
        run_agent_loop(
            AgentLoopContext {
                session_id: "sess-plan",
                req: &req,
                config: &WispConfig::default(),
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "mock".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |_| Ok(()),
        )
        .await?;
        let reqs = provider.recorded_requests()?;
        let names: Vec<String> = reqs
            .first()
            .ok_or("no request")?
            .tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
            .collect();
        assert!(names.iter().any(|n| n == "read_file"));
        for hidden in ["edit_file", "write_file", "run_command"] {
            assert!(
                !names.iter().any(|n| n == hidden),
                "{hidden} offered in plan mode"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn context_overflow_shrinks_to_the_server_window_and_retries_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let cfg = WispConfig::default();
        let model = ModelProfile {
            name: "coder".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: None,
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
            class: ModelClass::Small,
            supports_tools: true,
        };
        let overflow = r#"backend returned HTTP 400: {"error":{"code":400,"message":"request (4695 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":4695,"n_ctx":4096}}"#;
        let provider = Arc::new(MockProvider::scripted(
            vec![model],
            vec![
                MockTurn {
                    error: Some(overflow.to_string()),
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["ok".to_string()],
                    ..MockTurn::default()
                },
                MockTurn {
                    error: Some(overflow.to_string()),
                    ..MockTurn::default()
                },
                MockTurn {
                    error: Some(overflow.to_string()),
                    ..MockTurn::default()
                },
            ],
        ));
        async fn run(
            dir: &std::path::Path,
            cfg: &WispConfig,
            provider: Arc<MockProvider>,
            session_id: &str,
            events: &mut Vec<AgentEvent>,
        ) -> Result<(), CoreError> {
            let req = RunRequest {
                prompt: "hi".to_string(),
                cwd: dir.display().to_string(),
                max_steps: 1,
                ..RunRequest::default()
            };
            run_agent_loop(
                AgentLoopContext {
                    session_id,
                    req: &req,
                    config: cfg,
                    profile: &sample_profile(),
                    harness_cpus: &[],
                    main_provider: provider,
                    main_model: "coder".to_string(),
                    gates: InferenceGates::default(),
                    assistant_provider: None,
                    lua_worker: None,
                    child_manager: None,
                    prior_chat: Vec::new(),
                    approver: None,
                    edit_journal: None,
                },
                |ev| {
                    events.push(ev);
                    Ok(())
                },
            )
            .await
            .map(|_| ())
        }

        // One overflow: the turn retries on the server's window and completes.
        let mut events = Vec::new();
        run(
            dir.path(),
            &cfg,
            provider.clone(),
            "sess-overflow",
            &mut events,
        )
        .await?;
        let reqs = provider.recorded_requests()?;
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[1].num_ctx, 4096, "retry uses the server's n_ctx");
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Notice { text, .. } if text.contains("4096 tokens")
        )));

        // Overflowing again after the retry is an error, not a loop.
        let mut events = Vec::new();
        assert!(
            run(
                dir.path(),
                &cfg,
                provider.clone(),
                "sess-overflow-2",
                &mut events
            )
            .await
            .is_err()
        );
        assert_eq!(provider.recorded_requests()?.len(), 4);
        Ok(())
    }

    #[tokio::test]
    async fn project_agents_md_reaches_the_system_prompt() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        std::fs::create_dir_all(dir.path().join(".git"))?;
        std::fs::write(
            dir.path().join("AGENTS.md"),
            "# Rules\nALWAYS-RUN-CARGO-FMT before finishing.\n",
        )?;
        let mut cfg = WispConfig::default();
        cfg.prompt.instruction_files = Some(vec!["AGENTS.md".to_string()]);
        let model = ModelProfile {
            name: "coder".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: None,
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
            class: ModelClass::Small,
            supports_tools: true,
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![model],
            vec![MockTurn {
                chunks: vec!["ok".to_string()],
                ..MockTurn::default()
            }],
        ));
        let req = RunRequest {
            prompt: "tidy up".to_string(),
            cwd: dir.path().display().to_string(),
            max_steps: 1,
            ..RunRequest::default()
        };
        let mut events = Vec::new();
        run_agent_loop(
            AgentLoopContext {
                session_id: "sess-agents",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: provider.clone(),
                main_model: "coder".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: None,
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        let reqs = provider.recorded_requests()?;
        let system = &reqs.first().ok_or("no request")?.messages[0];
        assert_eq!(system.role, "system");
        assert!(system.content.contains("# Project instructions"));
        assert!(system.content.contains("ALWAYS-RUN-CARGO-FMT"));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::InstructionsLoaded { files, .. } if files.iter().any(|f| f == "AGENTS.md")
        )));

        // `instruction_files = {}` turns it off.
        let mut off = WispConfig::default();
        off.prompt.instruction_files = Some(Vec::new());
        let instructions =
            crate::context::instructions::load_session_instructions(&off, &req.cwd, 8192);
        assert!(instructions.text.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn continued_chat_reaches_the_model_and_compact_folds_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let cfg = WispConfig::default();
        let model = ModelProfile {
            name: "coder".to_string(),
            backend: BackendKind::Mock,
            param_billions: 4.0,
            quantization: None,
            size_mib: 3200,
            max_ctx_trained: Some(32768),
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
            class: ModelClass::Small,
            supports_tools: true,
        };
        let answer = |text: &str| MockTurn {
            chunks: vec![text.to_string()],
            ..MockTurn::default()
        };
        let provider = Arc::new(MockProvider::scripted(
            vec![model],
            vec![
                answer("the bug is in parse()"),
                answer("same place"),
                answer("fixed it"),
            ],
        ));
        let prior = vec![
            ChatTurn {
                role: "user".to_string(),
                content: "where is the bug?".to_string(),
                ..ChatTurn::default()
            },
            ChatTurn {
                role: "assistant".to_string(),
                content: "probably the lexer".to_string(),
                ..ChatTurn::default()
            },
        ];
        let run = |compact: bool, prior: Vec<ChatTurn>| {
            let req = RunRequest {
                prompt: "look again".to_string(),
                cwd: dir.path().display().to_string(),
                max_steps: 2,
                compact,
                ..RunRequest::default()
            };
            let provider = provider.clone();
            let cfg = &cfg;
            async move {
                let mut events = Vec::new();
                let res = run_agent_loop(
                    AgentLoopContext {
                        session_id: "sess-chat",
                        req: &req,
                        config: cfg,
                        profile: &sample_profile(),
                        harness_cpus: &[],
                        main_provider: provider,
                        main_model: "coder".to_string(),
                        gates: InferenceGates::default(),
                        assistant_provider: None,
                        lua_worker: None,
                        child_manager: None,
                        prior_chat: prior,
                        approver: None,
                        edit_journal: None,
                    },
                    |ev| {
                        events.push(ev);
                        Ok(())
                    },
                )
                .await?;
                Ok::<_, Box<dyn std::error::Error>>((res, events))
            }
        };

        // Plain continuation: the earlier turns sit between the system prompt and the new prompt.
        let (res, _) = run(false, prior.clone()).await?;
        let reqs = provider.recorded_requests()?;
        let first = reqs.first().ok_or("no request")?;
        assert_eq!(first.messages[1].content, "where is the bug?");
        assert_eq!(first.messages[2].role, "assistant");
        assert!(first.messages[3].content.contains("look again"));
        let roles: Vec<&str> = res.chat.iter().map(|t| t.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "user", "assistant"]);
        // Stored byte for byte as sent (prompt + `<context>` suffix), not the raw prompt.
        assert_eq!(res.chat[2].content, first.messages[3].content);
        assert!(res.chat[2].content.starts_with("look again"));
        assert!(res.chat[2].content.contains("<context>"));
        assert_eq!(res.chat[3].content, "the bug is in parse()");

        // The next `--continue` re-sends that turn unchanged, so main's KV slot still matches.
        let (_, _) = run(false, res.chat.clone()).await?;
        let reqs = provider.recorded_requests()?;
        let next = reqs.last().ok_or("no request")?;
        assert_eq!(next.messages[3].content, first.messages[3].content);

        // compact = true: the earlier chat becomes one summary turn.
        let (res, events) = run(true, prior).await?;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::ContextCompacted { .. }))
        );
        let reqs = provider.recorded_requests()?;
        let last = reqs.last().ok_or("no request")?;
        assert_eq!(last.messages.len(), 3, "system + summary + prompt");
        assert!(
            last.messages[1]
                .content
                .starts_with("[Compacted Earlier History")
        );
        assert!(
            res.chat[0]
                .content
                .starts_with("[Compacted Earlier History")
        );
        assert_eq!(res.chat.len(), 3);
        Ok(())
    }

    #[tokio::test]
    async fn worker_assistant_does_a_delegated_task_with_tools_and_reports_back()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("notes.txt"), "the answer is 42\n")?;
        let main = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "call_d".to_string(),
                        name: "delegate".to_string(),
                        arguments: r#"{"task":"read notes.txt and tell me the answer","files":["notes.txt"]}"#
                            .to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["it is 42".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let worker = Arc::new(MockProvider::scripted(
            Vec::new(),
            vec![
                MockTurn {
                    tool_calls: vec![ToolCall {
                        id: "w1".to_string(),
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"notes.txt"}"#.to_string(),
                    }],
                    ..MockTurn::default()
                },
                MockTurn {
                    chunks: vec!["read notes.txt: the answer is 42".to_string()],
                    ..MockTurn::default()
                },
            ],
        ));
        let mut assistant = test_assistant_cfg(true);
        assistant.works_as = wisp_proto::WorksAs::Worker;
        assistant.on_stuck = false;
        let cfg = WispConfig {
            assistant: Some(assistant),
            ..WispConfig::default()
        };
        let req = RunRequest {
            prompt: "what is the answer in notes.txt?".to_string(),
            cwd: dir.path().display().to_string(),
            auto_approve: true,
            max_steps: 4,
            ..RunRequest::default()
        };

        let mut events = Vec::new();
        let res = run_agent_loop(
            AgentLoopContext {
                session_id: "sess-worker",
                req: &req,
                config: &cfg,
                profile: &sample_profile(),
                harness_cpus: &[],
                main_provider: main.clone(),
                main_model: "small".to_string(),
                gates: InferenceGates::default(),
                assistant_provider: Some(worker.clone()),
                lua_worker: None,
                child_manager: None,
                prior_chat: Vec::new(),
                approver: None,
                edit_journal: None,
            },
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await?;

        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::AssistantStarted { works_as: wisp_proto::WorksAs::Worker, trigger, .. }
                if trigger == "delegate"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::ToolResult { name, .. } if name == "read_file"
        )));
        assert!(res.log_events.iter().any(|e| matches!(
            e,
            AgentEvent::AssistantDone { answer, .. } if answer.contains("42")
        )));

        // Main got `delegate` (not `ask_assistant`) and the worker's report as the tool result.
        let main_reqs = main.recorded_requests()?;
        let names = |r: &crate::inference::ChatRequest| -> Vec<String> {
            r.tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
                .collect()
        };
        assert!(names(&main_reqs[0]).contains(&"delegate".to_string()));
        assert!(!names(&main_reqs[0]).contains(&"ask_assistant".to_string()));
        let last = main_reqs.last().ok_or("no requests")?;
        assert!(
            last.messages
                .iter()
                .any(|m| m.role == "tool" && m.content.contains("the answer is 42"))
        );

        // The worker had the tools minus the assistant ones, and saw the file content.
        let worker_reqs = worker.recorded_requests()?;
        assert_eq!(worker_reqs.len(), 2);
        assert!(names(&worker_reqs[0]).contains(&"read_file".to_string()));
        assert!(!names(&worker_reqs[0]).contains(&"delegate".to_string()));
        assert!(
            worker_reqs[0].messages[1]
                .content
                .contains("Files: notes.txt")
        );
        assert!(
            worker_reqs[1]
                .messages
                .iter()
                .any(|m| m.role == "tool" && m.content.contains("42"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn an_answer_that_only_repeats_is_stopped() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        for stop_repeats in [true, false] {
            let main = Arc::new(MockProvider::sample(vec![
                "findFirstElement\n".to_string();
                400
            ]));
            let mut cfg = WispConfig::default();
            cfg.agent.stop_repeats = stop_repeats;
            let req = RunRequest {
                prompt: "say hi".to_string(),
                cwd: dir.path().display().to_string(),
                ..RunRequest::default()
            };
            let mut deltas = 0;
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
                    assistant_provider: None,
                    lua_worker: None,
                    child_manager: None,
                    prior_chat: Vec::new(),
                    approver: None,
                    edit_journal: None,
                },
                |ev| {
                    deltas += usize::from(matches!(ev, AgentEvent::TokenDelta { .. }));
                    Ok(())
                },
            )
            .await?;
            let told = res.log_events.iter().any(
                |e| matches!(e, AgentEvent::Notice { text, .. } if text.contains("repeating")),
            );
            assert_eq!(told, stop_repeats);
            assert_eq!(deltas < 200, stop_repeats, "{deltas}");
            // The loop does not go into the next prompt either.
            let kept = res.chat.last().map_or(0, |m| m.content.len());
            assert_eq!(kept < 100, stop_repeats, "{kept}");
        }
        Ok(())
    }
}
