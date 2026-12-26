//! Host SDK RPC bridge exposing `wisp.infer`, `wisp.tool`, `wisp.ide`, `wisp.child`, and `wisp.sys` to Lua.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::{Mutex, mpsc};
use wisp_ide::DynIdeBridge;
use wisp_lua::LuaRuntimeError;
use wisp_lua::runtime::HostSdkHandler;
use wisp_proto::{AdaptiveProfile, AgentEvent, ChildLifelinePolicy, DiffHunk, HostCapabilities};

use crate::child_manager::{ChildAcquireRequest, ChildFinishOutcome, ChildLifecycleManager};
use crate::config::WispConfig;
use crate::config::parsers::{after_from_lua, parse_reasoning_effort};
use crate::context::budget::{
    DEFAULT_CHARS_PER_TOKEN, DEFAULT_HEAD_LINES, DEFAULT_MAX_TOOL_BYTES, DEFAULT_TAIL_LINES,
    estimate_tokens_at, truncate_tool_output,
};
use crate::gates::Gate;
use crate::inference::llamacpp::take_start_notices;
use crate::inference::{
    ChatMessage, ChatRequest, InferenceProvider, ToolCall, collect_stream_events,
    pre_serialize_tools,
};
use crate::routing::{MAIN_ROLE, ResolvedRole, RoleRegistry};
use crate::sysprobe::collect_lua_sys_info;
use crate::tools::{ToolExecutionOutcome, ToolExecutor, run_bounded_shell, tool_schemas_filtered};

/// Host SDK bridge servicing `wisp.infer`, `wisp.tool`, `wisp.ide`, `wisp.child`, and system primitives from Lua.
pub struct CoreSdkBridge {
    /// Active session ID for streamed [`AgentEvent`]s.
    pub session_id: String,
    /// Active working directory for shell verification / tools.
    pub cwd: String,
    /// Layered runtime configuration snapshot.
    pub config: WispConfig,
    /// Host capabilities snapshot.
    pub host: HostCapabilities,
    /// Every role of this run (`main` plus custom roles), resolved to providers.
    pub roles: Arc<RoleRegistry>,
    /// Computed adaptive profile.
    pub profile: AdaptiveProfile,
    /// Harness CPU IDs reported to `wisp.sys.cpus()`.
    pub harness_cpus: Vec<usize>,
    /// Tool executor used by `wisp.tool(...)`.
    pub executor: ToolExecutor,
    /// Shared optional IDE connection (`wisp-ide`).
    pub ide: Arc<Mutex<Option<DynIdeBridge>>>,
    /// On-demand role servers (`wisp.child.*`).
    pub child_manager: Arc<ChildLifecycleManager>,
    /// Event stream sender forwarding streamed deltas back to CLI/IDE.
    pub event_tx: mpsc::Sender<AgentEvent>,
    /// Optional OS nice level passed to background commands.
    pub nice_level: Option<i8>,
    /// Plan mode: nothing may write files, and only `tools.allow_commands` may run. Must match
    /// `executor`.
    pub read_only: bool,
}

/// A role's provider for one SDK call, plus the child lease to finish afterwards.
struct RoleLease {
    provider: Arc<dyn InferenceProvider>,
    model: String,
    threads: Option<usize>,
    gate: Option<Gate>,
    child: Option<(String, ChildLifelinePolicy, bool)>,
}

#[async_trait]
impl HostSdkHandler for CoreSdkBridge {
    async fn handle_sdk_call(&self, method: &str, params: Value) -> Result<Value, LuaRuntimeError> {
        match method {
            "infer" => self.sdk_infer(params).await,
            "tool" => self.sdk_tool(params).await,
            "ide_snapshot" => self.sdk_ide_snapshot().await,
            "ide_propose_diff" => self.sdk_ide_propose_diff(params).await,
            "ide_approve" => self.sdk_ide_approve(params).await,
            "ide_reload" => self.sdk_ide_reload(params).await,
            "child_release" => self.sdk_child_release(params).await,
            "child_status" => Ok(
                serde_json::to_value(self.child_manager.list_children().await)
                    .unwrap_or(Value::Null),
            ),
            "models_list" => self.sdk_models_list().await,
            "models_unload" => self.sdk_models_unload(params).await,
            "verify_run" => self.sdk_verify_run(params).await,
            "http_get" => sdk_http_get(&params).await,
            "config_get" => Ok(self.sdk_config_get()),
            "truncate" => Ok(self.sdk_truncate(params)),
            "estimate_tokens" => self.sdk_estimate_tokens(&params),
            "sys_info" => Ok(serde_json::to_value(collect_lua_sys_info()).unwrap_or(Value::Null)),
            "cpus" => Ok(serde_json::json!({ "harness_cpus": self.harness_cpus })),
            "erase_slot" => {
                let slot = params
                    .get("slot_id")
                    .and_then(Value::as_i64)
                    .and_then(|n| i32::try_from(n).ok())
                    .unwrap_or(self.roles.main().id_slot);
                self.roles
                    .main()
                    .provider
                    .erase_slot(slot)
                    .await
                    .map_err(|e| LuaRuntimeError::Runtime(format!("wisp.llama.erase_slot: {e}")))?;
                Ok(serde_json::json!({ "erased": slot }))
            }
            "emit" => {
                if let Some(text) = params.get("text").and_then(Value::as_str) {
                    let _ = self
                        .event_tx
                        .send(AgentEvent::TokenDelta {
                            session_id: self.session_id.clone(),
                            text: text.to_string(),
                        })
                        .await;
                }
                Ok(serde_json::json!({ "ok": true }))
            }
            "notify" => {
                if let Some(text) = params.get("text").and_then(Value::as_str) {
                    let _ = self
                        .event_tx
                        .send(AgentEvent::Notice {
                            session_id: self.session_id.clone(),
                            text: text.to_string(),
                        })
                        .await;
                }
                Ok(serde_json::json!({ "ok": true }))
            }
            other => Err(LuaRuntimeError::Runtime(format!(
                "unknown Host SDK method '{other}'"
            ))),
        }
    }
}

impl CoreSdkBridge {
    fn role(&self, name: &str) -> Result<&ResolvedRole, LuaRuntimeError> {
        self.roles.get(name).ok_or_else(|| {
            LuaRuntimeError::Runtime(format!(
                "unknown role '{name}' (have: {})",
                self.roles.names().join(", ")
            ))
        })
    }

    /// Resolve `name` to a provider, starting its on-demand server when needed. A child lease is
    /// taken for on-demand roles, and for others when `child_id` or `lifeline` asks for one.
    async fn lease_role(
        &self,
        name: &str,
        child_id: Option<&str>,
        lifeline: Option<ChildLifelinePolicy>,
        slot: Option<i32>,
    ) -> Result<RoleLease, LuaRuntimeError> {
        let role = self.role(name)?;
        let id_slot = slot.unwrap_or(role.id_slot);
        if role.on_demand.is_none() && child_id.is_none() && lifeline.is_none() {
            return Ok(RoleLease {
                provider: Arc::clone(&role.provider),
                model: role.model.clone(),
                threads: role.threads,
                gate: role.gate.clone(),
                child: None,
            });
        }
        let child_id = child_id.map_or_else(|| format!("role:{name}"), ToString::to_string);
        let lifeline = lifeline.unwrap_or(role.lifeline);
        let acq = self
            .child_manager
            .acquire_child(ChildAcquireRequest {
                owner: &self.session_id,
                child_id: &child_id,
                role: name,
                model: &role.model,
                slot_id: id_slot,
                lifeline,
                config: &self.config,
                backend: role.on_demand.as_ref(),
                provider: Arc::clone(&role.provider),
            })
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        if acq.newly_spawned {
            let _ = self
                .event_tx
                .send(AgentEvent::ChildSpawned {
                    session_id: self.session_id.clone(),
                    child_id: acq.child_id.clone(),
                    role: acq.role.clone(),
                    model: acq.model.clone(),
                    managed_pid: acq.managed_pid,
                })
                .await;
        }
        for text in take_start_notices() {
            let _ = self
                .event_tx
                .send(AgentEvent::Notice {
                    session_id: self.session_id.clone(),
                    text,
                })
                .await;
        }
        Ok(RoleLease {
            provider: acq.provider,
            model: acq.model,
            threads: role.threads,
            gate: role.gate.clone(),
            child: Some((acq.child_id, lifeline, role.keep_on_error)),
        })
    }

    async fn finish_lease(&self, child: Option<(String, ChildLifelinePolicy, bool)>, failed: bool) {
        let Some((child_id, lifeline, keep_on_error)) = child else {
            return;
        };
        let outcome = self
            .child_manager
            .finish_child_as(
                Some(&self.session_id),
                &child_id,
                lifeline,
                failed && !keep_on_error,
            )
            .await;
        let ev = match outcome {
            Some(ChildFinishOutcome::Waiting { model, lifeline }) => AgentEvent::ChildWaiting {
                session_id: self.session_id.clone(),
                child_id,
                model,
                lifeline,
            },
            Some(ChildFinishOutcome::Released { model, reason }) => AgentEvent::ChildReleased {
                session_id: self.session_id.clone(),
                child_id,
                model,
                reason,
            },
            Some(ChildFinishOutcome::StillInUse) | None => return,
        };
        let _ = self.event_tx.send(ev).await;
    }

    /// Context size to ask for when `role` runs `model`: the configured `ctx` of a role on a
    /// server of its own, else main's. When `needed` tokens do not fit with room for a reply it
    /// is not below main's, which the history is kept within; following the history instead
    /// would make Ollama reload the model on every step.
    pub(crate) fn context_for(&self, role: &str, model: &str, main_ctx: u32, needed: u32) -> u32 {
        let own = self
            .roles
            .get(role)
            .filter(|r| !r.on_main_server && r.model == model)
            .and_then(|_| self.config.roles.custom.get(role)?.backend.as_ref())
            .and_then(|backend| backend.llama.ctx_size);
        match own {
            Some(own) if needed <= own / 8 * 7 => own,
            Some(own) => own.max(main_ctx),
            None => main_ctx,
        }
    }

    async fn sdk_infer(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        check_infer_options(&params)?;
        let role_name = params
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or(MAIN_ROLE);
        let role = self.role(role_name)?;
        let messages = infer_messages(&params, role)?;
        let lifeline = after_from_lua(&params)
            .map_err(|e| LuaRuntimeError::Runtime(format!("wisp.infer: {e}")))?;
        let child_id = params.get("child_id").and_then(Value::as_str);
        let reasoning_effort = params
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(parse_reasoning_effort)
            .transpose()
            .map_err(LuaRuntimeError::Runtime)?
            .or(role.reasoning_effort);

        // Same sampling as a routed turn on this role and effort, then the call's overrides.
        let mut sampling = self.roles.assign(role, reasoning_effort, 0).sampling;
        if let Some(samp) = params.get("sampling") {
            serde_json::from_value::<wisp_lua::LuaSamplingOverrides>(samp.clone())
                .map_err(|e| LuaRuntimeError::Runtime(format!("invalid wisp.infer sampling: {e}")))?
                .apply_to(&mut sampling);
        }

        let tools_vec = select_tools_for_lua(params.get("tools"), self.profile.max_tools_exposed);
        let tools_raw_json = pre_serialize_tools(&tools_vec);
        let id_slot = params
            .get("id_slot")
            .and_then(Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
            .or(Some(role.id_slot));
        let cache_prompt = params
            .get("cache_prompt")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let preserve_thinking = params
            .get("keep_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let grammar = params
            .get("grammar")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let response_format = params.get("response_format").cloned();
        let stop: Vec<String> = params
            .get("stop")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();

        let stop = if stop.is_empty() {
            self.config.prompt.stop.clone()
        } else {
            stop
        };
        let lease = self
            .lease_role(role_name, child_id, lifeline, id_slot)
            .await?;
        let model = params
            .get("model")
            .and_then(Value::as_str)
            .map_or_else(|| lease.model.clone(), ToString::to_string);
        let num_ctx = self.context_for(
            role_name,
            &model,
            self.profile.max_num_ctx,
            estimate_tokens_at(&messages, DEFAULT_CHARS_PER_TOKEN),
        );
        let req = ChatRequest {
            model,
            messages: Arc::from(messages),
            num_ctx,
            num_thread: lease.threads,
            keep_alive: None,
            id_slot,
            cache_prompt,
            reasoning_effort,
            preserve_thinking,
            sampling,
            tools: Arc::new(tools_vec),
            tools_raw_json,
            tool_choice: None,
            response_format,
            grammar,
            stop,
            chat_template_kwargs: self.config.prompt.chat_template_kwargs.clone(),
        };

        let res = self
            .execute_stream_with_gate(Arc::clone(&lease.provider), lease.gate.clone(), req)
            .await;
        self.finish_lease(lease.child, res.is_err()).await;
        res
    }

    async fn execute_stream_with_gate(
        &self,
        provider: Arc<dyn InferenceProvider>,
        gate: Option<Gate>,
        req: ChatRequest,
    ) -> Result<Value, LuaRuntimeError> {
        let _permit = match gate {
            Some(g) => Some(g.acquire().await),
            None => None,
        };

        let rx = provider
            .stream_chat(req)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;

        let tx = &self.event_tx;
        let sid = &self.session_id;
        let collected = collect_stream_events(rx, self.config.agent.stop_repeats, |delta| {
            let _ = tx.try_send(delta.into_event(sid));
            Ok::<(), crate::inference::InferenceError>(())
        })
        .await
        .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;

        let tool_calls_json: Vec<Value> = collected
            .tool_calls
            .into_iter()
            .map(|tc| {
                let parsed_args = serde_json::from_str::<Value>(&tc.arguments)
                    .unwrap_or(Value::String(tc.arguments));
                serde_json::json!({
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": parsed_args,
                })
            })
            .collect();

        Ok(serde_json::json!({
            "text": collected.text,
            "reasoning": collected.reasoning,
            "tool_calls": tool_calls_json,
            "stats": collected.stats,
            "stuck": collected.stuck,
            "cut_off": collected.cut_off,
        }))
    }

    async fn sdk_tool(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| LuaRuntimeError::Runtime("tool call missing 'name'".to_string()))?
            .to_string();
        let args_val = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        let arguments = if let Some(s) = args_val.as_str() {
            s.to_string()
        } else {
            serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string())
        };

        let call = ToolCall {
            id: format!("lua_{name}"),
            name: name.clone(),
            arguments,
        };
        let mut ide_guard = self.ide.lock().await;
        let outcome = self.executor.execute(&call, ide_guard.as_deref_mut()).await;
        self.report_edit(&outcome).await;
        let _ = self
            .event_tx
            .send(AgentEvent::ToolResult {
                session_id: self.session_id.clone(),
                call_id: call.id,
                name,
                truncated: outcome.truncated,
                summary: outcome.summary.clone(),
            })
            .await;

        Ok(serde_json::json!({
            "output": outcome.output,
            "truncated": outcome.truncated,
            "summary": outcome.summary,
        }))
    }

    /// Send what an edit did to the client. The agent loop also verifies what it finds here.
    async fn report_edit(&self, outcome: &ToolExecutionOutcome) {
        if let Some((file, hunks, applied)) = outcome.edit_info.clone() {
            // The receiver is gone only when the run is over.
            let _ = self
                .event_tx
                .send(AgentEvent::EditProposed {
                    session_id: self.session_id.clone(),
                    file,
                    hunks,
                    applied,
                    summary: outcome.summary.clone(),
                })
                .await;
        }
    }

    async fn sdk_ide_snapshot(&self) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(serde_json::json!({ "connected": false, "diagnostics": [] }));
        };
        let snap = bridge
            .fetch_snapshot()
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        let diag_text: String = snap
            .diagnostics
            .iter()
            .map(|d| {
                format!(
                    "{}:{}:{}: {:?}: {}",
                    d.file, d.line, d.col, d.severity, d.message
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(serde_json::json!({
            "connected": true,
            "ide_name": snap.ide_name,
            "cwd": snap.cwd,
            "active_file": snap.active_file,
            "language_id": snap.language_id,
            "cursor_line": snap.cursor_line,
            "diagnostics": snap.diagnostics,
            "diagnostics_text": diag_text,
        }))
    }

    async fn sdk_ide_propose_diff(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(
                serde_json::json!({ "applied": false, "reason": "no IDE bridge connected" }),
            );
        };
        let file = params
            .get("file")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let auto_approve = params
            .get("auto_approve")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hunks: Vec<DiffHunk> = params
            .get("hunks")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| LuaRuntimeError::Runtime(format!("invalid hunks: {e}")))?
            .unwrap_or_default();

        let outcome = self
            .executor
            .propose_hunks(&file, &hunks, auto_approve, Some(bridge))
            .await;
        drop(guard);
        self.report_edit(&outcome).await;
        match outcome.edit_info {
            Some((_, _, true)) => Ok(serde_json::json!({
                "applied": true,
                "edited": outcome.output.contains("with the user's own changes"),
            })),
            Some(_) => Ok(serde_json::json!({
                "applied": false,
                "edited": false,
                "reason": outcome.output,
            })),
            None => Err(LuaRuntimeError::Runtime(format!(
                "wisp.ide.propose_diff: {}",
                outcome.output
            ))),
        }
    }

    async fn sdk_ide_approve(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(
                serde_json::json!({ "approved": false, "reason": "no IDE bridge connected" }),
            );
        };
        let kind = params
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("action");
        let summary = params.get("summary").and_then(Value::as_str).unwrap_or("");
        let detail = params.get("detail").and_then(Value::as_str).unwrap_or("");
        let approved = bridge
            .request_approval(kind, summary, detail)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "approved": approved }))
    }

    async fn sdk_ide_reload(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let mut guard = self.ide.lock().await;
        let Some(bridge) = guard.as_deref_mut() else {
            return Ok(serde_json::json!({ "ok": false }));
        };
        let files: Vec<String> = params
            .get("files")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        bridge
            .reload_buffers(&files)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "ok": true }))
    }

    async fn sdk_child_release(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let target = params.get("child_id").and_then(Value::as_str);
        let released = self
            .child_manager
            .release_child(target, "lua_released")
            .await;
        for (child_id, model, reason) in &released {
            let _ = self
                .event_tx
                .send(AgentEvent::ChildReleased {
                    session_id: self.session_id.clone(),
                    child_id: child_id.clone(),
                    model: model.clone(),
                    reason: reason.clone(),
                })
                .await;
        }
        Ok(serde_json::json!({ "released": released.len() }))
    }

    async fn sdk_models_list(&self) -> Result<Value, LuaRuntimeError> {
        let mut list = self
            .roles
            .main()
            .provider
            .discover_models()
            .await
            .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        for name in self.roles.names() {
            if let Some(role) = self.roles.get(&name)
                && !role.on_main_server
                && let Ok(extra) = role.provider.discover_models().await
            {
                for m in extra {
                    if !list.iter().any(|x| x.name == m.name) {
                        list.push(m);
                    }
                }
            }
        }
        serde_json::to_value(list).map_err(|e| LuaRuntimeError::Runtime(e.to_string()))
    }

    async fn sdk_models_unload(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let main = self.roles.main();
        let model = params
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(&main.model);
        main.provider
            .unload_model(model)
            .await
            .map_err(|e| LuaRuntimeError::Runtime(format!("wisp.models.unload: {e}")))?;
        Ok(serde_json::json!({ "unloaded": model }))
    }

    async fn sdk_verify_run(&self, params: Value) -> Result<Value, LuaRuntimeError> {
        let given = params.get("command").and_then(Value::as_str);
        let cmd = given
            .or(self.config.verify.command.as_deref())
            .ok_or_else(|| LuaRuntimeError::Runtime("no verify command configured".to_string()))?;
        let timeout_secs = params
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(self.config.verify.timeout_secs);
        // The user configured `verify.command`, so it needs no approval. A script's own command
        // does, and plan mode runs neither unless it is in `tools.allow_commands`.
        if given.is_some() || self.read_only {
            return self.run_checked_command(cmd, timeout_secs).await;
        }
        let (code, output) = run_bounded_shell(
            Path::new(&self.cwd),
            cmd,
            &self.harness_cpus,
            self.nice_level,
            self.profile.max_build_jobs,
            timeout_secs,
            &self.config.tools.shell,
        )
        .await
        .map_err(|e| LuaRuntimeError::Runtime(e.to_string()))?;
        Ok(serde_json::json!({ "ok": code == 0, "exit_code": code, "output": output }))
    }

    /// Run `command` like the `run_command` tool: deny and allow lists, plan mode and approval.
    /// A command that was not run is an error, so it cannot be taken for a failed check.
    async fn run_checked_command(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> Result<Value, LuaRuntimeError> {
        let call = ToolCall {
            id: "lua_verify_run".to_string(),
            name: "run_command".to_string(),
            arguments: serde_json::json!({ "command": command, "timeout_secs": timeout_secs })
                .to_string(),
        };
        let mut ide = self.ide.lock().await;
        let outcome = self.executor.execute(&call, ide.as_deref_mut()).await;
        // Only a command that ran has an exit code at the end of its summary.
        let code = outcome
            .summary
            .strip_prefix("sh '")
            .and_then(|s| s.rsplit_once(" -> exit "))
            .and_then(|(_, code)| code.parse::<i32>().ok());
        match code {
            Some(code) => Ok(serde_json::json!({
                "ok": code == 0,
                "exit_code": code,
                "output": outcome.output,
            })),
            None => Err(LuaRuntimeError::Runtime(format!(
                "wisp.verify.run: {}",
                outcome.output
            ))),
        }
    }

    fn sdk_config_get(&self) -> Value {
        serde_json::json!({
            "machine": self.config.active_mode_name(),
            "machine_description": self.config.active_profile_description(),
            "backend_kind": self.config.backend.kind.to_string(),
            "backend_url": self.config.active_backend_url(),
            "main_model": self.roles.main().model,
            "max_num_ctx": self.profile.max_num_ctx,
            "inference_threads": self.profile.inference_threads,
            "roles": self.roles.names(),
            "verify_command": self.config.verify.command,
            "ide_enabled": self.config.ide.enabled,
        })
    }

    fn sdk_truncate(&self, params: Value) -> Value {
        let size = |key: &str, default: usize| {
            params
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(default)
        };
        let text = params.get("text").and_then(Value::as_str).unwrap_or("");
        let (output, truncated) = truncate_tool_output(
            text,
            size("head", DEFAULT_HEAD_LINES),
            size("tail", DEFAULT_TAIL_LINES),
            size("max_bytes", DEFAULT_MAX_TOOL_BYTES),
        );
        serde_json::json!({ "output": output, "truncated": truncated })
    }

    /// The estimate compaction uses, at the default ratio (no backend calibration here).
    fn sdk_estimate_tokens(&self, params: &Value) -> Result<Value, LuaRuntimeError> {
        let messages = parse_lua_messages(params.get("messages"))?;
        let tokens = estimate_tokens_at(&messages, DEFAULT_CHARS_PER_TOKEN);
        Ok(serde_json::json!({ "tokens": tokens }))
    }
}

/// Options of `wisp.infer`.
pub(super) const INFER_OPTIONS: &[&str] = &[
    "role",
    "model",
    "prompt",
    "system_prompt",
    "messages",
    "sampling",
    "id_slot",
    "cache_prompt",
    "reasoning_effort",
    "keep_thinking",
    "tools",
    "grammar",
    "response_format",
    "stop",
    "child_id",
    "after",
    "keep_warm_secs",
];

/// Refuse misspelled options, which would otherwise be ignored.
fn check_infer_options(params: &Value) -> Result<(), LuaRuntimeError> {
    let mut keys = params.as_object().into_iter().flat_map(|m| m.keys());
    let Some(unknown) = keys.find(|k| !INFER_OPTIONS.contains(&k.as_str())) else {
        return Ok(());
    };
    let known = INFER_OPTIONS.join(", ");
    Err(LuaRuntimeError::Runtime(if unknown == "max_tokens" {
        "wisp.infer: write `max_tokens` as `sampling = { max_tokens = ... }`".to_string()
    } else {
        wisp_lua::explain_renamed(format!(
            "wisp.infer: unknown field `{unknown}` (use {known})"
        ))
    }))
}

/// The messages of a `wisp.infer` call: `messages`, or `prompt` after a system prompt
/// (`system_prompt`, else the role's own).
fn infer_messages(
    params: &Value,
    role: &ResolvedRole,
) -> Result<Vec<ChatMessage>, LuaRuntimeError> {
    let bad = |text: &str| LuaRuntimeError::Runtime(format!("wisp.infer: {text}"));
    let text = |key: &str| match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(bad(&format!("`{key}` must be a string"))),
    };
    let (prompt, system) = (text("prompt")?, text("system_prompt")?);
    let Some(prompt) = prompt else {
        if system.is_some() {
            return Err(bad(
                "`system_prompt` goes with `prompt`; with `messages`, add a system message",
            ));
        }
        if params.get("messages").is_none() {
            return Err(bad("needs `prompt` or `messages`"));
        }
        return parse_lua_messages(params.get("messages"));
    };
    if params.get("messages").is_some() {
        return Err(bad("set `prompt` or `messages`, not both"));
    }
    let system = system.or(role.system_prompt.as_deref());
    Ok(system
        .map(ChatMessage::system)
        .into_iter()
        .chain([ChatMessage::user(prompt)])
        .collect())
}

fn parse_lua_messages(val: Option<&Value>) -> Result<Vec<ChatMessage>, LuaRuntimeError> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Err(LuaRuntimeError::Runtime(
            "`messages` must be an array of { role, content } tables".to_string(),
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let content = item
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reasoning_content = item
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let tool_call_id = item
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        out.push(ChatMessage {
            role,
            reasoning_content,
            tool_call_id,
            ..ChatMessage::user(content)
        });
    }
    Ok(out)
}

fn select_tools_for_lua(val: Option<&Value>, max_tools: usize) -> Vec<Value> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Vec::new();
    };
    if arr.is_empty() {
        return Vec::new();
    }
    if arr.iter().all(|v| v.is_string()) {
        let wanted: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
        return tool_schemas_filtered(max_tools.max(4), None, &[])
            .into_iter()
            .filter(|schema| {
                schema["function"]["name"]
                    .as_str()
                    .is_some_and(|n| wanted.contains(&n))
            })
            .collect();
    }
    arr.clone()
}

/// Default and largest body handed back to Lua by `wisp.http.get`.
const HTTP_GET_DEFAULT_BYTES: usize = 256 * 1024;
const HTTP_GET_MAX_BYTES: usize = 2 * 1024 * 1024;

/// `wisp.http.get(url, { timeout_secs, max_bytes })` for Lua tools granted `net`.
///
/// Plain `http://` / `https://` GET only; non-2xx answers are errors, the body is cut to
/// `max_bytes` (default 256 KiB, max 2 MiB) and returned as lossy UTF-8.
async fn sdk_http_get(params: &Value) -> Result<Value, LuaRuntimeError> {
    let err = |m: String| LuaRuntimeError::Runtime(m);
    let url = params
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| err("http_get needs a url".to_string()))?
        .trim();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(err(format!(
            "http_get only fetches http:// or https:// URLs, not '{url}'"
        )));
    }
    let uri: hyper::Uri = url
        .parse()
        .map_err(|e| err(format!("invalid URL '{url}': {e}")))?;
    let (Some(scheme), Some(authority)) = (uri.scheme_str(), uri.authority()) else {
        return Err(err(format!("URL '{url}' has no host")));
    };
    let base = format!("{scheme}://{authority}");
    let path = uri.path_and_query().map_or("/", |p| p.as_str());
    let secs = params
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(30)
        .clamp(1, 120);
    let max_bytes = params
        .get("max_bytes")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(HTTP_GET_DEFAULT_BYTES)
        .clamp(1, HTTP_GET_MAX_BYTES);
    let timeout = std::time::Duration::from_secs(secs);
    let client = crate::inference::local_http::LocalHttpClient::new(&base, timeout)
        .map_err(|e| err(e.to_string()))?;
    let bytes = client
        .get_bytes(path, timeout)
        .await
        .map_err(|e| err(format!("GET {url}: {e}")))?;
    let truncated = bytes.len() > max_bytes;
    let body = String::from_utf8_lossy(&bytes[..bytes.len().min(max_bytes)]).into_owned();
    Ok(serde_json::json!({ "body": body, "bytes": bytes.len(), "truncated": truncated }))
}

#[cfg(test)]
mod http_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn http_get_fetches_and_truncates() -> Result<(), Box<dyn std::error::Error>> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let body = "hello from the web";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        let out = sdk_http_get(&serde_json::json!({
            "url": format!("http://{addr}/page?q=1"),
            "max_bytes": 5,
        }))
        .await?;
        assert_eq!(out["body"], "hello");
        assert_eq!(out["truncated"], true);
        assert_eq!(out["bytes"], 18);

        let bad = sdk_http_get(&serde_json::json!({ "url": "file:///etc/passwd" })).await;
        assert!(bad.is_err());
        Ok(())
    }
}
