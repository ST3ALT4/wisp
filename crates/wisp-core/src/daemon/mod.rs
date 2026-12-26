//! Unix Domain Socket NDJSON-RPC daemon server, cached discovery/Lua workers, watchdog, and sync/async clients.

pub mod approval;
mod client;
mod handlers;
mod identity;
mod ipc;
mod life;
mod outbox;
mod runs;
mod runtime;
mod server;
#[cfg(test)]
mod session_tests;
mod transcript;
mod warm;

pub use identity::build_id;
#[cfg(test)]
use ipc::call_unix_stream;
pub use ipc::{call_unix_stream_replying, call_unix_stream_sync, call_unix_stream_sync_replying};
pub use runtime::{DaemonRuntime, current_process_rss_mib};
pub use server::{bind_unix_socket, serve_single_stream, serve_until_shutdown};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::net::UnixStream as StdUnixStream;
    use std::sync::Arc;

    use tempfile::TempDir;
    use tokio::net::UnixStream;
    use tokio::sync::watch;
    use wisp_proto::{
        AgentEvent, AskRequest, BackendKind, PROTOCOL_VERSION, RpcMethod, RpcPayload, RpcRequest,
    };

    use super::*;
    use crate::build_provider;
    use crate::config::WispConfig;
    use crate::error::CoreError;
    use crate::inference::MockProvider;
    use crate::store::EventStore;

    #[tokio::test]
    async fn daemon_refuses_to_start_on_a_broken_init_lua() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let sock_path = dir.path().join("wisp.sock");
        let sessions_dir = dir.path().join("sessions");
        let init = dir.path().join("init.lua");
        std::fs::write(&init, "wisp.setup({ warmup = 'off' })")?;
        let mut cfg = WispConfig {
            socket_path: sock_path.clone(),
            db_path: sessions_dir.clone(),
            ..Default::default()
        };
        cfg.sandbox.init_path = Some(init);
        let provider = Arc::new(MockProvider::sample(Vec::new()));
        let runtime = Arc::new(DaemonRuntime::new(
            cfg,
            provider,
            EventStore::open(&sessions_dir)?,
            sock_path.clone(),
        ));
        let listener = bind_unix_socket(&sock_path).await?;
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);

        let res = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            serve_until_shutdown(listener, runtime, shutdown_rx),
        )
        .await?;
        let err = res.err().ok_or("daemon started on a broken init.lua")?;
        assert!(err.to_string().contains("warmup"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn uds_daemon_handles_ping_doctor_sync_client_and_streaming_ask()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let sock_path = dir.path().join("wisp.sock");
        let sessions_dir = dir.path().join("sessions");

        let mut cfg = WispConfig {
            socket_path: sock_path.clone(),
            db_path: sessions_dir.clone(),
            ..Default::default()
        };
        cfg.models.warmup = false;
        std::fs::write(dir.path().join("init.lua"), "")?;
        cfg.sandbox.init_path = Some(dir.path().join("init.lua"));

        let provider = Arc::new(MockProvider::sample(vec![
            "fix: ".to_string(),
            "handle error".to_string(),
        ]));
        let store = EventStore::open(&sessions_dir)?;
        let runtime = Arc::new(DaemonRuntime::new(
            cfg,
            provider.clone(),
            store.clone(),
            sock_path.clone(),
        ));
        let listener = bind_unix_socket(&sock_path).await?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let server_task = tokio::spawn(serve_until_shutdown(listener, runtime, shutdown_rx));

        // 1. Synchronous Ping (zero Tokio client path)
        let sock_for_sync = sock_path.clone();
        let sync_pong = tokio::task::spawn_blocking(move || -> Result<RpcPayload, CoreError> {
            let std_stream = StdUnixStream::connect(&sock_for_sync)?;
            call_unix_stream_sync(std_stream, &RpcRequest::new("1", RpcMethod::Ping), |_| {
                Ok(())
            })
        })
        .await??;
        match sync_pong {
            RpcPayload::Pong(status) => {
                assert_eq!(status.protocol_version, PROTOCOL_VERSION);
                assert!(status.host.physical_cores >= 1);
            }
            other => return Err(format!("unexpected ping payload: {other:?}").into()),
        }

        // 2. Doctor
        let stream = UnixStream::connect(&sock_path).await?;
        let doc =
            call_unix_stream(stream, &RpcRequest::new("2", RpcMethod::Doctor), |_| Ok(())).await?;
        match doc {
            RpcPayload::Doctor(report) => {
                assert!(report.backend_reachable);
                assert_eq!(report.models.len(), 2);
            }
            other => return Err(format!("unexpected doctor payload: {other:?}").into()),
        }

        // A model the server does not list is refused, not answered by another model.
        let stream = UnixStream::connect(&sock_path).await?;
        let typo = call_unix_stream(
            stream,
            &RpcRequest::new(
                "2b",
                RpcMethod::Ask(AskRequest {
                    prompt: "hi".to_string(),
                    stdin_context: None,
                    model_override: Some("no-such-model".to_string()),
                    cwd: "/tmp/repo".to_string(),
                }),
            ),
            |_| Ok(()),
        )
        .await;
        assert!(typo.is_err_and(|e| e.to_string().contains("no-such-model")));

        // 3. Streaming Ask + Plain-Text Transcript Persistence
        let stream = UnixStream::connect(&sock_path).await?;
        let mut streamed_text = String::new();
        let ask_res = call_unix_stream(
            stream,
            &RpcRequest::new(
                "3",
                RpcMethod::Ask(AskRequest {
                    prompt: "summarize diff".to_string(),
                    stdin_context: Some("+let x = 1;".to_string()),
                    model_override: None,
                    cwd: "/tmp/repo".to_string(),
                }),
            ),
            |ev| {
                if let AgentEvent::TokenDelta { text, .. } = ev {
                    streamed_text.push_str(&text);
                }
                Ok(())
            },
        )
        .await?;

        assert_eq!(streamed_text, "fix: handle error");
        let session_id = match ask_res {
            RpcPayload::AskDone { session_id, stats } => {
                assert!(stats.is_some());
                session_id
            }
            other => return Err(format!("unexpected ask payload: {other:?}").into()),
        };

        let lines = store.load_session_lines(&session_id)?;
        assert!(lines.len() >= 6);
        assert!(lines.iter().any(|l| l.contains("fix: handle error")));

        // 4. `Shutdown` RPC replies, then stops the server and removes the socket.
        let stream = UnixStream::connect(&sock_path).await?;
        let bye = call_unix_stream(stream, &RpcRequest::new("4", RpcMethod::Shutdown), |_| {
            Ok(())
        })
        .await?;
        assert_eq!(bye, RpcPayload::ShuttingDown);
        server_task.await??;
        assert!(!sock_path.exists());
        drop(shutdown_tx);
        Ok(())
    }

    /// Full round trip: the agent asks over the RPC connection, the client answers, and only
    /// an allowed edit reaches the disk. `AllowAlways` skips later prompts of the same kind.
    #[tokio::test]
    async fn terminal_approval_round_trip_over_rpc() -> Result<(), Box<dyn std::error::Error>> {
        use crate::inference::{MockTurn, ToolCall};
        use wisp_proto::{ApprovalDecision, ModelClass, ModelProfile, RunRequest};

        let dir = TempDir::new()?;
        let ws = dir.path().join("ws");
        fs::create_dir_all(&ws)?;
        let mut cfg = WispConfig {
            socket_path: dir.path().join("wisp.sock"),
            db_path: dir.path().join("sessions"),
            ..Default::default()
        };
        cfg.models.warmup = false;
        std::fs::write(dir.path().join("init.lua"), "")?;
        cfg.sandbox.init_path = Some(dir.path().join("init.lua"));
        cfg.verify.auto_verify = false;

        let write = |file: &str| MockTurn {
            tool_calls: vec![ToolCall {
                id: format!("w-{file}"),
                name: "write_file".to_string(),
                arguments: format!(r#"{{"path":"{file}","content":"hello\n"}}"#),
            }],
            ..MockTurn::default()
        };
        let done = || MockTurn {
            chunks: vec!["done".to_string()],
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
                write("denied.txt"),
                done(),
                write("allowed.txt"),
                write("also.txt"),
                done(),
            ],
        ));
        let store = EventStore::open(&cfg.db_path)?;
        let sock = cfg.socket_path.clone();
        let runtime = Arc::new(DaemonRuntime::new(cfg, provider, store, sock));

        let run = |answer: ApprovalDecision| {
            let runtime = Arc::clone(&runtime);
            let cwd = ws.display().to_string();
            async move {
                let (client, server) = UnixStream::pair()?;
                tokio::spawn(serve_single_stream(server, runtime));
                let req = RpcRequest::new(
                    "r",
                    RpcMethod::Run(RunRequest {
                        prompt: "write a file".to_string(),
                        cwd,
                        max_steps: 4,
                        interactive_approval: true,
                        ..RunRequest::default()
                    }),
                );
                let mut asked = Vec::new();
                let payload = call_unix_stream_replying(client, &req, |ev| {
                    Ok(match ev {
                        AgentEvent::ApprovalRequested {
                            approval_id,
                            kind,
                            detail,
                            ..
                        } => {
                            asked.push((kind, detail));
                            Some(RpcMethod::ApprovalReply {
                                approval_id,
                                decision: answer,
                            })
                        }
                        _ => None,
                    })
                })
                .await?;
                let RpcPayload::RunDone { session_id, .. } = payload else {
                    return Err(format!("unexpected payload: {payload:?}").into());
                };
                Ok::<_, Box<dyn std::error::Error>>((asked, session_id))
            }
        };

        let (asked, denied_session) = run(ApprovalDecision::Deny).await?;
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].0, "edit");
        assert!(
            asked[0].1.contains("+hello"),
            "diff preview: {}",
            asked[0].1
        );
        assert!(
            !ws.join("denied.txt").exists(),
            "denied edit must not be written"
        );

        let (asked, session) = run(ApprovalDecision::AllowAlways).await?;
        assert_eq!(
            asked.len(),
            1,
            "always-allow must not ask again for the second edit"
        );
        assert!(ws.join("allowed.txt").exists());
        assert!(ws.join("also.txt").exists());

        // Every approved write was journaled; undo removes both created files, and a run
        // whose only edit was denied has nothing to undo.
        let store = EventStore::open(&dir.path().join("sessions"))?;
        assert!(!store.edit_journal(&denied_session).path().exists());
        let entries = crate::store::journal::read_journal(store.edit_journal(&session).path())?;
        assert_eq!(entries.len(), 2);
        let report = crate::store::journal::undo_entries(&entries, false, false)?;
        assert_eq!(report.removed.len(), 2);
        assert!(!ws.join("allowed.txt").exists() && !ws.join("also.txt").exists());
        let latest = store.latest_undoable_session(Some(&ws.display().to_string()))?;
        assert_eq!(latest.map(|s| s.id), Some(session.clone()));
        store.mark_undone(&session)?;
        assert!(store.latest_undoable_session(None)?.is_none());
        Ok(())
    }

    /// A warm-up prefills exactly the prefix the next run sends, and is skipped once the slot
    /// holds it, until something evicts the slot.
    #[tokio::test]
    async fn warm_up_sends_the_runs_prefix_and_only_when_cold()
    -> Result<(), Box<dyn std::error::Error>> {
        use wisp_proto::{KvPrefixState, RunRequest, WarmRequest};

        let dir = TempDir::new()?;
        let ws = dir.path().join("ws");
        fs::create_dir_all(&ws)?;
        fs::write(ws.join("AGENTS.md"), "Always run the tests.\n")?;
        let mut cfg = WispConfig {
            socket_path: dir.path().join("wisp.sock"),
            db_path: dir.path().join("sessions"),
            ..Default::default()
        };
        std::fs::write(
            dir.path().join("init.lua"),
            r#"wisp.setup({
  prompt = { instruction_files = { "AGENTS.md" } },
  verify = { auto_verify = false },
})
wisp.on("on_prefix", function(ev)
  return {
    system = ev.system .. "\nFROM LUA " .. ev.kind .. " " .. ev.model,
    tools = { read_file = { description = "Lua says read." } },
  }
end)"#,
        )?;
        cfg.sandbox.init_path = Some(dir.path().join("init.lua"));
        let provider = Arc::new(MockProvider::sample(vec!["ok".to_string()]));
        let store = EventStore::open(&cfg.db_path)?;
        let sock = cfg.socket_path.clone();
        let runtime = Arc::new(DaemonRuntime::new(cfg, provider.clone(), store, sock));
        let cwd = ws.display().to_string();
        let target = WarmRequest {
            cwd: cwd.clone(),
            start: true,
            ..WarmRequest::default()
        };

        assert_eq!(runtime.warm.status().state, KvPrefixState::Cold);
        warm::ensure_warm(&runtime, &target).await?;
        assert_eq!(runtime.warm.status().state, KvPrefixState::Warm);
        let warmups = provider.recorded_warmups()?;
        assert_eq!(warmups.len(), 1);
        assert_eq!(warmups[0].sampling.max_tokens, Some(1));
        // Already warm: no second prefill.
        warm::ensure_warm(&runtime, &target).await?;
        assert_eq!(provider.recorded_warmups()?.len(), 1);

        let (client, server) = UnixStream::pair()?;
        tokio::spawn(serve_single_stream(server, Arc::clone(&runtime)));
        let req = RpcRequest::new(
            "r",
            RpcMethod::Run(RunRequest {
                prompt: "hello".to_string(),
                cwd: cwd.clone(),
                max_steps: 1,
                ..RunRequest::default()
            }),
        );
        call_unix_stream(client, &req, |_| Ok(())).await?;
        let runs = provider.recorded_requests()?;
        let first = runs.first().ok_or("the run sent no request")?;
        let raw = |r: &crate::inference::ChatRequest| {
            r.tools_raw_json.as_ref().map(|t| t.get().to_string())
        };
        assert_eq!(first.messages[0].content, warmups[0].messages[0].content);
        assert!(first.messages[0].content.contains("Always run the tests."));
        assert!(first.messages[0].content.contains("\nFROM LUA run "));
        assert!(raw(first).is_some_and(|t| t.contains("Lua says read.")));
        assert_eq!(raw(first), raw(&warmups[0]));
        assert_eq!(first.id_slot, warmups[0].id_slot);
        assert_eq!(runtime.warm.status().state, KvPrefixState::Warm);

        // The run left the same prefix: still nothing to do.
        warm::ensure_warm(&runtime, &target).await?;
        assert_eq!(provider.recorded_warmups()?.len(), 1);

        // Evicted: warm again, and say why it was cold.
        runtime.warm.lost("memory pressure");
        let status = runtime.warm.status();
        assert_eq!(status.state, KvPrefixState::Cold);
        assert_eq!(status.last_cold.as_deref(), Some("memory pressure"));
        warm::ensure_warm(&runtime, &target).await?;
        assert_eq!(provider.recorded_warmups()?.len(), 2);

        // Plan mode has another tool list, so another prefix.
        let plan = WarmRequest {
            read_only: true,
            ..target.clone()
        };
        warm::ensure_warm(&runtime, &plan).await?;
        let warmups = provider.recorded_warmups()?;
        assert_eq!(warmups.len(), 3);
        assert_ne!(raw(&warmups[2]), raw(&warmups[1]));
        Ok(())
    }

    #[tokio::test]
    async fn an_ask_uses_the_prompt_settings_and_on_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut cfg = WispConfig {
            socket_path: dir.path().join("wisp.sock"),
            db_path: dir.path().join("sessions"),
            ..Default::default()
        };
        let init = dir.path().join("init.lua");
        cfg.sandbox.init_path = Some(init.clone());
        let provider = Arc::new(MockProvider::sample(vec!["ok".to_string()]));
        let store = EventStore::open(&cfg.db_path)?;
        let sock = cfg.socket_path.clone();
        let runtime = Arc::new(DaemonRuntime::new(cfg, provider.clone(), store, sock));

        let setup = r#"wisp.setup({ prompt = { append = "APPENDED" } })"#;
        for (n, (hook, ends_with, notices)) in [
            (
                r#"return { system = ev.system .. "|" .. ev.kind }"#,
                "\nAPPENDED|ask",
                0,
            ),
            // A broken hook is reported and the default prefix used.
            (r#"error("broken")"#, "\nAPPENDED", 1),
        ]
        .into_iter()
        .enumerate()
        {
            fs::write(
                &init,
                format!(r#"{setup} wisp.on("on_prefix", function(ev) {hook} end)"#),
            )?;
            runtime.reload_lua().await?;
            let (client, server) = UnixStream::pair()?;
            tokio::spawn(serve_single_stream(server, Arc::clone(&runtime)));
            let req = RpcRequest::new(
                "a",
                RpcMethod::Ask(AskRequest {
                    prompt: "hi".to_string(),
                    stdin_context: None,
                    model_override: None,
                    cwd: dir.path().display().to_string(),
                }),
            );
            let mut seen = 0;
            call_unix_stream(client, &req, |ev| {
                if let AgentEvent::Notice { text, .. } = ev
                    && text.starts_with("on_prefix: ")
                {
                    seen += 1;
                }
                Ok(())
            })
            .await?;
            let system = provider.recorded_requests()?[n].messages[0].content.clone();
            assert!(system.ends_with(ends_with), "{system}");
            assert_eq!(seen, notices);
        }

        // The project's own init.lua counts, as in `wisp run`: here it is refused, not skipped,
        // because nobody trusted it.
        let project = dir.path().join("project");
        fs::create_dir_all(project.join(".wisp"))?;
        fs::write(project.join(".wisp/init.lua"), "wisp.setup({})")?;
        let (client, server) = UnixStream::pair()?;
        tokio::spawn(serve_single_stream(server, Arc::clone(&runtime)));
        let req = RpcRequest::new(
            "b",
            RpcMethod::Ask(AskRequest {
                prompt: "hi".to_string(),
                stdin_context: None,
                model_override: None,
                cwd: project.display().to_string(),
            }),
        );
        let refused = call_unix_stream(client, &req, |_| Ok(())).await;
        let refused = refused.err().ok_or("the project file was ignored")?;
        assert!(refused.to_string().contains("trust"), "{refused}");
        Ok(())
    }

    #[tokio::test]
    async fn reload_lua_updates_provider_urls() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let init_lua = dir.path().join("init.lua");
        fs::write(&init_lua, "")?;

        let mut cfg = WispConfig {
            socket_path: dir.path().join("wisp.sock"),
            db_path: dir.path().join("sessions"),
            ..Default::default()
        };
        cfg.models.warmup = false;
        cfg.backend.kind = BackendKind::LlamaCpp;
        cfg.backend.url = Some("http://127.0.0.1:8080".to_string());
        cfg.sandbox.init_path = Some(init_lua.clone());

        let initial_provider = build_provider(&cfg)?;
        let store = EventStore::open(&cfg.db_path)?;
        let runtime = Arc::new(DaemonRuntime::new(
            cfg.clone(),
            initial_provider,
            store,
            cfg.socket_path.clone(),
        ));

        assert_eq!(
            runtime.primary_provider().await.kind(),
            BackendKind::LlamaCpp
        );
        assert_eq!(
            runtime.primary_provider().await.base_url(),
            "http://127.0.0.1:8080"
        );

        fs::write(
            &init_lua,
            r#"
wisp.setup({
  backends = {
    ollama = { kind = "ollama", url = "http://127.0.0.1:11435" },
    api = { kind = "openai", url = "https://api.example.com/v1" },
  },
  models = {
    coder = { backend = "ollama", name = "qwen3:8b" },
    mini = { backend = "api", name = "fast-mini" },
  },
  roles = { main = "coder", fast = "mini" },
})
"#,
        )?;

        let _ = runtime.reload_lua().await?;
        assert_eq!(runtime.primary_provider().await.kind(), BackendKind::Ollama);
        assert_eq!(
            runtime.primary_provider().await.base_url(),
            "http://127.0.0.1:11435"
        );
        let cfg = runtime.config.read().await.clone();
        let fast = cfg
            .roles
            .custom
            .get("fast")
            .ok_or("fast role after reload")?;
        let ep = fast.backend.as_ref().ok_or("fast endpoint")?;
        assert_eq!(ep.kind, BackendKind::OpenAi);
        assert_eq!(ep.effective_url(), "https://api.example.com/v1");
        Ok(())
    }
}
