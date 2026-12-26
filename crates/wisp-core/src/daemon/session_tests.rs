//! Sessions, reloads and the end of the daemon, over real connections.

use std::fs;
use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use wisp_proto::{AgentEvent, AskRequest, RpcMethod, RpcPayload, RpcRequest, RunRequest};

use super::ipc::call_unix_stream;
use super::runs::Notes;
use super::{DaemonRuntime, bind_unix_socket, build_id, serve_single_stream, serve_until_shutdown};
use crate::config::WispConfig;
use crate::error::CoreError;
use crate::inference::{MockProvider, MockTurn, ToolCall};
use crate::store::EventStore;

type TestResult = Result<(), Box<dyn std::error::Error>>;
type Events = mpsc::UnboundedReceiver<AgentEvent>;
type Answer = JoinHandle<Result<RpcPayload, CoreError>>;

/// Longest a step may take that should happen at once.
const SOON: Duration = Duration::from_secs(10);

struct Rig {
    dir: TempDir,
    rt: Arc<DaemonRuntime>,
    provider: Arc<MockProvider>,
}

impl Rig {
    fn new(init: &str, provider: MockProvider) -> Result<Self, Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut cfg = WispConfig {
            socket_path: dir.path().join("wisp.sock"),
            db_path: dir.path().join("sessions"),
            ..Default::default()
        };
        cfg.models.warmup = false;
        cfg.sandbox.init_path = Some(dir.path().join("init.lua"));
        fs::write(dir.path().join("init.lua"), init)?;
        let provider = Arc::new(provider);
        let store = EventStore::open(&cfg.db_path)?;
        let socket = cfg.socket_path.clone();
        let rt = DaemonRuntime::new(cfg, provider.clone(), store, socket);
        Ok(Self {
            dir,
            rt: Arc::new(rt),
            provider,
        })
    }

    fn write_init(&self, init: &str) -> std::io::Result<()> {
        fs::write(self.dir.path().join("init.lua"), init)
    }

    fn ask(&self) -> RpcMethod {
        RpcMethod::Ask(AskRequest {
            prompt: "hi".to_string(),
            stdin_context: None,
            model_override: None,
            cwd: self.dir.path().display().to_string(),
        })
    }

    fn run(&self) -> RpcMethod {
        RpcMethod::Run(RunRequest {
            prompt: "write a file".to_string(),
            cwd: self.dir.path().display().to_string(),
            max_steps: 4,
            interactive_approval: true,
            ..RunRequest::default()
        })
    }

    /// Send a request without the daemon's socket.
    fn send(&self, call: RpcMethod) -> std::io::Result<(Events, Answer)> {
        let (client, server) = UnixStream::pair()?;
        tokio::spawn(serve_single_stream(server, Arc::clone(&self.rt)));
        Ok(request(client, call))
    }

    /// Run the daemon's server loop.
    async fn serve(&self) -> Result<Server, CoreError> {
        let listener = bind_unix_socket(&self.rt.socket_path).await?;
        let (keep, shutdown) = watch::channel(false);
        let serving = serve_until_shutdown(listener, Arc::clone(&self.rt), shutdown);
        Ok(Server {
            ended: tokio::spawn(serving),
            _keep: keep,
        })
    }

    async fn connect(&self, call: RpcMethod) -> std::io::Result<(Events, Answer)> {
        let stream = UnixStream::connect(&self.rt.socket_path).await?;
        Ok(request(stream, call))
    }
}

struct Server {
    ended: JoinHandle<Result<(), CoreError>>,
    _keep: watch::Sender<bool>,
}

fn request(stream: UnixStream, call: RpcMethod) -> (Events, Answer) {
    let (tx, events) = mpsc::unbounded_channel();
    let answer = tokio::spawn(async move {
        call_unix_stream(stream, &RpcRequest::new("t", call), |ev| {
            // The test may not look at the events.
            let _ = tx.send(ev);
            Ok(())
        })
        .await
    });
    (events, answer)
}

/// The next event that `pick` accepts.
async fn wait_for<T>(
    events: &mut Events,
    pick: impl Fn(&AgentEvent) -> Option<T>,
) -> Result<T, String> {
    let next = async {
        while let Some(ev) = events.recv().await {
            if let Some(found) = pick(&ev) {
                return Ok(found);
            }
        }
        Err("the session ended before the event".to_string())
    };
    timeout(SOON, next).await.map_err(|e| e.to_string())?
}

fn notice_with(part: &str) -> impl Fn(&AgentEvent) -> Option<String> {
    move |ev| match ev {
        AgentEvent::Notice { text, .. } if text.contains(part) => Some(text.clone()),
        _ => None,
    }
}

fn approval_wanted(ev: &AgentEvent) -> Option<String> {
    match ev {
        AgentEvent::ApprovalRequested { session_id, .. } => Some(session_id.clone()),
        _ => None,
    }
}

/// A provider whose first answer wants to write a file.
async fn writes_a_file() -> Result<MockProvider, CoreError> {
    use crate::inference::InferenceProvider;
    let models = MockProvider::sample(Vec::new()).discover_models().await?;
    let turn = MockTurn {
        chunks: vec!["I write it.".to_string()],
        tool_calls: vec![ToolCall {
            id: "w".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"path":"new.txt","content":"hello\n"}"#.to_string(),
        }],
        ..MockTurn::default()
    };
    Ok(MockProvider::scripted(models, vec![turn]))
}

/// The hook may wait for a harness that itself waits for the permit.
#[tokio::test]
async fn an_ask_builds_its_prompt_before_it_takes_the_hardware() -> TestResult {
    let init = r#"wisp.on("on_prefix", function() error("reached") end)"#;
    let rig = Rig::new(init, MockProvider::sample(vec!["ok".to_string()]))?;
    let cfg = rig.rt.config.read().await.clone();
    let permit = rig.rt.gates.for_main(&cfg).acquire().await;
    let (mut events, answer) = rig.send(rig.ask())?;
    wait_for(&mut events, notice_with("reached")).await?;
    assert!(rig.provider.recorded_requests()?.is_empty());
    drop(permit);
    let done = timeout(SOON, answer).await???;
    assert!(matches!(done, RpcPayload::AskDone { .. }), "{done:?}");
    Ok(())
}

#[tokio::test]
async fn a_broken_reload_is_reported_until_it_is_fixed() -> TestResult {
    let rig = Rig::new("", MockProvider::sample(vec!["ok".to_string()]))?;
    timeout(SOON, rig.send(rig.ask())?.1).await???;
    rig.write_init(
        r#"wisp.setup({
  backends = { api = { kind = "openai", url = "http://127.0.0.1:9/v1",
                       api_key_env = "WISP_TEST_KEY_THAT_IS_NOT_SET" } },
  models = { mini = { backend = "api", name = "mini" } },
  roles = { main = "mini" },
})"#,
    )?;
    for _ in 0..2 {
        let refused = timeout(SOON, rig.send(rig.ask())?.1).await??;
        let why = refused.err().ok_or("the old server answered")?.to_string();
        assert!(why.contains("WISP_TEST_KEY_THAT_IS_NOT_SET"), "{why}");
    }
    rig.write_init("-- fixed")?;
    timeout(SOON, rig.send(rig.ask())?.1).await???;
    Ok(())
}

#[tokio::test]
async fn a_reload_that_restarts_models_waits_for_the_runs() -> TestResult {
    let rig = Rig::new("", MockProvider::sample(Vec::new()))?;
    let cwd = rig.dir.path();
    let before = rig.rt.config_for(cwd, None).await?.cfg;
    let session = rig.rt.runs.start("s1", "long job");
    let models = Arc::clone(&rig.rt.swap_lock).read_owned().await;

    rig.write_init(
        r#"wisp.setup({
  backends = { o = { kind = "ollama", url = "http://127.0.0.1:9" } },
  models = { m = { backend = "o", name = "m" } },
  roles = { main = "m" },
})"#,
    )?;
    let (events, mut said) = mpsc::channel(8);
    let notes = Notes {
        session_id: "s2".to_string(),
        events,
    };
    let snapshot = rig.rt.config_for(cwd, Some(&notes)).await?;
    assert_eq!(snapshot.cfg.backend, before.backend);
    let note = format!("{:?}", said.try_recv()?);
    assert!(note.contains("long job"), "{note}");
    // Others are not held up meanwhile.
    drop(timeout(SOON, Arc::clone(&rig.rt.swap_lock).read_owned()).await?);

    // A project's settings go on top of the new ones, which are not in force.
    fs::create_dir(cwd.join(".wisp"))?;
    fs::write(cwd.join(".wisp/init.lua"), "")?;
    let refused = rig.rt.config_for(cwd, None).await.err();
    assert!(matches!(refused, Some(CoreError::Busy(_))), "{refused:?}");
    fs::remove_dir_all(cwd.join(".wisp"))?;

    drop((models, session));
    let after = rig.rt.config_for(cwd, None).await?;
    assert_ne!(after.cfg.backend, before.backend);
    assert_ne!(after.epoch, snapshot.epoch);
    assert_eq!(rig.rt.postponed_note().await, None);
    Ok(())
}

#[tokio::test]
async fn a_running_session_can_be_read_and_continued() -> TestResult {
    let rig = Rig::new("", writes_a_file().await?)?;
    let (mut events, answer) = rig.send(rig.run())?;
    let id = wait_for(&mut events, approval_wanted).await?;

    // As another process sees it, while the run waits.
    let store = EventStore::open(&rig.dir.path().join("sessions"))?;
    let saved = async {
        loop {
            let lines = store.load_session_lines(&id).unwrap_or_default();
            if lines.iter().any(|l| l.contains("approval_requested")) {
                return lines;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let lines = timeout(SOON, saved).await?;
    let position = |part: &str| lines.iter().position(|l| l.contains(part));
    assert!(position("session_started").is_some());
    assert!(position("I write it.").is_some(), "{lines:?}");
    assert!(
        position("I write it.") < position("tool_call]"),
        "{lines:?}"
    );
    let chat = store.load_chat(&id)?;
    assert!(chat[0].content.starts_with("write a file"), "{chat:?}");

    // The client leaves.
    answer.abort();
    timeout(SOON, rig.rt.life.idle()).await?;
    let lines = store.load_session_lines(&id)?;
    let times = |part: &str| lines.iter().filter(|l| l.contains(part)).count();
    assert_eq!(times("run interrupted"), 1, "{lines:?}");
    assert_eq!(times("I write it."), 1, "{lines:?}");
    Ok(())
}

#[tokio::test]
async fn an_upgrade_stops_only_an_idle_daemon() -> TestResult {
    let rig = Rig::new("", writes_a_file().await?)?;
    let server = rig.serve().await?;
    let (mut events, run) = rig.connect(rig.run()).await?;
    let id = wait_for(&mut events, approval_wanted).await?;

    let busy = rig.connect(RpcMethod::ShutdownIfIdle).await?.1.await??;
    assert_eq!(busy, RpcPayload::NotIdle { active_runs: 1 });
    let build = rig.connect(RpcMethod::Build).await?.1.await??;
    let expected = RpcPayload::Build {
        build: build_id(),
        active_runs: 1,
    };
    assert_eq!(build, expected);
    assert!(!run.is_finished());

    run.abort();
    timeout(SOON, rig.rt.life.idle()).await?;
    let stopped = rig.connect(RpcMethod::ShutdownIfIdle).await?.1.await??;
    assert_eq!(stopped, RpcPayload::ShuttingDown);
    assert!(!rig.rt.socket_path.exists());
    timeout(SOON, server.ended).await???;
    assert!(rig.rt.store.load_chat(&id).is_ok());
    Ok(())
}

#[tokio::test]
async fn a_stopping_daemon_ends_its_sessions_and_says_so() -> TestResult {
    let rig = Rig::new("", writes_a_file().await?)?;
    let server = rig.serve().await?;
    let (mut events, run) = rig.connect(rig.run()).await?;
    let id = wait_for(&mut events, approval_wanted).await?;
    let stop = rig.connect(RpcMethod::Shutdown).await?.1;
    assert_eq!(timeout(SOON, stop).await???, RpcPayload::ShuttingDown);
    let ended = timeout(SOON, run).await??;
    let why = ended.err().ok_or("the run went on")?.to_string();
    assert!(why.contains("stopped during this session"), "{why}");
    timeout(SOON, server.ended).await???;
    let lines = rig.rt.store.load_session_lines(&id)?;
    assert!(lines.iter().any(|l| l.contains("run interrupted")));
    Ok(())
}

/// `sleep` never becomes a healthy server, so the model loads for as long as the test needs.
#[tokio::test]
async fn a_daemon_that_loads_a_model_answers_and_can_be_stopped() -> TestResult {
    let init = r#"wisp.setup({
  backends = { slow = { kind = "llama_cpp", url = "http://127.0.0.1:9",
                        exec = { cmd = "sleep", args = { "60" }, auto_start = true } } },
  models = { m = { backend = "slow", name = "m" } },
  roles = { main = "m" },
})"#;
    let rig = Rig::new(init, MockProvider::sample(Vec::new()))?;
    let server = rig.serve().await?;
    let build = rig.connect(RpcMethod::Build).await?.1;
    timeout(SOON, build).await???;
    assert!(rig.rt.take_models().is_none(), "it loads the model");

    let (mut events, run) = rig.connect(rig.run()).await?;
    wait_for(&mut events, notice_with("being loaded")).await?;
    let stop = rig.connect(RpcMethod::Shutdown).await?.1;
    assert_eq!(timeout(SOON, stop).await???, RpcPayload::ShuttingDown);
    let refused = timeout(SOON, run).await??.err();
    assert!(
        matches!(&refused, Some(CoreError::DaemonUnavailable(why)) if why.contains("stopping")),
        "{refused:?}"
    );
    timeout(SOON, server.ended).await???;
    Ok(())
}

#[tokio::test]
async fn a_daemon_leaves_the_socket_of_its_successor_alone() -> TestResult {
    let rig = Rig::new("", MockProvider::sample(Vec::new()))?;
    let path = &rig.rt.socket_path;
    let _first = bind_unix_socket(path).await?;
    rig.rt.claim_socket();
    // Kept, so that the new one cannot get its inode.
    let old = rig.dir.path().join("old.sock");
    fs::rename(path, &old)?;
    let _second = bind_unix_socket(path).await?;
    rig.rt.release_socket();
    assert!(path.exists());
    fs::rename(&old, path)?;
    rig.rt.release_socket();
    assert!(!path.exists());
    Ok(())
}
