//! NDJSON RPC request/response envelopes, streaming events, and status payloads.

use serde::{Deserialize, Serialize};

use crate::PROTOCOL_VERSION;
use crate::hardware::{AdaptiveProfile, HostCapabilities, InferenceStats, ModelProfile};
use crate::policy::{BackendKind, ChildLifelinePolicy, ReasoningEffort, WorksAs};

/// Live status of a role's managed model server inside `wispd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildStatus {
    /// Logical child identifier (`role:<name>`, or a `wisp.infer` `child_id`).
    pub child_id: String,
    /// Role handled by this child worker.
    pub role: String,
    /// Active model identifier.
    pub model: String,
    /// Endpoint URL (`http://...` or `unix:///...`).
    pub endpoint: String,
    /// Configured resource lifeline policy.
    pub lifeline: ChildLifelinePolicy,
    /// OS process ID if spawned and managed directly by `wisp`.
    pub managed_pid: Option<u32>,
    /// Whether the child is currently retained waiting for user input/next turn.
    pub waiting_for_user: bool,
    /// Seconds elapsed since this child last completed a turn.
    pub idle_secs: u64,
}

/// Parameters for a single-turn streaming `ask` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskRequest {
    /// User prompt text.
    pub prompt: String,
    /// Optional piped stdin context (e.g., git diff or compiler output).
    pub stdin_context: Option<String>,
    /// Explicit model override (a `models` key or a model name main's backend serves).
    pub model_override: Option<String>,
    /// Working directory where the request originated.
    pub cwd: String,
}

/// Parameters for a multi-turn, tool-using `wisp run` agent request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRequest {
    /// User goal or coding instruction.
    pub prompt: String,
    /// Optional piped stdin context.
    pub stdin_context: Option<String>,
    /// Working directory where the request originated.
    pub cwd: String,
    /// Optional generic IDE RPC socket path.
    #[serde(default)]
    pub ide_socket: Option<String>,
    /// Explicit model override (a `models` key or a model name main's backend serves).
    pub model_override: Option<String>,
    /// Optional custom Lua harness name or script path (`--harness`).
    #[serde(default)]
    pub harness: Option<String>,
    /// Automatically apply edits and safe commands without confirmation prompts.
    pub auto_approve: bool,
    /// Maximum agent tool-loop steps before terminating.
    pub max_steps: u32,
    /// Continue the chat of this earlier session: its turns come before `prompt`.
    #[serde(default)]
    pub continue_session: Option<String>,
    /// Fold the continued chat into one summary before the first step (e.g. after a model switch).
    #[serde(default)]
    pub compact: bool,
    /// Override `roles.assistant.works_as` for this run.
    #[serde(default)]
    pub assistant_works_as: Option<WorksAs>,
    /// Models for `main` / `assistant` this run (`models` keys or a unique part of one). The
    /// daemon unloads a role's previous model and loads the new one when they differ.
    #[serde(default)]
    pub roles: std::collections::BTreeMap<String, String>,
    /// The client will answer [`AgentEvent::ApprovalRequested`] with [`RpcMethod::ApprovalReply`]
    /// on this connection, so edits and commands can be approved without an IDE.
    #[serde(default)]
    pub interactive_approval: bool,
    /// Plan mode: no edits, and only `tools.allow_commands` may run.
    #[serde(default)]
    pub read_only: bool,
}

/// Summary metadata for a stored session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    /// Unique session ID (UUIDv4).
    pub id: String,
    /// Working directory associated with the session.
    pub cwd: String,
    /// Role that ran the session (`main` unless Lua routed elsewhere).
    pub role: String,
    /// Resolved model name.
    pub model: String,
    /// Short session title derived from the initial prompt.
    pub title: String,
    /// Unix epoch timestamp in seconds.
    pub created_at: i64,
}

/// Diagnostic snapshot returned by `wisp doctor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    /// Live probed hardware capabilities.
    pub host: HostCapabilities,
    /// Configured backend kind.
    pub backend: BackendKind,
    /// Configured backend base URL.
    pub backend_url: String,
    /// Whether the backend responded to discovery.
    pub backend_reachable: bool,
    /// Optional diagnostic message if backend is unreachable.
    pub backend_error: Option<String>,
    /// Discovered local models sorted from smallest to largest.
    pub models: Vec<ModelProfile>,
    /// Computed hardware- and model-adaptive profile.
    pub profile: AdaptiveProfile,
    /// What main's KV slot holds, as far as the daemon knows.
    #[serde(default)]
    pub kv_prefix: Option<KvPrefixStatus>,
    /// Log file of main's server when wisp starts it (stdout and stderr, replaced per start).
    #[serde(default)]
    pub server_log: Option<String>,
    /// Where each model a role uses runs, for the servers wisp starts (main's first).
    #[serde(default)]
    pub placements: Vec<ModelPlacement>,
    /// Setup problems that cost speed without failing anything (e.g. an `mlock` that cannot lock).
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Where one model runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPlacement {
    /// `models` key.
    pub model: String,
    /// The GPU or CPU, in words.
    pub runs_on: String,
    /// It is loaded there now; otherwise this is where it would go with the memory free now.
    pub running: bool,
}

/// Whether main's KV slot holds the session prefix (system prompt + tool schemas).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPrefixState {
    /// Not filled yet, or something evicted it: the next turn prefills the whole prefix.
    Cold,
    /// A warm-up request is prefilling the prefix now.
    Warming,
    /// The prefix is cached: the next turn only evaluates its new tokens.
    Warm,
}

/// Warmth of main's KV prefix, reported by `Warm`, `Ping` and `Doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPrefixStatus {
    /// Current state.
    pub state: KvPrefixState,
    /// Seconds spent in the current state.
    pub age_secs: u64,
    /// Tokens cached in the slot when warm (`0` when unknown).
    pub tokens: u32,
    /// Estimated seconds until a running warm-up finishes, when a prefill rate is known.
    pub eta_secs: Option<u64>,
    /// Why the slot was last cold (`not warmed yet`, `memory pressure`, `idle unload`, ...).
    pub last_cold: Option<String>,
}

/// Daemon status snapshot returned by `wisp status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    /// Daemon process ID.
    pub pid: u32,
    /// Resident set size of the daemon in MiB (`0.0` if unavailable on OS).
    pub rss_mib: f64,
    /// Socket path where the daemon is listening.
    pub socket_path: String,
    /// Protocol version supported by the daemon.
    pub protocol_version: u32,
    /// Daemon uptime in seconds.
    pub uptime_secs: u64,
    /// Which program file the daemon runs; changes with every upgrade (empty = unknown).
    #[serde(default)]
    pub build: String,
    /// Requests that use a model, or wait for one or for their user.
    #[serde(default)]
    pub active_runs: u32,
    /// Latest host probe snapshot.
    pub host: HostCapabilities,
    /// Active adaptive profile.
    pub profile: AdaptiveProfile,
    /// What main's KV slot holds, as far as the daemon knows.
    #[serde(default)]
    pub kv_prefix: Option<KvPrefixStatus>,
}

/// Structured event emitted into the session stream and persisted for deterministic replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    /// Emitted when a new session starts.
    SessionStarted {
        /// Unique session ID.
        session_id: String,
        /// Role running the session (`main` unless routed elsewhere).
        role: String,
        /// Selected model identifier.
        model: String,
        /// Working directory.
        cwd: String,
    },
    /// Emitted once adaptive hardware/model constraints have been resolved for the turn.
    ProfileComputed {
        /// Unique session ID.
        session_id: String,
        /// Computed adaptive profile used for execution.
        profile: AdaptiveProfile,
    },
    /// Emitted when a turn runs on a different role than the previous one.
    Delegated {
        /// Unique session ID.
        session_id: String,
        /// Role name (`main`, `assistant`, or a custom role).
        role: String,
        /// Selected model identifier.
        model: String,
        /// Selected reasoning effort level.
        reasoning: ReasoningEffort,
        /// Short routing rationale.
        reason: String,
    },
    /// Streamed internal reasoning/thinking token delta.
    ReasoningDelta {
        /// Unique session ID.
        session_id: String,
        /// Incremental UTF-8 reasoning text.
        text: String,
    },
    /// Streamed text token delta produced by the inference backend.
    TokenDelta {
        /// Unique session ID.
        session_id: String,
        /// Incremental UTF-8 token text.
        text: String,
    },
    /// Emitted when a structured tool call has been parsed from the model stream.
    ToolCallObserved {
        /// Unique session ID.
        session_id: String,
        /// Backend tool call ID.
        call_id: String,
        /// Tool function name.
        name: String,
        /// Raw JSON arguments string.
        arguments_json: String,
    },
    /// Emitted when a diff-first edit proposal is prepared or applied.
    EditProposed {
        /// Unique session ID.
        session_id: String,
        /// Target file path.
        file: String,
        /// Number of `SEARCH`/`REPLACE` hunks.
        hunks: usize,
        /// Whether the hunks were applied (`true`) or pending/rejected (`false`).
        applied: bool,
        /// Concise diff summary.
        summary: String,
    },
    /// Emitted after executing a tool and compacting/truncating its output.
    ToolResult {
        /// Unique session ID.
        session_id: String,
        /// Matching tool call ID.
        call_id: String,
        /// Tool name.
        name: String,
        /// Whether output was truncated by the compactor.
        truncated: bool,
        /// Concise tool result summary.
        summary: String,
    },
    /// Emitted when rolling context compaction summarizes older turns.
    ContextCompacted {
        /// Unique session ID.
        session_id: String,
        /// Estimated token count before compaction.
        before_tokens: u32,
        /// Estimated token count after compaction.
        after_tokens: u32,
        /// Number of historical messages compacted.
        dropped_turns: usize,
        /// Whether a Lua `on_compact` hook supplied the summary.
        lua_summary: bool,
        /// What wrote the summary: `"digest"` (deterministic), `"llm:<role>"` (digest plus
        /// notes from that role's model) or `"lua"` (an `on_compact` hook).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summarizer: Option<String>,
    },
    /// Emitted when the memory guard acts on real pressure (RAM below the floor, or a memory
    /// stall); `action_taken` names the trigger and the actions. Occupied swap alone never fires it.
    MemoryPressure {
        /// Active session ID if applicable.
        session_id: Option<String>,
        /// Live available RAM in MiB.
        available_ram_mib: u64,
        /// Configured minimum reserve threshold in MiB.
        threshold_mib: u64,
        /// Remediation action taken.
        action_taken: String,
    },
    /// Emitted when a role's managed model server is started on demand.
    ChildSpawned {
        /// Unique session ID.
        session_id: String,
        /// Logical child identifier.
        child_id: String,
        /// Role assigned to this child.
        role: String,
        /// Model served by this child.
        model: String,
        /// OS PID if `wisp` spawned and manages the child server process.
        managed_pid: Option<u32>,
    },
    /// Emitted when a finished child stays resident (`idle_ttl` or `wait_for_user`).
    ChildWaiting {
        /// Unique session ID.
        session_id: String,
        /// Logical child identifier.
        child_id: String,
        /// Model served by this child.
        model: String,
        /// Active lifeline policy retaining the child.
        lifeline: ChildLifelinePolicy,
    },
    /// A client asked for another model in `main` or `assistant`: the previous one was unloaded
    /// (unless another role still uses it) and the new one loaded before this run.
    ModelSwitched {
        /// Session correlation ID.
        session_id: String,
        /// `main` or `assistant`.
        role: String,
        /// `models` key the role ran before (empty when none).
        from: String,
        /// `models` key it runs now.
        to: String,
    },
    /// Emitted when child model/server resources are released back to the OS.
    ChildReleased {
        /// Unique session ID.
        session_id: String,
        /// Logical child identifier.
        child_id: String,
        /// Model that was unloaded or stopped.
        model: String,
        /// Human-readable release trigger (`free_immediately`, `idle_ttl`, `user_released`, `memory_pressure`).
        reason: String,
    },
    /// Emitted when inference finishes for a turn.
    InferenceCompleted {
        /// Unique session ID.
        session_id: String,
        /// Token and timing statistics.
        stats: InferenceStats,
    },
    /// The assistant started: main asked a thinker for advice, or handed a worker a task.
    AssistantStarted {
        /// Unique session ID.
        session_id: String,
        /// `thinker` or `worker`.
        #[serde(default)]
        works_as: WorksAs,
        /// What triggered it: `"ask"` (main asked), `"stuck"` (repeated failed fixes), or
        /// `"delegate"` (main handed a worker a task).
        trigger: String,
        /// Assistant model identifier.
        model: String,
    },
    /// The assistant finished: a thinker's advice or a worker's report.
    AssistantDone {
        /// Unique session ID.
        session_id: String,
        /// `thinker` or `worker`.
        #[serde(default)]
        works_as: WorksAs,
        /// What triggered it (see [`AgentEvent::AssistantStarted`]).
        trigger: String,
        /// Assistant model identifier.
        model: String,
        /// The question (thinker) or task (worker) from main.
        question: String,
        /// The advice or report main gets back.
        answer: String,
        /// Assistant inference statistics, if reported.
        stats: Option<InferenceStats>,
    },
    /// User-facing notice text emitted by Lua (`wisp.notify`), rendered on stderr by the CLI.
    Notice {
        /// Unique session ID.
        session_id: String,
        /// Notice text (printed verbatim).
        text: String,
    },
    /// The agent wants to edit a file or run a command and waits for the client to answer
    /// with [`RpcMethod::ApprovalReply`] (only sent when `RunRequest.interactive_approval`).
    ApprovalRequested {
        /// Unique session ID.
        session_id: String,
        /// Correlation ID to echo back in the reply.
        approval_id: String,
        /// `edit` or `shell`.
        kind: String,
        /// One-line description (file path or command).
        summary: String,
        /// Preview: a unified-style diff for edits, the full command for shell.
        detail: String,
    },
    /// Project instruction files (`AGENTS.md`, `CLAUDE.md`, ...) folded into the system prompt.
    InstructionsLoaded {
        /// Unique session ID.
        session_id: String,
        /// Display paths in prompt order (general to specific).
        files: Vec<String>,
        /// Instruction bytes included in the system prompt.
        bytes: usize,
        /// Whether any file was cut to fit the context budget.
        truncated: bool,
    },
    /// Emitted cleanly at session completion.
    SessionFinished {
        /// Unique session ID.
        session_id: String,
        /// The model ended by itself; `false` when a limit or a check stopped it.
        complete: bool,
    },
    /// Emitted when a non-fatal or terminal error occurs.
    Error {
        /// Unique session ID if available.
        session_id: Option<String>,
        /// Human-readable error message.
        message: String,
    },
}

/// RPC method dispatched by `wisp` clients to `wispd`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", content = "params", rename_all = "snake_case")]
pub enum RpcMethod {
    /// Check daemon health, latency, and RSS.
    Ping,
    /// Which build the daemon is and whether it is busy. Answered at once, without probing.
    Build,
    /// Run live host probe + backend model discovery + adaptive policy report.
    Doctor,
    /// Execute a streaming `ask` turn.
    Ask(AskRequest),
    /// Execute a multi-turn, tool-using agent loop (`wisp run`).
    Run(RunRequest),
    /// Hot-reload Lua scripts and configuration inside the running daemon.
    ReloadLua,
    /// List or search recorded sessions.
    ListSessions {
        /// Optional full-text search query.
        query: Option<String>,
        /// Maximum number of rows to return.
        limit: usize,
    },
    /// List role model servers `wispd` started on demand.
    ListChildren,
    /// Stop one or all idle on-demand role model servers.
    ReleaseChild {
        /// Optional specific child ID to release (`None` = release all).
        child_id: Option<String>,
    },
    /// Stop the daemon and its model servers, whatever runs. Every daemon accepts it, also one
    /// of another protocol version. Answered once the servers are gone.
    Shutdown,
    /// Like [`RpcMethod::Shutdown`], but only when nothing runs ([`RpcPayload::NotIdle`]
    /// otherwise). Once agreed, no new run is accepted.
    ShutdownIfIdle,
    /// Answer an [`AgentEvent::ApprovalRequested`] on the connection running the session.
    ApprovalReply {
        /// The `approval_id` being answered.
        approval_id: String,
        /// The user's decision.
        decision: ApprovalDecision,
    },
    /// Report main's KV prefix state; with `start`, prefill it for a session in `cwd` if cold.
    ///
    /// Replies at once. The warm-up runs in the background, and a run sent meanwhile waits for it.
    Warm(WarmRequest),
}

/// Parameters of [`RpcMethod::Warm`]: the inputs that shape a run's prefix.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WarmRequest {
    /// Working directory of the session (selects project instructions and workspace Lua).
    pub cwd: String,
    /// Plan mode: warm the tool list a read-only run offers.
    #[serde(default)]
    pub read_only: bool,
    /// Role → model overrides the client sends with its runs. A warm-up never switches models.
    #[serde(default)]
    pub roles: std::collections::BTreeMap<String, String>,
    /// Start a warm-up when cold (`false` only reports the state).
    #[serde(default)]
    pub start: bool,
}

/// A user's answer to an approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Allow this one action.
    Allow,
    /// Allow this action and every later one of the same kind in this session.
    AllowAlways,
    /// Refuse this action.
    Deny,
}

/// Client-to-daemon NDJSON request envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    /// Client-assigned correlation ID.
    pub id: String,
    /// Wire protocol version.
    pub version: u32,
    /// Method and typed parameters.
    #[serde(flatten)]
    pub call: RpcMethod,
}

impl RpcRequest {
    /// Construct a versioned RPC request envelope.
    #[must_use]
    pub fn new(id: impl Into<String>, call: RpcMethod) -> Self {
        /// Daemons of this version accept no other, and a daemon of any version must be stoppable.
        const FIRST_VERSION: u32 = 1;
        Self {
            id: id.into(),
            version: match call {
                RpcMethod::Shutdown => FIRST_VERSION,
                _ => PROTOCOL_VERSION,
            },
            call,
        }
    }
}

/// Typed terminal response payload returned by an RPC call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum RpcPayload {
    /// Result of `Ping`.
    Pong(Box<DaemonStatus>),
    /// Result of `Doctor`.
    Doctor(Box<DoctorReport>),
    /// Result of `Ask` after streaming completes.
    AskDone {
        /// Persisted session ID.
        session_id: String,
        /// Final turn statistics if emitted by backend.
        stats: Option<InferenceStats>,
    },
    /// Result of `Run` after the agent loop finishes.
    RunDone {
        /// Persisted session ID.
        session_id: String,
        /// Number of inference steps executed.
        steps: u32,
        /// The model ended by itself; `false` when a limit or a check stopped it.
        complete: bool,
        /// Final turn statistics if emitted by backend.
        stats: Option<InferenceStats>,
    },
    /// Result of `ReloadLua`.
    Reloaded {
        /// Number of registered Lua hook handlers.
        hooks: usize,
        /// Number of registered custom Lua tools.
        tools: usize,
        /// Names of registered custom Lua harnesses.
        harnesses: Vec<String>,
    },
    /// Result of `ListSessions`.
    Sessions(Vec<SessionSummary>),
    /// Result of `ListChildren` or `ReleaseChild`.
    Children(Vec<ChildStatus>),
    /// Result of `Shutdown` or `ShutdownIfIdle`; the daemon stops after sending it.
    ShuttingDown,
    /// Result of `ShutdownIfIdle` when something runs; the daemon goes on.
    NotIdle {
        /// Requests in progress.
        active_runs: u32,
    },
    /// Result of `Build`.
    Build {
        /// See [`DaemonStatus::build`].
        build: String,
        /// See [`DaemonStatus::active_runs`].
        active_runs: u32,
    },
    /// Result of `Warm`.
    KvPrefix(KvPrefixStatus),
}

/// Daemon-to-client NDJSON response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "frame", rename_all = "snake_case")]
pub enum RpcResponse {
    /// Intermediate streaming event associated with an active request.
    Event {
        /// Correlation ID matching the request.
        id: String,
        /// Event payload.
        event: AgentEvent,
    },
    /// Final successful response terminating the request stream.
    Result {
        /// Correlation ID matching the request.
        id: String,
        /// Terminal typed payload.
        payload: RpcPayload,
    },
    /// Terminal error response.
    Error {
        /// Correlation ID matching the request.
        id: String,
        /// Stable machine-readable error code.
        code: String,
        /// Human-readable error message.
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ide::{EditorDiagnostic, EditorDiagnosticSeverity, EditorSnapshot};
    use crate::policy::ModelClass;

    #[test]
    fn model_class_thresholds_map_consistently() {
        assert_eq!(ModelClass::from_params_billions(1.5), ModelClass::Micro);
        assert_eq!(ModelClass::from_params_billions(4.0), ModelClass::Small);
        assert_eq!(ModelClass::from_params_billions(8.0), ModelClass::Medium);
        assert_eq!(ModelClass::from_params_billions(32.0), ModelClass::Large);
    }

    #[test]
    fn approval_reply_wire_format_is_stable() -> Result<(), serde_json::Error> {
        // Documented in docs/CLI_REFERENCE.md for third-party clients.
        let line = r#"{"id":"r","version":2,"method":"approval_reply","params":{"approval_id":"a1","decision":"allow_always"}}"#;
        let req: RpcRequest = serde_json::from_str(line)?;
        assert_eq!(
            req.call,
            RpcMethod::ApprovalReply {
                approval_id: "a1".to_string(),
                decision: ApprovalDecision::AllowAlways,
            }
        );
        let ev = AgentEvent::ApprovalRequested {
            session_id: "s".to_string(),
            approval_id: "a1".to_string(),
            kind: "shell".to_string(),
            summary: "ls".to_string(),
            detail: "ls".to_string(),
        };
        let json = serde_json::to_value(&ev)?;
        assert_eq!(json["type"], "approval_requested");
        assert_eq!(json["approval_id"], "a1");
        Ok(())
    }

    #[test]
    fn rpc_request_and_event_roundtrip_json() -> Result<(), Box<dyn std::error::Error>> {
        let req = RpcRequest::new(
            "req-1",
            RpcMethod::Ask(AskRequest {
                prompt: "explain diff".to_string(),
                stdin_context: Some("+fn main() {}".to_string()),
                model_override: None,
                cwd: "/tmp/project".to_string(),
            }),
        );
        let json = serde_json::to_string(&req)?;
        let decoded: RpcRequest = serde_json::from_str(&json)?;
        assert_eq!(decoded, req);

        let event = AgentEvent::TokenDelta {
            session_id: "sess-1".to_string(),
            text: "hello".to_string(),
        };
        let frame = RpcResponse::Event {
            id: "req-1".to_string(),
            event,
        };
        let frame_json = serde_json::to_string(&frame)?;
        let decoded_frame: RpcResponse = serde_json::from_str(&frame_json)?;
        assert_eq!(decoded_frame, frame);
        Ok(())
    }

    #[test]
    fn a_daemon_of_any_version_can_be_stopped() -> Result<(), serde_json::Error> {
        let stop = serde_json::to_string(&RpcRequest::new("s", RpcMethod::Shutdown))?;
        assert_eq!(stop, r#"{"id":"s","version":1,"method":"shutdown"}"#);
        let idle = serde_json::to_string(&RpcRequest::new("s", RpcMethod::ShutdownIfIdle))?;
        assert_eq!(
            idle,
            r#"{"id":"s","version":2,"method":"shutdown_if_idle"}"#
        );
        Ok(())
    }

    #[test]
    fn inference_stats_throughput_handles_zero_durations() {
        let zero = InferenceStats {
            model: "test".to_string(),
            backend: BackendKind::Mock,
            ttft_ms: 0,
            prompt_tokens: 0,
            prompt_eval_ms: 0,
            decode_tokens: 0,
            decode_ms: 0,
            cache_hit_tokens: None,
        };
        assert_eq!(zero.decode_tok_per_sec(), 0.0);

        let nonzero = InferenceStats {
            decode_tokens: 100,
            decode_ms: 2000,
            ..zero
        };
        assert!((nonzero.decode_tok_per_sec() - 50.0).abs() < f64::EPSILON);
    }

    #[test]
    fn child_lifeline_and_editor_dto_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let policies = [
            ChildLifelinePolicy::FreeImmediately,
            ChildLifelinePolicy::IdleTtl { secs: 45 },
            ChildLifelinePolicy::WaitForUser,
        ];
        for p in policies {
            let encoded = serde_json::to_string(&p)?;
            let decoded: ChildLifelinePolicy = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, p);
        }

        let snap = EditorSnapshot {
            ide_name: "lsp".to_string(),
            cwd: "/tmp/repo".to_string(),
            active_file: Some("src/lib.rs".to_string()),
            language_id: Some("rust".to_string()),
            cursor_line: 10,
            cursor_col: Some(4),
            selection: None,
            selected_text: None,
            diagnostics: vec![EditorDiagnostic {
                file: "src/lib.rs".to_string(),
                line: 10,
                col: 1,
                severity: EditorDiagnosticSeverity::Error,
                message: "type mismatch".to_string(),
                source: Some("rust-analyzer".to_string()),
            }],
        };
        let snap_json = serde_json::to_string(&snap)?;
        assert_eq!(serde_json::from_str::<EditorSnapshot>(&snap_json)?, snap);

        let release = RpcRequest::new(
            "rel-1",
            RpcMethod::ReleaseChild {
                child_id: Some("role:reviewer".to_string()),
            },
        );
        let rel_json = serde_json::to_string(&release)?;
        assert_eq!(serde_json::from_str::<RpcRequest>(&rel_json)?, release);
        Ok(())
    }
}
