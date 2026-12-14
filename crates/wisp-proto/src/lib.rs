//! Shared wire protocol, hardware telemetry, and adaptive profile types for `wisp`.

pub mod error;
pub mod hardware;
pub mod ide;
pub mod policy;
pub mod rpc;

/// Current wire protocol version spoken between `wisp` clients and `wispd`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Maximum NDJSON line size accepted over the daemon socket (1 MiB).
pub const MAX_RPC_LINE_BYTES: usize = 1024 * 1024;

pub use error::ProtoError;
pub use hardware::{
    AdaptiveProfile, HostCapabilities, InferenceStats, MemorySnapshot, ModelProfile, TokenBudget,
};
pub use ide::{
    DiffHunk, EditorDiagnostic, EditorDiagnosticSeverity, EditorSelection, EditorSnapshot,
    IdeCapabilities,
};
pub use policy::{
    BackendKind, ChildLifelinePolicy, ConcurrencyGate, ModelClass, ReasoningEffort, SamplingParams,
    WarmupMode, WorksAs,
};
pub use rpc::{
    AgentEvent, ApprovalDecision, AskRequest, ChildStatus, DaemonStatus, DoctorReport,
    KvPrefixState, KvPrefixStatus, RpcMethod, RpcPayload, RpcRequest, RpcResponse, RunRequest,
    SessionSummary, WarmRequest,
};
