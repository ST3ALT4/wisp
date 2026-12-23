# Architecture

wisp is a thin client (`wisp`) talking to a daemon (`wispd`) over a Unix socket. The daemon runs the agent loop, owns the model servers, and calls into an embedded LuaJIT runtime for policy. The goal is that the user's hardware and model set the tok/s ceiling, not the harness.

```mermaid
flowchart LR
    CLI["wisp CLI / editor"] -->|"NDJSON over UDS"| Daemon["wispd (wisp-core)"]
    Daemon -->|"IDE socket (wisp-ide)"| IDE["Editor: diff review, LSP"]
    Daemon -->|"hooks, SDK"| Lua["LuaJIT thread (wisp-lua)"]
    Daemon -->|"UDS / HTTP (hyper)"| Main["main model server"]
    Daemon -->|"on-demand"| Role["role servers (role:name)"]
    Daemon --> Store["index.tsv + <id>.log"]
```

## Crates

| Crate | Role |
| :--- | :--- |
| `wisp-proto` | Wire DTOs, `AgentEvent`, error codes. No runtime dependencies. |
| `wisp-ide` | `IdeBridge` trait, `SocketIdeBridge`, `LspQuery` |
| `wisp-config` | `WispConfig`, parsers, XDG paths, embedded starter files |
| `wisp-sysprobe` | CPU/RAM probing, memory-pressure guard, `AdaptiveProfile` |
| `wisp-inference` | Providers (llama-server, Ollama, OpenAI-compatible, mock), `hyper` client, managed `llama-server`, `ChildLifecycleManager` |
| `wisp-store` | Plain-text session store, edit journal |
| `wisp-tools` | Built-in tools, approvals, context packing |
| `wisp-lua` | Sandboxed LuaJIT runtime, hooks, Host SDK bridge |
| `wisp-core` | Agent loop, verify, role routing, Lua bridge, daemon |
| `wisp-cli` | `wisp` binary: sync UDS client, daemon spawner, terminal UI |
| `wisp-eval` | Development tool: task-success evaluation ([evals](EVALS.md)); not released |

## Hardware governor

At startup and before each turn, `wisp-sysprobe` builds an `AdaptiveProfile` from the CPU topology (physical/logical cores, P/E split, L3 groups), live `/proc/meminfo`, and the active machine mode (a `ModeSpec` registered from Lua). It decides decode and prefill threads, context size, which cores stay free for the desktop, and the RAM budget models must fit. The governor reads only the resolved spec; it never branches on a mode name.

Decode is memory-bandwidth bound, so `-t` stays on P-cores; prefill is compute bound, so `-tb` may add E-cores. Each managed `llama-server` is pinned with `taskset`. A GPU start that hangs or fails is tried again with less (no memory mapping, no draft model, then the CPU), and the next run says so. A background watchdog unloads idle role servers under RAM, swap or PSI pressure.

## Inference and the KV cache

- **Transport:** `hyper` 1.x over `unix://` (default for managed servers on Linux), `http://` and `https://` (rustls). HTTP/2 is compiled out.
- **One slot for main:** main's server has one KV slot, owned by main. The prompt is ordered so the stable part (system prompt, tool schemas, project instructions) is a byte-identical prefix and dynamic context comes last, so each turn prefills only what is new. Roles that need their own context (assistant, summarizer) run on their own servers.
- **Continued chats:** each user turn is saved exactly as sent (prompt plus its `<context>` block), so a `--continue` request repeats the tokens already in the slot and prefills only the reply and the new prompt.
- **Warm-up:** a `Warm` request (from `wisp warm`, `wisp chat` and wisp.nvim) prefills the exact prefix the next run will send while the user types. A run arriving mid-warm-up waits for it and reuses it.
- **Retries:** a request that fails before any token (connection refused, 429, 5xx) is retried with backoff; once tokens stream nothing is retried. Stalled streams fail with a clear error instead of hanging.
- **Bounded output:** tool output, IDE snapshots and verify failures are cut head+tail to fixed budgets so they never flood the context.

## Roles and lifecycles

`main`, `assistant` and custom roles each resolve to their own model's provider. Turns wait on a semaphore for the cores they run on (main, side, or none for a remote server), so the backend is never oversubscribed. A wisp-managed role server that is not preloaded starts on its first turn as `role:<name>`, and `ChildLifecycleManager` applies its `after` policy (unload, keep warm for a TTL, keep until released).

## Lua boundary

The Lua state lives on one dedicated thread and never leaves it; values cross as `serde_json::Value` ↔ Lua tables, and SDK calls return to the async side over a bounded channel. Hooks are gated by a bitmask, so an unregistered hook costs nothing. A hook error becomes `CoreError::Lua` and never crashes the daemon. Sandbox limits: no `io`/`debug`/`ffi`/`os.execute`, bytecode rejected, 16 MiB memory, instruction-count limit.

## Invariants

- **Framing:** every socket and stdin reader has a line/byte cap (`MAX_RPC_LINE_BYTES`); streaming uses bounded `tokio::sync::mpsc`.
- **Socket access:** the daemon socket is `0600` and every peer's UID must match its owner.
- **Command sandbox:** every workspace command goes through `wisp-tools/src/sandbox.rs`, which wraps it in `bwrap`: host read-only except the workspace, no network, credentials and service sockets hidden ([details](CONFIGURATION.md#command-sandbox)).
- **Shell environment:** commands start without secret-looking variables unless listed in `tools.keep_env`.
- **Transcripts:** sessions are plain text under `$XDG_DATA_HOME/wisp/sessions/` (`index.tsv` + `<id>.log`), guarded against path traversal; every write is journaled for `wisp undo`.
- **Errors:** clients see stable `CoreError::code()` strings, never panics or backtraces.
