# AGENTS.md

Guidelines for AI coding agents working in the **wisp** (*Hardware-Adaptive (CPU / CPU+GPU) Extensible Agent Harness*) repository.

## Project Overview

`wisp` is a **Rust**-based client-server agent harness built around:
1. **Universal CPU / CPU+GPU Adaptation:** Probe host CPU topology, live available RAM, GPU devices and VRAM (when present), and backend model footprints at runtime (`sysprobe` + `AdaptiveProfile`). Derive threads, batch size, context size and layer offload from what is detected. Never hardcode thread counts, RAM/VRAM sizes, GPU vendors, offload layers, or model names in runtime logic. CPU-only hosts are first-class; a GPU speeds things up but is never required.
2. **Wisp Is Never the Bottleneck (max tok/s per profile):** The tok/s ceiling comes from the user's hardware, model and configured profile, not from wisp. Wisp's job is to get as close to that ceiling as possible:
   - pick settings from the detected profile;
   - keep the KV cache warm and reused (respect slot ownership);
   - avoid re-sending or re-tokenizing context;
   - avoid unnecessary cloning or allocation in streaming hot paths;
   - use bounded `tokio::sync` concurrency so the backend is never oversubscribed or starved.

   Harness overhead (RPC, framing, Lua hooks, context packing) must stay negligible next to inference time. Fast client startup and low idle daemon RSS still matter, but come second. Back performance claims with `docs/BENCHMARKS.md` numbers (raw backend vs. through wisp).
3. **LuaJIT Extensibility & Universal IDE Bridge:** Keep core hot paths (agent loop, context packing, streaming, RPC, I/O) in Rust; expose clean, capability-sandboxed LuaJIT (`mlua`) hooks, Lua-driven configuration (`wisp.setup`), custom roles/tools/harnesses, and an editor-agnostic `wisp-ide` bridge (with IDE LSP queries and compact dev-env tools). Rust provides the mechanism; Lua decides the policy.
4. **Deterministic Transcripts & Safety:** Emit structured `AgentEvent` records to the plain-text session store (`index.tsv` + `<id>.log`) for inspection/replay, and gate edits/shells behind explicit boundaries.

---

## Workspace Structure

Current crates:
- `crates/wisp-proto`: Pure serializable DTOs, wire protocol, telemetry, and error codes (no heavy runtime/network deps).
- `crates/wisp-ide`: Editor-agnostic `IdeBridge` trait, `LspQuery` contract, capability flags, and error types decoupling core loops from specific IDEs.
- `crates/wisp-config`: `WispConfig` and backend/role/mode types, config parsers, env overrides, XDG paths, and the embedded Lua init bundle.
- `crates/wisp-sysprobe`: Host CPU topology, live RAM/memory-pressure probing, and the `AdaptiveProfile` governor.
- `crates/wisp-inference`: Inference providers (`Ollama`, `llama-server`, OpenAI-compatible, `MockProvider`), `hyper` HTTP/UDS client, managed `llama-server` and child lifecycle manager, `build_provider`.
- `crates/wisp-store`: Plain-text session store (`index.tsv` + `<id>.log`) and the edit journal.
- `crates/wisp-tools`: Diff-first file/shell/git/LSP tools, approvals, and context packing (budget, digest, instructions, mentions, prefix).
- `crates/wisp-core`: Orchestration: agent loop and verify pipeline, role routing, per-hardware inference gates, Lua bridge, benchmarks, IDE adapters, and the UDS daemon. Re-exports the leaf crates under their old module names (`wisp_core::config`, `::inference`, ...).
- `crates/wisp-lua`: Sandboxed in-process LuaJIT runtime (`mlua`, on its own thread), bitmask-gated lifecycle hooks, custom roles/tools/harnesses, and Host SDK bridge.
- `crates/wisp-cli`: Single `wisp` binary entrypoint, CLI parser, daemon auto-spawner, and `ratatui` TUI (`wisp -t`).
- `crates/wisp-eval`: Development-only `wisp-eval` binary: runs the agent on the tasks in `evals/tasks`, grades them with hidden checks, and compares results (see `docs/EVALS.md`).

There is no fixed crate limit. Add a new crate when it gives a clear boundary: its own set of dependencies, an optional feature (e.g. a GPU backend), faster builds, or reuse. When adding one:
- keep `wisp-proto` dependency-light and avoid dependency cycles;
- add it to the workspace `Cargo.toml` and inherit the workspace lints;
- list it above.

---

## Rust Coding Conventions

- **Formatting & Linting:**
  - Always run `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings` before finishing any task.
- **No Panics & Safe Error Forwarding:**
  - Workspace lints deny `unsafe_code`, `clippy::unwrap_used`, `clippy::expect_used`, and `clippy::panic`.
  - Use `thiserror` for structured library errors (`CoreError`, `ProtoError`, etc.) and `anyhow` only at the `wisp-cli` binary boundary.
  - Forward errors with `?` and `#[from]` conversions up the chain (e.g. `ProtoError` / `LuaRuntimeError` / `IdeError` / `ConfigError` / `InferenceError` / `StoreError` / `ToolError` → `CoreError`, see `crates/wisp-core/src/error.rs`; leaf-crate errors map onto existing `CoreError` variants so wire codes stay stable). Add context (`.map_err`, `anyhow::Context`) rather than dropping it.
  - Never silently swallow errors (`let _ =`, `.ok()`, empty `match` arms) unless it is intentional and commented.
  - Errors sent over the wire use the stable `CoreError::code()` strings. Never leak panics, raw backtraces, or secrets to clients.
  - Lua hook errors are caught and forwarded as `CoreError::Lua`. A failing extension must not crash the daemon or the agent loop.
  - Backend and GPU failures (OOM, offload failure, server crash) surface as structured errors and, where possible, degrade gracefully (e.g. fewer offloaded layers or CPU fallback).
  - Tests must return `Result<(), ...>` (or `anyhow::Result<()>`) and propagate errors with `?` instead of calling `.unwrap()` or `.expect()`.
- **Bounded Concurrency & Framing:**
  - Use bounded `tokio::sync::mpsc` channels for streaming deltas and events.
  - Enforce explicit line/payload byte caps on socket and stdin readers to avoid OOM from malformed inputs.
- **Documentation:**
  - Add concise doc comments (`///`) on all public structs, enums, traits, functions, and configuration fields.

---

## Testing & Verification

- Run `cargo test --workspace` after every code change and report exact pass/fail counts.
- Tests must be deterministic and offline by default (use `MockProvider`, recorded wire fixtures, and `tempfile::TempDir` for store/UDS tests).
- Gate GPU-dependent paths (cargo feature or runtime detection) so the default test suite runs on CPU-only machines.
- Run every workspace command through `run_bounded_shell` or `sandbox::build_command`, so it is sandboxed.
- After changing prompts, tool schemas, tool output or the agent loop, compare `wisp-eval` results before and after.
- Never claim tests, builds, or benchmarks pass without executing them after your final edit.
