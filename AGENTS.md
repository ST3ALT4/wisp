# AGENTS.md

Guidelines for AI coding agents working in the **wisp** (*CPU-First Extensible Agent Harness*) repository.

## Project Overview

`wisp` is a **Rust**-based client-server agent harness built around:
1. **Universal CPU & Model Adaptation:** Probe host CPU topology, live available RAM, and backend model footprints at runtime (`sysprobe` + `AdaptiveProfile`). Never hardcode thread counts, RAM sizes, or model names in runtime logic.
2. **CPU & Memory Discipline:** Fast client startup (`< 10 ms` target), minimal daemon RSS (`< 25 MiB` idle target), zero unnecessary cloning in streaming hot paths, and bounded concurrency (`tokio::sync` channels/semaphores).
3. **LuaJIT Extensibility & Universal IDE Bridge:** Keep core hot paths (agent loop, context packing, streaming, RPC, I/O) in Rust; expose clean, capability-sandboxed LuaJIT (`mlua`) hooks, Lua-driven configuration (`wisp.setup`), and an editor-agnostic `wisp-ide` bridge (with IDE LSP queries and compact dev-env tools).
4. **Deterministic Transcripts & Safety:** Emit structured `AgentEvent` records to the plain-text session store (`index.tsv` + `<id>.log`) for inspection/replay, and gate edits/shells behind explicit boundaries.

---

## Workspace Structure

Organize code strictly within the 5-crate workspace:
- `crates/wisp-proto`: Pure serializable DTOs, wire protocol, telemetry, and error codes (no heavy runtime/network deps).
- `crates/wisp-ide`: Editor-agnostic `IdeBridge` trait, `LspQuery` contract, capability flags, and error types decoupling core loops from specific IDEs.
- `crates/wisp-core`: `sysprobe`, `AdaptiveProfile` governor, inference providers (`Ollama`, `llama-server`, `MockProvider`), plain-text session store, UDS daemon, orchestrator, child lifecycle manager, and diff-first/dev-env tool & verify subsystems.
- `crates/wisp-lua`: Sandboxed LuaJIT worker, bitmask-gated lifecycle hooks, custom roles/tools/harnesses, and Host SDK bridge.
- `crates/wisp-cli`: Single `wisp` binary entrypoint, CLI parser, daemon auto-spawner, and `ratatui` TUI (`wisp -t`).

---

## Rust Coding Conventions

- **Formatting & Linting:**
  - Always run `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings` before finishing any task.
- **No Unchecked Panics:**
  - Workspace lints deny `unsafe_code`, `clippy::unwrap_used`, `clippy::expect_used`, and `clippy::panic`.
  - Use `thiserror` for structured library errors (`CoreError`, `ProtoError`, etc.) and `anyhow` at the `wisp-cli` binary boundary.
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
- Never claim tests, builds, or benchmarks pass without executing them after your final edit.
