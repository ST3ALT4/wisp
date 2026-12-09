# `wisp` Architecture & Implementation Design

> **Core Thesis:** Local CPU agent harnesses fail when they hardcode model names, over-subscribe memory bandwidth/OS RAM, blow the KV cache on tool outputs, or block fast CLI calls on Tokio runtime initialization. `wisp` keeps core execution loops in Rust, adapts live to host hardware + `MachineProfile`, delegates optional extensibility to sandboxed out-of-process LuaJIT, and decouples IDE control behind `wisp-ide`.

---

## 1. Five-Crate Workspace Layout

```
crates/
├── wisp-proto/     # Pure DTOs, UDS NDJSON frames, AgentEvent, MachineProfile, MAX_RPC_LINE_BYTES
├── wisp-ide/       # Editor-agnostic IdeBridge trait, SocketIdeBridge (NDJSON UDS), LspQuery, IdeCapabilities
├── wisp-lua/       # Out-of-process sandboxed LuaJIT worker, bitmask hooks, modular lua/ require loader, Host SDK RPC
├── wisp-core/      # sysprobe, AdaptiveProfile, hyper-backed LocalHttpClient, RoleRegistry, ChildLifecycleManager,
│                   # PrefixManager/ContextBudgeter, ToolExecutor (with dev-env tools), EventStore, UDS DaemonRuntime
└── wisp-cli/       # Fast `wisp` binary entrypoint, sync UDS client, terminal-width UI renderer, daemon auto-spawner
```

### Runtime Architecture

```mermaid
flowchart LR
    User["Terminal / External IDE"] -->|"Sync NDJSON UDS"| Daemon["wispd DaemonRuntime (wisp-core)"]
    Daemon -->|"SocketIdeBridge (wisp-ide)"| ExtIDE["External IDE (wisp.nvim / IDE LSP + Diff Review)"]
    Daemon -->|"Bitmask Hooks / SDK Stdio"| Lua["Sandboxed /usr/bin/luajit (wisp-lua)"]
    Daemon -->|"UDS / HTTP/1.1 / HTTPS (hyper)"| Primary["llama-server / Ollama / OpenAI-compatible"]
    Daemon -->|"ChildLifecycleManager"| Sidecar["On-demand Role Server (role:name)"]
    Daemon -->|"Append-only Logs"| Store["Plain-Text Store (index.tsv + *.log)"]
```

---

## 2. Adaptive Hardware Governor (`sysprobe` + `MachineProfile`)

At daemon startup and before each session turn, `wisp-core::sysprobe` computes an [`AdaptiveProfile`](../crates/wisp-proto/src/hardware.rs):
1. **CPU Topology & OS Headroom:** Probes physical/logical core counts and L3 cache groups. Under `MachineProfile::DailyDriver` and `Eco`, reserves physical cores for desktop responsiveness and pins `wisp` + tool/build subprocesses onto reserved non-inference cores with optional OS `nice`. `MachineProfile::PureAi` opens all physical cores and inference headroom.
2. **Memory & Swap Ceiling:** Reads live `/proc/meminfo` (`MemAvailable`, `SwapTotal - SwapFree`). Scales `max_num_ctx`, picks the main model that fits the RAM budget, and enforces background RAM/swap watchdog checks.
3. **Model Footprint Inspection:** Queries `/v1/models` and `/props` (on `llama-server`) or `/api/tags` + `/api/show` (on `Ollama`), preferring tool-capable models cleanly when running `wisp run`.

---

## 3. Inference Transport (`hyper` `LocalHttpClient`), KV Cache & Tool Compaction

- **Battle-Tested Lightweight HTTP/1.1, HTTPS & UDS:** `crates/wisp-core/src/inference/local_http.rs` wraps `hyper` (`1.x`) + `hyper-util` (`client-legacy`, `http1`, `tokio`) + `hyper-rustls` (`ring` + `webpki-roots`), keeping HTTP/2 compiled out while supporting `http://`, `https://` TLS, and `unix://` domain sockets (`UnixConnector`) with `TCP_NODELAY`, `30s` TCP keepalive, `60s` idle pool, and `5s`/`8s` timeouts. On Linux, managed `llama-server` defaults to `$XDG_RUNTIME_DIR/wisp-llama.sock`.
- **Unified Providers:** `LlamaCppProvider`, `OllamaProvider`, generic `OpenAiProvider` (for vLLM, LM Studio, OpenRouter, LiteLLM, SGLang, llamafile, etc.), and `MockProvider`.
- **KV Prefix Caching:** `PrefixManager` separates the immutable prefix (`system` prompt + pre-serialized `tools_raw_json` + initial user message) pinned to `id_slot = 0` from dynamic git/LSP diagnostics suffixes injected on the newest turn.
- **Bounded Tool Outputs:** `ContextBudgeter` and `truncate_tool_output` preserve head + tail diagnostics within `8 KiB` bounds across built-in tools (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`), IDE snapshots, and post-edit `verify.command` failure output.

---

## 4. Mechanisms in Rust, Policy in Lua

wisp's defining feature is that the harness is programmable end to end. Rust supplies the mechanisms (providers, KV slots, CPU placement, on-demand servers, lifelines, compaction, the tool loop); Lua decides how to use them.

- **Roles (`routing.rs` `RoleRegistry`):** `main`, `advisor` and every custom role resolve to a provider built from *their own* model's backend. Roles on main's server share main's provider and inference semaphore; other servers get their own cached provider. There is no built-in "fast" tier: `fast` is just a custom role.
- **Default route:** every turn runs on `main`. Reasoning effort is the explicit override, else the role's `reasoning_effort`, else `high` after two failed repairs, else `low`.
- **`on_route`:** sees `{ prompt, step, repair_attempt, role, model, reasoning_effort, roles, ... }` and may return `{ role, model, reasoning_effort, sampling, lifeline }`. Keyword routing or model triage are a few lines of Lua; see [`examples/router.lua`](examples/router.lua).
- **`on_compact`:** history is folded into a deterministic digest unless the hook returns `{ summary = "..." }` (for example from `wisp.infer{ role = "fast" }`).
- **Harnesses:** `wisp.register_harness` replaces the whole agent loop; `wisp.infer`, `wisp.child.run`, `wisp.tool` and `wisp.verify` expose the same mechanisms.

### Configuration & role lifecycles

1. **Layered Configuration (`config/` + `lua_bridge/`):**
   - Built-in adaptive defaults -> `WISP_*` env vars -> `~/.config/wisp/init.lua` + `lua/profiles.lua` (`wisp.setup`, `wisp.register_mode`, plus LuaLS `lua/wisp_meta.lua` + `.luarc.json`) -> workspace `$PWD/.wisp/init.lua` (SHA-256 trust gated) -> CLI flags.
   - `wisp daemon reload` hot-reloads Lua config, modules, hooks, harnesses, and tools, clears caches, and rebuilds the main HTTP provider and releases role servers live when backend kind or endpoint URLs change.
2. **On-demand role servers (`ChildLifecycleManager`):**
   - A role whose model is wisp-managed (`file = ...` or `exec.cmd`) and not preloaded is started on its first routed turn and tracked as `role:<name>`. `placement = "side"` puts it on a reserved core next to main.
   - `on_child_start` can cancel or patch the start; `on_child_done` can change the lifeline afterwards. `ChildLifecycleManager` enforces `FreeImmediately` (unload/kill immediately after step), `IdleTtl` (keep warm up to `idle_ttl_secs`), or `WaitForUser` (`wisp status` / `wisp status --release` or RAM-pressure eviction).

---

## 5. Sandbox, IPC & Session Storage Invariants

- **LuaJIT Sandboxing:** Runs `/usr/bin/luajit` (falling back to `lua`) out-of-process with a `16 MiB` (`16384 KiB`) memory limit (`max_memory_kib`), stripped dangerous globals (`os.execute`, `io`, `debug`), instruction-count hook aborting runaway scripts (`max_instructions = 250000`), and O(1) bitmask hook gating.
- **Bounded Framing & Responsive CLI Rendering:** The CLI client uses synchronous `StdUnixStream` + capped `BufReader` (`MAX_RPC_LINE_BYTES`) and formats output via `crates/wisp-cli/src/ui/` + `output.rs` (`terminal_size` + `unicode-width` + `anstyle`, respecting `COLUMNS`, `NO_COLOR`, `--color`, universal `--json`, and raw `stdout` token streaming); the daemon uses `LinesCodec::new_with_max_length(MAX_RPC_LINE_BYTES)` and bounded `tokio::sync::mpsc` / `Semaphore` channels.
- **Minimal CLI, Lua-Rendered Extras:** Human CLI views stay short (`--json` keeps every field). Telemetry footers, routing, and child notes are printed by Lua hooks through `wisp.notify` → `AgentEvent::Notice` (stderr), starting from the generated `lua/ui.lua`.
- **Plain-Text Transcripts:** Sessions persist under `$XDG_DATA_HOME/wisp/sessions/` in human-inspectable `index.tsv` and `<session_id>.log` files, guarded against path traversal.

---

## 6. Build Status & Related Guides

All core workspace crates (`wisp-proto`, `wisp-ide`, `wisp-lua`, `wisp-core`, `wisp-cli`) are implemented and tested offline with deterministic mocks. External IDE adapters (such as `wisp-nvim`) live in separate repositories implementing `wisp_ide::IdeBridge`.

- [User & Quick-Start README](../README.md)
- [Complete User & Developer Guide](GUIDE.md)
- [Configuration & Tailscale Guide](CONFIGURATION.md)
- [CLI Reference](CLI_REFERENCE.md)
- [LuaJIT & Modular Config Guide](LUA_GUIDE.md)
- [Universal IDE Protocol](IDE_PROTOCOL.md)
- [Benchmarks & SLOs](BENCHMARKS.md)
