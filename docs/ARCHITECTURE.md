# `wisp` Architecture & Implementation Design

> **Core Thesis:** Local CPU agent harnesses fail when they hardcode model names, over-subscribe memory bandwidth/OS RAM, blow the KV cache on tool outputs, or block fast CLI calls on Tokio runtime initialization. `wisp` keeps core execution loops in Rust, adapts live to host hardware + the Lua-defined machine mode, delegates optional extensibility to a sandboxed in-process LuaJIT runtime (`mlua`), and decouples IDE control behind `wisp-ide`.

---

## 1. Five-Crate Workspace Layout

```
crates/
├── wisp-proto/     # Pure DTOs, UDS NDJSON frames, AgentEvent, MAX_RPC_LINE_BYTES
├── wisp-ide/       # Editor-agnostic IdeBridge trait, SocketIdeBridge (NDJSON UDS), LspQuery, IdeCapabilities
├── wisp-lua/       # Sandboxed in-process LuaJIT (mlua) runtime thread, bitmask hooks, modular lua/ require loader, Host SDK bridge
├── wisp-config/    # WispConfig, backend/role/mode types, parsers, XDG paths, embedded Lua init bundle
├── wisp-sysprobe/  # CPU/RAM probing, memory-pressure guard, AdaptiveProfile governor
├── wisp-inference/ # Providers, hyper-backed LocalHttpClient, managed llama-server, ChildLifecycleManager
├── wisp-store/     # Plain-text EventStore (index.tsv + <id>.log), edit journal
├── wisp-tools/     # ToolExecutor (with dev-env tools), PrefixManager/ContextBudgeter
├── wisp-core/      # Agent loop, verify, RoleRegistry/routing, Lua bridge, UDS DaemonRuntime
└── wisp-cli/       # Fast `wisp` binary entrypoint, sync UDS client, terminal-width UI renderer, daemon auto-spawner
```

### Runtime Architecture

```mermaid
flowchart LR
    User["Terminal / External IDE"] -->|"Sync NDJSON UDS"| Daemon["wispd DaemonRuntime (wisp-core)"]
    Daemon -->|"SocketIdeBridge (wisp-ide)"| ExtIDE["External IDE (wisp.nvim / IDE LSP + Diff Review)"]
    Daemon -->|"Bitmask Hooks / SDK channels"| Lua["Sandboxed LuaJIT thread (wisp-lua, mlua)"]
    Daemon -->|"UDS / HTTP/1.1 / HTTPS (hyper)"| Primary["llama-server / Ollama / OpenAI-compatible"]
    Daemon -->|"ChildLifecycleManager"| Sidecar["On-demand Role Server (role:name)"]
    Daemon -->|"Append-only Logs"| Store["Plain-Text Store (index.tsv + *.log)"]
```

---

## 2. Adaptive Hardware Governor (`sysprobe` + machine modes)

At daemon startup and before each session turn, `wisp-sysprobe` computes an [`AdaptiveProfile`](../crates/wisp-proto/src/hardware.rs):
1. **CPU Topology & OS Headroom:** Probes physical/logical core counts and L3 cache groups. The active machine mode (a `ModeSpec` registered from Lua, normally `~/.config/wisp/plugin/profiles.lua`) decides how many physical cores stay reserved for desktop responsiveness, the OS `nice` level for `wisp` + tool/build subprocesses pinned onto those cores, RAM shares, context floor/cap and the build gate. `daily_driver` and `eco` keep cores free; `max` opens all physical cores and inference headroom. The governor never branches on a mode name: it reads only the resolved spec, and Rust keeps a single fallback spec for when Lua defines no mode.
2. **Memory & Swap Ceiling:** Reads live `/proc/meminfo` (`MemAvailable`, `SwapTotal - SwapFree`). Scales `max_num_ctx`, picks the main model that fits the RAM budget, and enforces background RAM/swap watchdog checks.
3. **Model Footprint Inspection:** Queries `/v1/models` and `/props` (on `llama-server`) or `/api/tags` + `/api/show` (on `Ollama`), preferring tool-capable models cleanly when running `wisp run`.

---

## 3. Inference Transport (`hyper` `LocalHttpClient`), KV Cache & Tool Compaction

- **Battle-Tested Lightweight HTTP/1.1, HTTPS & UDS:** `crates/wisp-inference/src/local_http.rs` wraps `hyper` (`1.x`) + `hyper-util` (`client-legacy`, `http1`, `tokio`) + `hyper-rustls` (`ring` + `webpki-roots`), keeping HTTP/2 compiled out while supporting `http://`, `https://` TLS, and `unix://` domain sockets (`UnixConnector`) with `TCP_NODELAY`, `30s` TCP keepalive, `60s` idle pool, and `5s`/`8s` timeouts. On Linux, managed `llama-server` defaults to `$XDG_RUNTIME_DIR/wisp-llama.sock`.
- **Unified Providers:** `LlamaCppProvider`, `OllamaProvider`, generic `OpenAiProvider` (for vLLM, LM Studio, OpenRouter, LiteLLM, SGLang, llamafile, etc.), and `MockProvider`.
- **Retries & Stall Detection:** a streaming completion that fails *before any data arrives* (connection refused/reset, HTTP 429, 500, 502, 503, 504, e.g. `llama-server` still loading a model) is retried up to 3 times with 0.5 s, 1 s, 2 s backoff (or the server's `Retry-After`, capped at 30 s). Once tokens stream nothing is retried, so output is never duplicated. A stream that sends nothing for 15 min before its first chunk (CPU prompt processing can be slow) or 3 min between chunks fails with a clear "stalled" error instead of hanging. Other 4xx errors fail immediately.
- **KV Prefix Caching:** `PrefixManager` separates the immutable prefix (`system` prompt + pre-serialized `tools_raw_json` + initial user message) pinned to `id_slot = 0` from dynamic git/LSP diagnostics suffixes injected on the newest turn.
- **Keeping the prefix warm (`daemon/warm.rs`):** llama-server never expires a slot on a timer, so warmth is tracked by events: a `Warm` RPC (sent by `wisp chat` on start and by wisp.nvim when its panel opens) prefills the exact prefix the next run will send (`agent::build_main_prefix`, shared with the run) with `max_tokens: 1` while the user types. It is skipped when the slot already holds that prefix, and never cut short by a timeout, since a dropped request makes the server discard the half-filled slot. An ask, an idle unload, a successful memory-pressure erase or a config reload marks the slot cold. A run sent during a warm-up waits on main's gate (with a `finishing warm-up… ~Ns` notice) and then reuses it. `wisp warm --status` and `wisp doctor` show the state (`kv prefix  warm · 1,218 tok · 14m`).
- **Bounded Tool Outputs:** `ContextBudgeter` and `truncate_tool_output` preserve head + tail diagnostics within `8 KiB` bounds across built-in tools (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`), IDE snapshots, and post-edit `verify.command` failure output.

---

## 4. Mechanisms in Rust, Policy in Lua

wisp's defining feature is that the harness is programmable end to end. Rust supplies the mechanisms (providers, KV slots, CPU placement, on-demand servers, lifelines, compaction, the tool loop); Lua decides how to use them.

- **Roles (`routing.rs` `RoleRegistry`):** `main`, `assistant` and every custom role resolve to a provider built from *their own* model's backend. Roles on main's server share main's provider and inference semaphore; other servers get their own cached provider and wait on the permit of the cores they run on (`routing::gate_for`: main, side, or none for a remote server). The assistant uses the same rule. There is no built-in "fast" tier: `fast` is just a custom role.
- **Default route:** every turn runs on `main`. Reasoning effort is the explicit override, else the role's `reasoning_effort`, else `high` after two failed repairs, else `low`.
- **`on_route`:** sees `{ prompt, step, repair_attempt, role, model, reasoning_effort, roles, ... }` and may return `{ role, model, reasoning_effort, sampling, lifeline }`. Keyword routing or model triage are a few lines of Lua; see [`examples/router.lua`](examples/router.lua).
- **`on_verify_fail`:** the thinker assistant is consulted after two failed verifications in a row (`roles.assistant.on` with `"stuck"`); returning `{ consult = true|false, question? }` forces or skips that.
- **`on_compact`:** history is folded into a structured deterministic digest (files, commands and exit codes, open problems, task carried verbatim; earlier digests are merged). `agent.compaction_summarizer` lets a role add notes on top (bounded prompt, timeout, digest fallback, never under memory pressure); a hook returning `{ summary = "..." }` overrides both.
- **Harnesses:** `wisp.register_harness` replaces the whole agent loop; `wisp.infer`, `wisp.child.run`, `wisp.tool` and `wisp.verify` expose the same mechanisms.

### Configuration & role lifecycles

1. **Layered Configuration (`config/` + `lua_bridge/`):**
   - Built-in adaptive defaults -> `WISP_*` env vars -> `~/.config/wisp/init.lua` (`wisp.setup`) + `plugin/**/*.lua` -> workspace `$PWD/.wisp/init.lua` + `.wisp/plugin/**/*.lua` (SHA-256 trust gated) -> CLI flags. Plugin files load recursively, like nvim's `plugin/`; every one (including the default `profiles.lua` and `ui.lua` that `wisp config init` writes) is switchable with `plugins = { name = false }`; nothing Lua is embedded in the binary except the worker runtime and LuaLS stubs.
   - `wisp daemon reload` hot-reloads Lua config, modules, hooks, harnesses, and tools, clears caches, and rebuilds the main HTTP provider and releases role servers live when backend kind or endpoint URLs change.
2. **On-demand role servers (`ChildLifecycleManager`):**
   - A role whose model is wisp-managed (`file = ...` or `exec.cmd`) and not preloaded is started on its first routed turn and tracked as `role:<name>`. `placement = "side"` puts it on a reserved core next to main.
   - `on_child_start` can cancel or patch the start; `on_child_done` can change the lifeline afterwards. `ChildLifecycleManager` enforces `FreeImmediately` (unload/kill immediately after step), `IdleTtl` (keep warm up to `idle_ttl_secs`), or `WaitForUser` (`wisp status` / `wisp status --release` or RAM-pressure eviction).

---

## 5. Sandbox, IPC & Session Storage Invariants

- **LuaJIT Sandboxing:** Runs LuaJIT in-process on a dedicated `wisp-lua` thread (`mlua`, vendored; the `Lua` state never leaves that thread, values cross as `serde_json::Value` <-> Lua tables, SDK calls go back to the async side over a bounded channel) with a `16 MiB` (`16384 KiB`) memory limit (`max_memory_kib`), user scripts run in a separate environment without `io`, `debug`, `package`, `ffi`, `dofile`/`loadfile`, `getfenv`/`setfenv` or `os.execute` (only `os.time/clock/date/difftime/getenv`), with `require` and `load` re-implemented to stay inside that environment and reject bytecode; workspace `.wisp/*.lua` and `.wisp/lua/**` files must all be trusted and the worker runs the exact bytes that were hashed (files added or swapped after the check are never loaded), outbound HTTP only via `wisp.http.get` behind the opt-in `net` capability, instruction-count hook (mlua `set_hook`; the `debug` library is never loaded) aborting runaway scripts (`max_instructions = 250000`), and O(1) bitmask hook gating.
- **Bounded Framing & Responsive CLI Rendering:** The CLI client uses synchronous `StdUnixStream` + capped `BufReader` (`MAX_RPC_LINE_BYTES`) and formats output via `crates/wisp-cli/src/ui/` + `output.rs` (`terminal_size` + `unicode-width` + `anstyle`, respecting `COLUMNS`, `NO_COLOR`, TTY detection, universal `--json`, and raw `stdout` token streaming); the daemon uses `LinesCodec::new_with_max_length(MAX_RPC_LINE_BYTES)` and bounded `tokio::sync::mpsc` / `Semaphore` channels.
- **Minimal CLI, Lua-Rendered Extras:** Human CLI views stay short (`--json` keeps every field). Telemetry footers, routing, and child notes are printed by Lua hooks through `wisp.notify` → `AgentEvent::Notice` (stderr), starting from the default `plugin/ui.lua`.
- **Plain-Text Transcripts:** Sessions persist under `$XDG_DATA_HOME/wisp/sessions/` in human-inspectable `index.tsv` and `<session_id>.log` files, guarded against path traversal.
- **Daemon Socket Access:** the RPC socket is created `0600`, and every connection's peer UID (`SO_PEERCRED`) must match the socket owner, so other local users can't drive the agent even when the runtime directory is shared.
- **Shell Environment:** `run_command`, `verify.command` and `wisp.verify.run` start without secret-looking variables (`*_KEY`, `*_TOKEN`, `*SECRET*`, `*_PASSWORD`, `*API_KEY*`, ...) unless listed in `tools.keep_env`, so a prompt-injected `env` can't read your API keys.

---

## 6. Build Status & Related Guides

All core workspace crates (`wisp-proto`, `wisp-ide`, `wisp-lua`, `wisp-config`, `wisp-sysprobe`, `wisp-inference`, `wisp-store`, `wisp-tools`, `wisp-core`, `wisp-cli`) are implemented and tested offline with deterministic mocks. External IDE adapters (such as `wisp-nvim`) live in separate repositories implementing `wisp_ide::IdeBridge`.

- [User & Quick-Start README](../README.md)
- [Complete User & Developer Guide](GUIDE.md)
- [Configuration & Tailscale Guide](CONFIGURATION.md)
- [CLI Reference](CLI_REFERENCE.md)
- [LuaJIT & Modular Config Guide](LUA_GUIDE.md)
- [Universal IDE Protocol](IDE_PROTOCOL.md)
- [Benchmarks & SLOs](BENCHMARKS.md)
