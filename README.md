# `wisp` — CPU-First Extensible Agent Harness

`wisp` is a local-first Rust coding agent harness built for **CPU-bound workstations, daily-driver laptops, and remote Tailscale inference servers**. It dynamically inspects host CPU topology and live free RAM, aims for minimal daemon overhead (targets: `< 25 MiB` idle RSS, `< 10 ms` CLI round-trip; see [BENCHMARKS.md](docs/BENCHMARKS.md)), defaults to Unix Domain Sockets on Linux for `llama-server` IPC, decouples editors behind `wisp-ide` (`--ide-socket`), and exposes an out-of-process sandboxed LuaJIT control plane.

---

## Documentation & Guides

| Guide | What You'll Learn |
| :--- | :--- |
| **[Complete User & Developer Guide](docs/GUIDE.md)** | End-to-end setup, local UDS `llama-server`, `backend.exec`, modular Lua, custom `sysinfo` modes, prompt/sampling tuning, and Neovim usage |
| **[Configuration & Tailscale Guide](docs/CONFIGURATION.md)** | Lua `wisp.setup` layering, machine modes, `llama-server` / `Ollama`, remote Tailscale setup, `backends` → `models` → `roles`, the assistant (thinker or worker), switching models per run, and `WISP_*` env vars |
| **[CLI Reference](docs/CLI_REFERENCE.md)** | The 11 `wisp` commands, `--json` rules, and the 9 built-in tools |
| **[LuaJIT & Modular Config Guide](docs/LUA_GUIDE.md)** | Minimal `init.lua`, `lua/*.lua` (`require`), `wisp trust`, `wisp.register_mode` + `wisp.sys.info()`, lifecycle hooks, custom roles/tools/harnesses, and Host SDK |
| **[Universal IDE Protocol](docs/IDE_PROTOCOL.md)** | NDJSON over Unix Domain Socket contract (`SocketIdeBridge`) for connecting any external editor |
| **[System Architecture](docs/ARCHITECTURE.md)** | Five-crate layout, adaptive hardware governor, `hyper` HTTP/1.1 + UDS client, KV prefix pinning, and IPC invariants |
| **[Benchmarks & SLOs](docs/BENCHMARKS.md)** | Target latency/RSS SLOs, recorded per-turn telemetry fields, and offline verification methodology |
| **[Example Config](docs/init.lua.example)** | Minimal starter [init.lua.example](docs/init.lua.example) template |

---

## 1. Prerequisites & Installation

### Requirements
- **Rust toolchain** (`>= 1.89`, Edition `2024`) to build `wisp`
- **Inference backend** running locally (Unix socket / TCP) or on a Tailscale machine:
  - [`llama.cpp` (`llama-server`)](https://github.com/ggml-org/llama.cpp) *(recommended for KV slot pinning, speculative decoding, and `wisp server` management)*, or
  - [Ollama](https://ollama.com/), or
  - Any OpenAI-compatible server launched via `backend.exec` in Lua
- **Optional:**
  - Nothing extra for Lua: LuaJIT is built into `wisp` (in-process via `mlua`) for modular Lua configuration, custom `sysinfo` modes, hooks, tools, and harnesses
  - `lua-language-server` (`lua_ls`) for IDE autocompletion and type checking via generated `.luarc.json` and `lua/wisp_meta.lua`
  - [`wisp.nvim`](../wisp.nvim) for Neovim (`>= 0.12.7`) docked sidebar, floating diff review, and zero-duplicate `vim.lsp` bridge over `--ide-socket`

### Build & Install from Source

```bash
git clone https://github.com/ST3ALT4/wisp.git
cd wisp

# Install the unified `wisp` CLI/daemon binary into ~/.cargo/bin
cargo install --path crates/wisp-cli --locked

# Or build in release mode inside target/release/wisp
cargo build --release --workspace
```

---

## 2. Five-Minute Quick Start

### Step 1 — Initialize Config (`init.lua`)

```bash
wisp config init            # Interactive setup wizard in TTY (or --defaults for non-interactive)
```

This writes `init.lua` under `$XDG_CONFIG_HOME/wisp/`: your settings, only what differs from wisp's defaults (where models live, which one is `main`). It also writes two default plugins you own and can edit or delete: `plugin/profiles.lua` (the machine modes `daily_driver`, `max`, `eco`) and `plugin/ui.lua` (the stats footer after `wisp run`), plus `.luarc.json` and `lua/wisp_meta.lua` for editor completion (wisp keeps those two current after upgrades). Everything else (like llama-server flags) is built in. Add hooks and tools as more files under `~/.config/wisp/plugin/` (subfolders too, like nvim).

*(In non-TTY environments, `wisp` creates the default bundle automatically if missing; running bare `wisp` in an interactive TTY launches first-run setup.)*

Verify all active paths or inspect resolved settings at any time:

```bash
wisp config path
wisp config show
```

### Step 2 — Check Hardware & Model Discovery

Run `doctor` to inspect detected CPU P-cores/E-cores, live `MemAvailable`, backend reachability, discovered models, and the computed `AdaptiveProfile`:

```bash
wisp doctor --no-daemon
```

> **Tip:** `wisp` adapts output automatically to terminal width (`COLUMNS` or TTY size), switches tables to compact cards on narrow splits (`< 72` cols), and colors only interactive terminals (off for pipes, `--json`, `TERM=dumb`, or `NO_COLOR=1`).

### Step 3 — Connect Your Model Backend

#### Option A: Local GGUF (wisp manages `llama-server`)
Config has three layers: `backends` (where), `models` (what), `roles` (who does what). In `~/.config/wisp/init.lua`:

```lua
wisp.setup({
  backends = { laptop = { kind = "llama_cpp" } },
  models = { small = { file = "~/models/qwen2.5-coder-3b-q4_k_m.gguf" } },
  roles = { main = "small" },
})
```

wisp starts a core-pinned `llama-server` per model on `unix://$XDG_RUNTIME_DIR/wisp-<key>.sock`:

```bash
wisp server cmd      # print the exact launch command
wisp server bench    # measure threads + speculative decoding, print settings to paste
```

#### Option B: Two models: main plus an assistant
The small model runs every step. A bigger one, local or on another machine over Tailscale, is the `assistant`: as a `thinker` it is asked through an `ask_assistant` tool, or automatically when verification keeps failing; as a `worker` (`works_as = "worker"`) main hands it tasks instead:

```lua
wisp.setup({
  backends = {
    laptop = { kind = "llama_cpp" },
    tower  = { kind = "llama_cpp", url = "http://my-workstation.tailnet-abc.ts.net:8080" },
  },
  models = {
    small = { backend = "laptop", file = "~/models/qwen2.5-coder-3b-q4_k_m.gguf" },
    big   = { backend = "tower", name = "qwen2.5-coder-14b" },
  },
  roles = { main = "small", assistant = "big" },
})
```

#### Option C: Ollama / OpenAI-compatible
```lua
wisp.setup({
  backends = { api = { kind = "openai", url = "https://api.openai.com/v1", api_key_env = "OPENAI_API_KEY" } },
  models = { mini = { name = "gpt-4o-mini" } },
  roles = { main = "mini" },
})
```

See the **[Tailscale Setup section](docs/CONFIGURATION.md#remote-inference-over-tailscale)** for firewall and launch tips.

---

## 3. Everyday Workflows

### Quick Single-Turn Q&A (`wisp ask`)
stdout carries **only the answer**, so it pipes cleanly:

```bash
git diff | wisp ask "Write a crisp conventional commit message"
wisp ask "Explain Rust Pin<P> in five lines" > answer.txt
```

### Coding Agent (`wisp run`)
Runs the built-in tool loop (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`) with KV prefix caching, context compaction, and automatic verification:

```bash
wisp run "Fix compiler warning in src/lib.rs"
wisp run --auto-approve --max-steps 4 "Refactor parse_config"
wisp run --harness quick_ask "What does ChildLifecycleManager do?"
```

Roles, routing, role-server lifelines and reasoning effort live in `init.lua`, not in flags. Extra output such as the stats footer comes from `plugin/ui.lua` (see the [Lua guide](docs/LUA_GUIDE.md#cli-output-is-yours-lua-ui)).

### Daemon & Sessions

```bash
wisp status                       # daemon up? which child models are loaded?
wisp status --release             # unload child models now
wisp warm                         # prefill main's prompt cache for this dir (first reply starts fast)
wisp warm --status                # cold / warming / warm, and why it was last cold
wisp daemon reload                # re-read init.lua + lua/*.lua
wisp daemon stop
wisp sessions --limit 10          # recent sessions
wisp sessions show <SESSION_ID>   # one transcript
```

### Use Inside Neovim (`wisp.nvim`)
Neovim integration lives in the standalone [`wisp.nvim`](../wisp.nvim) repository (`https://github.com/ST3ALT4/wisp.nvim`) and connects via `--ide-socket` (`wisp-ide::SocketIdeBridge`) for sidebar chat (`:WispToggle`), floating diff approvals, and zero-duplicate `vim.lsp` queries.

---

## 4. Workspace Structure & Testing

| Crate | Purpose |
| :--- | :--- |
| [`crates/wisp-proto`](crates/wisp-proto) | Pure DTOs, UDS NDJSON RPC protocol frames, telemetry structs, and error codes |
| [`crates/wisp-ide`](crates/wisp-ide) | Editor-agnostic `IdeBridge` trait, `SocketIdeBridge` (UDS NDJSON), `LspQuery` contract, and capability flags |
| [`crates/wisp-lua`](crates/wisp-lua) | Sandboxed in-process LuaJIT runtime (`mlua`, own thread), modular `lua/*.lua` loader, bitmask hooks, and Host SDK bridge |
| [`crates/wisp-config`](crates/wisp-config) | `WispConfig`, backend/role/mode types, parsers, XDG paths, and the embedded Lua init bundle |
| [`crates/wisp-sysprobe`](crates/wisp-sysprobe) | CPU/RAM probing, memory-pressure guard, and the `AdaptiveProfile` governor |
| [`crates/wisp-inference`](crates/wisp-inference) | Providers (llama-server, Ollama, OpenAI-compatible, mock), `hyper` HTTP/1.1 + UDS client, managed server and `ChildLifecycleManager` |
| [`crates/wisp-store`](crates/wisp-store) | Plain-text session store and edit journal |
| [`crates/wisp-tools`](crates/wisp-tools) | 9 dev-env/file tools and context packing (budget, digest, instructions, mentions) |
| [`crates/wisp-core`](crates/wisp-core) | Agent loop, verify pipeline, role registry/routing, Lua bridge, and daemon |
| [`crates/wisp-cli`](crates/wisp-cli) | `wisp` binary entrypoint, sync UDS client, daemon spawner, server manager, and adaptive terminal UI |

Run the offline verification suite anytime (all HTTP/UDS/Lua tests use deterministic mocks and temporary directories):

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Contributor conventions are documented in [AGENTS.md](AGENTS.md).
