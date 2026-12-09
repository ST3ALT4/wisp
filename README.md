# `wisp` — CPU-First Extensible Agent Harness

`wisp` is a local-first Rust coding agent harness built for **CPU-bound workstations, daily-driver laptops, and remote Tailscale inference servers**. It dynamically inspects host CPU topology and live free RAM, keeps daemon overhead minimal (`< 25 MiB` idle RSS, `< 10 ms` CLI UDS ping), defaults to Unix Domain Sockets on Linux for `llama-server` IPC, decouples editors behind `wisp-ide` (`--ide-socket`), and exposes an out-of-process sandboxed LuaJIT control plane.

---

## Documentation & Guides

| Guide | What You'll Learn |
| :--- | :--- |
| **[Complete User & Developer Guide](docs/GUIDE.md)** | End-to-end setup, local UDS `llama-server`, `backend_exec`, modular Lua, custom `sysinfo` modes, prompt/sampling tuning, and Neovim usage |
| **[Configuration & Tailscale Guide](docs/CONFIGURATION.md)** | Lua `wisp.setup` layering, machine presets, `llama-server` / `Ollama`, remote Tailscale setup, orchestrator & child lifelines, and `WISP_*` env vars |
| **[CLI Reference](docs/CLI_REFERENCE.md)** | Every `wisp` command (`doctor`, `ping`, `ask`, `run`, `child`, `server`, `sessions`, `reload`), `--color` / `--json` piping rules, and all 9 built-in tools |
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
  - [`llama.cpp` (`llama-server`)](https://github.com/ggml-org/llama.cpp) *(recommended for KV slot pinning, speculative decoding, and `wisp server` / `auto_start` management)*, or
  - [Ollama](https://ollama.com/), or
  - Any OpenAI-compatible server launched via `backend_exec` in Lua
- **Optional:**
  - `luajit` (`/usr/bin/luajit` or `lua` on `$PATH`) for modular Lua configuration, custom `sysinfo` modes, hooks, tools, and harnesses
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

This writes a streamlined, explicit config bundle under `$XDG_CONFIG_HOME/wisp/`:
- `init.lua` (`wisp.setup({...})`)
- `lua/profiles.lua` (explicitly defines and describes `daily_driver`, `pure_ai`, and `eco`)
- `lua/wisp_meta.lua` (LuaLS `---@meta` type definitions)
- `.luarc.json` (LuaLS workspace config for `~/.config/wisp/`)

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

> **Tip:** `wisp` adapts output automatically to terminal width (`COLUMNS` or TTY size), switches tables to compact cards on narrow splits (`< 72` cols), and honors `NO_COLOR=1` and `--color <auto|always|never>`.

### Step 3 — Connect Your Model Backend

#### Option A: Local `llama-server` (Linux Unix Socket Default)
On Linux, `wisp` defaults `backend.url` to `$XDG_RUNTIME_DIR/wisp-llama.sock` (`unix://...`) when `backend.kind = "llama_cpp"`. Set `backend.model` in `~/.config/wisp/init.lua`, and let `wisp` pin `-t`, `-c`, `-fa`, and `taskset` CPU affinity:

```bash
# Inspect the generated launch command
wisp server cmd --model /path/to/model.gguf

# Launch detached llama-server manually (or set `backend.llama.auto_start = true` in init.lua)
wisp server start
```

#### Option B: `Ollama`, OpenAI-Compatible, or Custom Backend Runner (`backend.exec`)
In `~/.config/wisp/init.lua`:

```lua
wisp.setup({
  profile = "daily_driver", -- defined explicitly in lua/profiles.lua
  backend = {
    kind = "openai", -- "llama_cpp" | "ollama" | "openai" | "mock"
    url = "https://api.openai.com/v1",
    model = "gpt-4o-mini",
    api_key_env = "OPENAI_API_KEY",
    -- Or use `exec = { cmd = "...", args = {...}, auto_start = true }` for any local server
  },
})
```

#### Option C: Remote Machine over Tailscale
Expose `llama-server`, `Ollama`, or any OpenAI-compatible server on the remote host's Tailscale interface (`100.x.y.z` or MagicDNS hostname), then point `wisp` to that `http://` or `https://` URL (`wisp` uses HTTP/1.1 `TCP_NODELAY`, `30s` keepalive, `hyper-rustls` for TLS, and `5s`/`8s` timeouts):

```lua
wisp.setup({
  profile = "daily_driver",
  backend = {
    kind = "llama_cpp",
    url = "http://my-workstation.tailnet-abc.ts.net:8080",
  },
})
```

See the **[Tailscale Setup section](docs/CONFIGURATION.md#remote-inference-over-tailscale)** for firewall and launch tips.

---

## 3. Everyday Workflows

### Quick Single-Turn Q&A (`wisp ask`)
Pipe compiler errors or git diffs cleanly; `stdout` emits **only raw model tokens** while route/telemetry metadata stays on `stderr`:

```bash
git diff | wisp ask --tier fast "Write a crisp conventional commit message"
wisp ask "Explain Rust Pin<P> in five lines" > answer.txt
```

### Multi-Turn Coding Agent (`wisp run`)
Runs the built-in tool loop (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`), KV prefix caching (`Slot 0`), rolling context compaction, and automatic verification:

```bash
# Auto mode (single model or fast sidecar triage depending on config + free RAM)
wisp run "Fix compiler warning in src/lib.rs"

# Force single cohesive model with capped step budget
wisp run --mode single-model --max-steps 4 "Refactor parse_config"

# Spawn orchestrator fast sidecar and immediately free its RAM after completion
wisp run --mode orchestrator --child-lifeline free-immediately "Summarize src/daemon/mod.rs"

# Run a custom Lua harness defined in init.lua
wisp run --harness quick_ask "What does ChildLifecycleManager do?"
```

### Manage Daemon, Child Workers & Session Logs

```bash
wisp ping                         # Check daemon latency, RSS, and active model policy
wisp child status                 # List active or waiting orchestrator child models
wisp child release                # Immediately unload/stop waiting child workers
wisp reload                       # Hot-reload modular Lua scripts, config, & HTTP/UDS clients
wisp sessions --limit 10          # Browse plain-text session history
wisp sessions show <SESSION_ID>   # Inspect chronological transcript for one session
```

### Use Inside Neovim (`wisp.nvim`)
Neovim integration lives in the standalone [`wisp.nvim`](../wisp.nvim) repository (`https://github.com/ST3ALT4/wisp.nvim`) and connects via `--ide-socket` (`wisp-ide::SocketIdeBridge`) for sidebar chat (`:WispToggle`), floating diff approvals, and zero-duplicate `vim.lsp` queries.

---

## 4. Workspace Structure & Testing

| Crate | Purpose |
| :--- | :--- |
| [`crates/wisp-proto`](crates/wisp-proto) | Pure DTOs, UDS NDJSON RPC protocol frames, telemetry structs, and error codes |
| [`crates/wisp-ide`](crates/wisp-ide) | Editor-agnostic `IdeBridge` trait, `SocketIdeBridge` (UDS NDJSON), `LspQuery` contract, and capability flags |
| [`crates/wisp-lua`](crates/wisp-lua) | Out-of-process sandboxed `/usr/bin/luajit` worker, modular `lua/*.lua` loader, bitmask hooks, and SDK RPC bridge |
| [`crates/wisp-core`](crates/wisp-core) | `sysprobe`, `AdaptiveProfile`, `hyper` HTTP/1.1 + UDS client, orchestrator, `ChildLifecycleManager`, 9 dev-env/file tools, verify pipeline, plain-text store, and daemon |
| [`crates/wisp-cli`](crates/wisp-cli) | `wisp` binary entrypoint, sync UDS client, daemon spawner, server manager, and adaptive terminal UI |

Run the offline verification suite anytime (all HTTP/UDS/Lua tests use deterministic mocks and temporary directories):

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Contributor conventions are documented in [AGENTS.md](AGENTS.md).
