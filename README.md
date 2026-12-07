# `wisp` — User & Developer Guide

`wisp` is a local-first Rust coding agent harness built for **CPU-bound workstations, daily-driver laptops, and remote Tailscale inference servers**. It dynamically inspects host CPU topology and live free RAM, keeps daemon overhead minimal (`< 25 MiB` idle RSS, `< 10 ms` CLI UDS ping), integrates deeply with Neovim over Msgpack-RPC, and exposes an out-of-process sandboxed LuaJIT control plane.

---

## Documentation Guides

| Guide | What You'll Learn |
| :--- | :--- |
| **[Configuration & Tailscale Guide](docs/CONFIGURATION.md)** | `wisp.conf`, machine presets (`daily_driver` / `pure_ai` / `eco`), local `llama-server` / `Ollama`, remote Tailscale setup, orchestrator & child lifelines, and `WISP_*` env vars |
| **[CLI Reference](docs/CLI_REFERENCE.md)** | Every `wisp` command (`doctor`, `ping`, `ask`, `run`, `child`, `server`, `sessions`, `reload`), `--color` / `--json` piping rules, built-in tools, and session logs |
| **[LuaJIT & Neovim Guide](docs/LUA_AND_NEOVIM.md)** | `wisp.setup`, sandbox capabilities, `wisp trust`, lifecycle hooks (`on_route`, `pre_tool_call`, `on_child_done`), custom roles/tools/harnesses, Host SDK, and `wisp.nvim` |
| **[System Architecture](docs/ARCHITECTURE.md)** | Six-crate layout, adaptive hardware governor, `hyper`-backed HTTP/1.1 + UDS client, KV prefix pinning, and IPC invariants |
| **[Benchmarks & SLOs](docs/BENCHMARKS.md)** | Target latency/RSS SLOs, recorded per-turn telemetry fields, and offline verification methodology |
| **[Example Config](docs/wisp.conf.example)** | Complete commented `wisp.conf` reference template |

---

## 1. Prerequisites & Installation

### Requirements
- **Rust toolchain** (`>= 1.89`, Edition `2024`) to build `wisp`
- **Inference backend** running locally, over a Unix domain socket, or on a Tailscale machine:
  - [`llama.cpp` (`llama-server`)](https://github.com/ggml-org/llama.cpp) *(recommended for KV slot pinning, speculative decoding, and `wisp server` management)*, or
  - [Ollama](https://ollama.com/)
- **Optional:**
  - `luajit` (`/usr/bin/luajit` or `lua` on `PATH`) for Lua configuration scripts, hooks, custom tools, and harnesses
  - Neovim (`nvim`) for live buffer diagnostics, interactive diff approvals (`on_diff_proposal`), and `:WispRun`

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

### Step 1 — Initialize Config Files

```bash
wisp config init
```

This creates two starter files in `$XDG_CONFIG_HOME/wisp` (typically `~/.config/wisp/`):
- `wisp.conf` — pure-Rust key/value settings parsed in `< 0.1 ms` (no Lua startup overhead needed when unmodified).
- `init.lua` — optional LuaJIT script for hooks, custom roles, tools, and harnesses (`wisp.setup(...)`).

Verify all active paths at any time:

```bash
wisp config path
```

### Step 2 — Check Hardware & Model Discovery

Run `doctor` to inspect detected CPU P-cores/E-cores, live `MemAvailable`, backend reachability, discovered models, and the computed `AdaptiveProfile`:

```bash
wisp doctor --no-daemon
```

> **Tip:** `wisp` adapts its output automatically to your terminal width (`COLUMNS` or TTY size), switches tables to compact cards on narrow splits (`< 72` cols), and honors `NO_COLOR=1` and `--color <auto|always|never>`.

### Step 3 — Connect Your Model Backend

Pick whichever backend matches your setup:

#### Option A: Local `llama-server`
Let `wisp` calculate hardware-pinned `-t`, `-c`, `-fa`, `--mlock`, and `taskset` CPU affinity for your GGUF model:

```bash
# Inspect the generated launch command
wisp server-cmd --model /path/to/model.gguf

# Or configure `model = /path/to/model.gguf` under [llama] in ~/.config/wisp/wisp.conf, then:
wisp server start
```

#### Option B: Local `Ollama`
In `~/.config/wisp/wisp.conf`:

```ini
backend = ollama
ollama_url = http://127.0.0.1:11434
```

#### Option C: Remote Machine over Tailscale
Expose `llama-server` or `Ollama` on the remote host's Tailscale interface (`100.x.y.z` or MagicDNS hostname), then point `wisp` to that `http://` URL (Tailscale WireGuard encrypts traffic at the network layer; `wisp` disables TLS/HTTP2 overhead and enables `TCP_NODELAY` + `30s` TCP keepalive + `5s`/`8s` Tailscale-friendly timeouts):

```ini
backend = llama_cpp
llamacpp_url = http://my-workstation.tailnet-abc.ts.net:8080
```

See the **[Tailscale Setup section](docs/CONFIGURATION.md#remote-inference-over-tailscale)** for remote flags and firewall tips.

---

## 3. Everyday Workflows

### Quick Single-Turn Q&A (`wisp ask`)
Pipe compiler errors or git diffs cleanly; `stdout` emits **only raw model tokens** while route/telemetry metadata stays on `stderr`:

```bash
git diff | wisp ask --tier fast "Write a crisp conventional commit message"
wisp ask "Explain Rust Pin<P> in five lines" > answer.txt
```

### Multi-Turn Coding Agent (`wisp run`)
Runs the built-in tool loop (`read_file`, `edit_file`, `grep_search`, `run_command`), KV prefix caching (`Slot 0`), rolling context compaction, and automatic verification:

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
wisp ping                  # Check daemon latency, RSS, and active model policy
wisp child status          # List active or waiting orchestrator child models
wisp child release         # Immediately unload/stop waiting child workers
wisp reload                # Hot-reload wisp.conf + Lua scripts + HTTP endpoints cleanly
wisp sessions --limit 10   # Browse plain-text session history
```

---

## 4. Workspace Structure & Testing

| Crate | Purpose |
| :--- | :--- |
| [`crates/wisp-proto`](crates/wisp-proto) | Pure DTOs, UDS NDJSON RPC protocol frames, telemetry structs, and error codes |
| [`crates/wisp-ide`](crates/wisp-ide) | Editor-agnostic `IdeBridge` trait and capability flags |
| [`crates/wisp-nvim`](crates/wisp-nvim) | Neovim Msgpack-RPC `IdeBridge` implementation + plugin (`lua/wisp`, `plugin/wisp.lua`) |
| [`crates/wisp-lua`](crates/wisp-lua) | Out-of-process sandboxed `/usr/bin/luajit` worker, bitmask hooks, and SDK RPC bridge |
| [`crates/wisp-core`](crates/wisp-core) | `sysprobe`, `AdaptiveProfile`, `hyper` HTTP/1.1 + UDS client, orchestrator, `ChildLifecycleManager`, tools/verify, plain-text store, and daemon |
| [`crates/wisp-cli`](crates/wisp-cli) | `wisp` binary entrypoint, sync UDS client, daemon spawner, and adaptive terminal UI |

Run the offline verification suite anytime (all HTTP/UDS/Lua tests use deterministic mocks and temporary directories):

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Contributor conventions are documented in [AGENTS.md](AGENTS.md).
