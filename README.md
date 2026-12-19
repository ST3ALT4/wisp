# wisp

A local coding agent for the hardware you already have. `wisp` probes your CPU and RAM at runtime, runs `llama-server` with settings derived from what it finds, keeps the KV cache warm between turns, and stays out of the way: harness overhead is measured in milliseconds next to seconds of inference ([BENCHMARKS.md](docs/BENCHMARKS.md)).

- **CPU-first, GPU-optional.** Threads, context and core placement come from the detected machine, never hardcoded. A GPU, if `llama-server` sees one, can host a speculative draft model.
- **Configured and extended in Lua.** `~/.config/wisp/init.lua` holds settings; plugins add hooks, tools, roles and whole agent loops.
- **Safe by default.** Edits and shell commands ask first, every write can be undone, and transcripts are plain text.
- **Editor-agnostic.** [`wisp.nvim`](https://github.com/ST3ALT4/wisp.nvim) is the Neovim front end; any editor can speak the [IDE protocol](docs/IDE_PROTOCOL.md).

## Install

Needs Rust `>= 1.89` and an inference backend: [`llama-server`](https://github.com/ggml-org/llama.cpp) (recommended; wisp can run it for you), [Ollama](https://ollama.com/), or any OpenAI-compatible server. LuaJIT is built in.

```bash
git clone https://github.com/ST3ALT4/wisp.git
cd wisp
cargo install --path crates/wisp-cli --locked
```

## Quick start

```bash
wisp config init     # interactive setup; writes ~/.config/wisp/init.lua
wisp doctor          # hardware, backend and model check
```

The smallest config is a folder of GGUFs; wisp starts a CPU-pinned `llama-server` for the model it needs:

```lua
-- ~/.config/wisp/init.lua
wisp.setup({
  backends = { laptop = { dirs = { "~/models" } } },
})
```

Servers that already run (Ollama, another machine over Tailscale, an API) and two-model setups are in [CONFIGURATION.md](docs/CONFIGURATION.md).

## Use

```bash
git diff | wisp ask "Write a commit message"   # one-shot; stdout is only the answer
wisp run "Fix the clippy warning in src/lib.rs" # agent with tools, asks before edits
wisp chat                                       # continuous conversation in the terminal
wisp undo                                       # revert the last run's edits
wisp server bench                               # measure the best threads for your model
```

## Documentation

| | |
| :--- | :--- |
| [CLI Reference](docs/CLI_REFERENCE.md) | Every command and flag, approvals, built-in tools |
| [Configuration](docs/CONFIGURATION.md) | `wisp.setup`: machine, backends, models, roles, prompts, env vars |
| [Lua Guide](docs/LUA_GUIDE.md) | Plugins, hooks, routing, custom tools and harnesses, the sandbox |
| [IDE Protocol](docs/IDE_PROTOCOL.md) | The socket contract editors implement |
| [Architecture](docs/ARCHITECTURE.md) | Crates, hardware governor, KV cache handling, invariants |
| [Benchmarks](docs/BENCHMARKS.md) | Targets, tuning method, measured results |
| [Starter `init.lua`](docs/init.lua.example) | What `wisp config init --defaults` writes |

## Troubleshooting

- **Backend unreachable:** `wisp server cmd` prints the exact launch line; check that the GGUF path exists or the server URL answers. A server wisp starts logs to `~/.local/state/wisp/llama/<model>.log` (replaced per start; `wisp doctor` prints the path), and a failed start quotes its last lines.
- **Lua changes not applied:** `wisp daemon reload`. Project `.wisp/*.lua` files run only after `wisp trust <file>`.
- **Broken `init.lua`:** wisp refuses to start (or run) and names the file and key; it never falls back to built-in defaults. `wisp config show` prints the same error. A failed `wisp daemon reload` keeps the last good config.
- **RAM or swap pressure:** use `machine = "eco"`, or `after = "unload"` on extra roles.

## Development

Contributor rules are in [AGENTS.md](AGENTS.md). The test suite is offline and deterministic:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
