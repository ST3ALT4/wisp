# `wisp` CLI Reference

The CLI is deliberately small. Each command prints a short human view; `--json` prints every field. Anything beyond that, such as telemetry footers, routing notes, or child-model chatter, is rendered by your Lua config (see [LUA_GUIDE.md](LUA_GUIDE.md#cli-output-is-yours-lua-ui)). Behaviour such as orchestration mode, reasoning effort, tiers, and child lifelines is set in `init.lua`, not with flags.

```
wisp ask       Ask a one-shot question (pipe context in on stdin)
wisp run       Run the coding agent on a task
wisp status    Show whether the daemon is up and which child models are loaded
wisp doctor    Check hardware, backend, and models
wisp config    Create, show, or locate the config
wisp sessions  List or show past sessions
wisp server    Manage a local llama-server
wisp trust     Allow a project's .wisp/*.lua script to run
wisp daemon    Start, stop, or reload the background daemon
```

The daemon (`wispd`) starts automatically on the first `ask`, `run`, or `doctor`.

---

## Global Options

- `--json`: print JSON instead of the human view. Streaming commands (`ask`, `run`) emit one `AgentEvent` per line.
- `--color <auto|always|never>`: control colors (`auto` honors `NO_COLOR`).
- `-h, --help` / `-V, --version`.

**Streams:** during `ask` and `run`, stdout carries only the answer, so it is safe to pipe. Tool and edit lines, plus anything your Lua prints with `wisp.notify`, go to stderr.

---

## `wisp ask [PROMPT...]`

Single-turn answer. Piped stdin (up to 256 KiB) is added as context.

| Flag | Description |
| :--- | :--- |
| `--model <MODEL>` | Use this model instead of the configured one |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Run in-process without the daemon |

```bash
git diff | wisp ask "Draft a concise commit message"
cargo test 2>&1 | wisp ask "Explain the failing assertion"
```

---

## `wisp run [PROMPT...]`

Multi-step coding agent with tools, KV prefix caching, and verification.

| Flag | Description |
| :--- | :--- |
| `--model <MODEL>` | Use this model instead of the configured one |
| `--harness <NAME\|PATH>` | Run a Lua harness (`wisp.register_harness`) or a standalone `.lua` script |
| `--ide-socket <PATH>` | Connect to an editor bridge ([IDE_PROTOCOL.md](IDE_PROTOCOL.md)) |
| `--auto-approve` | Apply edits and safe commands without asking |
| `--max-steps <1..24>` | Stop after this many agent steps |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Run in-process without the daemon |

```bash
wisp run "Fix the clippy warning in src/lib.rs"
wisp run --auto-approve --max-steps 6 "Add unit tests for parse_config"
wisp run --harness quick_ask "Summarize README.md"
```

Orchestration (`orchestrator.mode`, `orchestrator.child_lifeline`), reasoning, and model tiers are configured in `init.lua`.

---

## `wisp status [--release [CHILD_ID]]`

One line for the daemon (pid, RSS, uptime) plus one line per loaded child model. Never starts the daemon.

```bash
wisp status
wisp status --release              # unload all child models
wisp status --release fast_sidecar # unload one
```

---

## `wisp doctor [--no-daemon]`

Three lines: host (cores, free RAM, profile), backend (URL, reachable), and selected model. `wisp --json doctor` prints the full report (CPU sets, SIMD, every discovered model, the adaptive governor).

---

## `wisp config <init | show | path>`

```bash
wisp config init            # interactive setup in a terminal
wisp config init --defaults # write defaults without prompts (--force to overwrite)
wisp config show            # active profile, backend(s), init.lua path
wisp --json config show     # every resolved setting
wisp config path            # config, Lua, trust, sessions, and socket paths
```

`init` writes `init.lua`, `lua/profiles.lua`, `lua/ui.lua`, `lua/wisp_meta.lua`, and `.luarc.json` under `$XDG_CONFIG_HOME/wisp/`.

---

## `wisp sessions [list [--search Q] [--limit N] | show ID]`

```bash
wisp sessions --search refactor --limit 10
wisp sessions show <SESSION_ID>
```

---

## `wisp server <cmd | start | stop> [--fast]`

Manage a local `llama-server` configured in `backend.llama` (or `fast_backend.llama` with `--fast`); `backend.exec` is honored when launching.

```bash
wisp server cmd --model /models/qwen3-4b.gguf
wisp server cmd --fast --raw   # just the shell line
wisp server start
wisp server stop
```

---

## `wisp trust <PATH>`

Record the SHA-256 of a project `.wisp/*.lua` file so it is allowed to run.

---

## `wisp daemon <start [--detach] | stop | reload>`

```bash
wisp daemon start --detach  # usually unnecessary: ask/run/doctor auto-start it
wisp daemon reload          # re-read init.lua + lua/*.lua, rebuild backends if URLs changed
wisp daemon stop
```

---

## Built-In Agent Tools

`wisp run` exposes up to `profile.max_tools_exposed` of these (filter them with `wisp.setup({ tools = ... })`):

- **`read_file`**: up to 120 lines per call (`path`, optional `start_line`, `end_line`).
- **`edit_file`**: targeted `SEARCH/REPLACE` blocks, via the connected IDE's diff review when available.
- **`write_file`**: create or atomically overwrite a file.
- **`grep_search`**: bounded workspace substring search.
- **`find_files`**: list workspace files, skipping `tools.find_ignore` (default `.git`, `target`, `node_modules`).
- **`lsp_query`**: `diagnostics`, `definition`, `references`, `hover`, `symbols` through the IDE's LSP.
- **`git_status`** / **`git_diff`**: compact, bounded git views.
- **`run_command`**: shell commands pinned to harness CPUs, output truncated head+tail to 8 KiB.
