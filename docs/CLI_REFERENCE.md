# `wisp` CLI Reference

`wisp` uses a single binary (`wisp`) with synchronous Unix Domain Socket (UDS) client calls for instant startup, automatically spawning the headless background daemon (`wispd`) on demand unless `--no-daemon` is passed.

---

## Global Options

These flags apply to any subcommand:

- `--json` — Emit structured JSON (`stdout`) across every subcommand instead of human-readable formatting (automatically disables ANSI styling). Streaming commands (`ask`, `run`) emit `AgentEvent` NDJSON lines.
- `--color <auto|always|never>` — Control ANSI color output (`auto` checks TTY + `NO_COLOR`).
- `-h, --help` — Show command-specific help.
- `-V, --version` — Print binary version.

### Output Streams & Terminal Adaptation

- **Clean `stdout` for pipelines:** During `wisp ask` and `wisp run`, `stdout` receives **only raw generated answer tokens** (or raw NDJSON `AgentEvent` lines with `--json`). Route decisions, tool calls, child events, reasoning deltas, and telemetry footers go strictly to `stderr`.
- **Width-aware layout:** `wisp` reads `COLUMNS` or queries TTY width cleanly via `terminal_size`, clamping table/card layout between `36` and `120` columns (`< 72` cols renders compact stacked cards; `>= 72` cols renders adaptive tables; `TERM=dumb` or non-UTF8 `C`/`POSIX` locales use ASCII borders). Every non-streaming command shares uniform section banners, aligned key-value blocks, and `--json` support.

---

## Subcommands

### `wisp doctor [--no-daemon]`
Probe host CPU topology, `MemAvailable`, SIMD flags, inference backend reachability, discovered models, and the computed [`AdaptiveProfile`](../crates/wisp-proto/src/hardware.rs).

```bash
wisp doctor --no-daemon      # Probe directly in-process (ideal for first-time setup)
wisp --json doctor           # Machine-readable DoctorReport JSON
```

---

### `wisp daemon [--detach]`
Start the UDS daemon directly (or detached in the background with `--detach`), pinned to reserved non-inference `harness_cpus`.

```bash
wisp daemon --detach
```

---

### `wisp ping [--no-spawn]`
Measure UDS round-trip latency, resident set size (MiB), uptime, and active adaptive policy. Pass `--no-spawn` to avoid auto-starting `wispd` when checking whether it is already alive.

```bash
wisp ping --no-spawn
```

---

### `wisp ask [PROMPT...] [OPTIONS]`
Stream a single-turn completion, optionally reading piped `stdin` context cleanly up to `256 KiB`.

| Flag | Description |
| :--- | :--- |
| `--tier <fast\|think>` | Select tier (`fast` or `think`; defaults to `default_tier`) |
| `--model <MODEL>` | Override adaptive model selection explicitly |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Execute in-process over an in-memory UDS pair without spawning `wispd` |

Examples:

```bash
git diff | wisp ask --tier fast "Draft a concise commit message"
wisp ask --no-daemon "Explain Rust RwLock vs Mutex in 4 bullets"
```

---

### `wisp run [PROMPT...] [OPTIONS]`
Run the multi-turn agent harness with KV prefix caching, tool calling, verification hooks, and optional IDE integration.

| Flag | Values / Default | Description |
| :--- | :--- | :--- |
| `--tier` | `fast` \| `think` | Force initial tier preference |
| `--model` | `<MODEL>` | Explicit model override (bypasses orchestrator sidecar delegation) |
| `--reasoning` | `off` \| `low` \| `high` | Override dynamic turn reasoning effort |
| `--harness` | `<NAME\|PATH>` | Run a registered Lua harness (`wisp.register_harness`) or standalone `.lua` script |
| `--ide-socket` | `<PATH>` | Connect to an external IDE UDS bridge (`wisp-ide::SocketIdeBridge`) |
| `--mode` | `auto` \| `single-model` \| `orchestrator` | Override orchestration topology |
| `--child-lifeline` | `free-immediately` \| `idle-ttl` \| `wait-for-user` | Override child model/server retention after completion |
| `--idle-ttl-secs` | `30` | Grace period when `--child-lifeline idle-ttl` is selected |
| `--auto-approve` | flag | Automatically apply diff edits and safe shell commands without confirmation |
| `--max-steps` | `<1..24>` | Override configured `max_steps_default` explicitly |
| `--no-stdin` | flag | Ignore piped stdin |
| `--no-daemon` | flag | Execute in-process without spawning `wispd` |

Examples:

```bash
wisp run --auto-approve --max-steps 6 "Fix failing clippy lints in src/lib.rs"
wisp run --mode orchestrator --child-lifeline wait-for-user "Inspect error handling across src/"
wisp run --harness quick_ask "Summarize README.md"
```

---

### `wisp child <status | release [CHILD_ID]>`
Inspect or manually release warm/waiting orchestrator child models and managed child servers inside `wispd`.

```bash
wisp child status                 # Show running/waiting children, PIDs, lifelines, idle secs
wisp child release fast_sidecar   # Release a single named child
wisp child release                # Release all warm/waiting children immediately
```

---

### `wisp config <init [--force] [--defaults] | show | path>`
Run the interactive setup wizard to create `$XDG_CONFIG_HOME/wisp/` (`init.lua`, `lua/profiles.lua`, `lua/wisp_meta.lua`, `.luarc.json`) or write starter defaults non-interactively with `--defaults`, inspect all resolved configuration values and active profile descriptions (`show`), or inspect active config/trust/session/socket paths (`path`).

```bash
wisp config init
wisp config init --defaults
wisp config init --force
wisp config show
wisp config show --json
wisp config path
```

---

### `wisp server <cmd | start | stop>`
Print hardware-pinned `taskset` / `-t` / `-c` `llama-server` commands derived from `backend.llama` (or `fast_backend.llama` with `--fast`) in `init.lua`, or launch/stop detached local server processes. Honors `backend.exec` (or `fast_backend.exec` with `--fast`) configured in Lua when launching the server. Pass `--raw` to `cmd` for a single copy-pasteable shell line without UI headers.

```bash
wisp server cmd --model /models/qwen3-4b.gguf
wisp server cmd --fast --raw
wisp server start
wisp server stop
```

---

### `wisp trust <PATH>`
Compute and record the SHA-256 hash of a workspace `.wisp/*.lua` file into `~/.local/share/wisp/trusted_scripts.tsv`. Untrusted repository scripts are refused by `wisp-lua` until explicitly trusted.

```bash
wisp trust .wisp/init.lua
```

---

### `wisp reload`
Hot-reload user `init.lua` and required `lua/*.lua` config/hooks/tools/harnesses, clear cached model/worker state, and rebuild `LocalHttpClient` connections if backend or URLs changed. Requires an already-running `wispd` instance (connect-only).

```bash
wisp reload
```

---

### `wisp sessions [list [--search <QUERY>] [--limit <N>] | show <SESSION_ID>]`
List or search recorded plain-text sessions directly from `$XDG_DATA_HOME/wisp/sessions/` (`index.tsv` + `<session_id>.log`, default `--limit 20`), or print the chronological transcript for a specific session with `show`.

```bash
wisp sessions --search "refactor" --limit 10
wisp sessions list --search "refactor" --limit 10
wisp sessions show <SESSION_ID>
```

---

## Built-In Agent Tools

`wisp run` exposes up to `profile.max_tools_exposed` bounded tools cleanly inside the model prefix (all filterable/configurable in Lua `wisp.setup({ tools = ... })`):

- **`read_file`**: Reads up to 120 lines per call (`path`, optional `start_line`, `end_line`).
- **`edit_file`**: Applies targeted `SEARCH/REPLACE` blocks via the connected `IdeBridge` (`propose_diff`) or atomic patch application, expanding hunk boundaries to full lines and rejecting ambiguous matches.
- **`write_file`**: Creates a new file or overwrites an existing file atomically (routed through `IdeBridge::propose_diff` when connected).
- **`grep_search`**: Bounded workspace substring search (`pattern`, optional `path`, `max_matches`).
- **`find_files`**: Lists workspace files without spawning shell commands, skipping `tools.find_ignore` directories (default `.git`, `target`, `node_modules`).
- **`lsp_query`**: Routes `diagnostics`, `definition`, `references`, `hover`, and `symbols` through the connected IDE's LSP (`IdeBridge::lsp_query`).
- **`git_status`**: Shows compact `git status --short --branch` output without requiring `run_command` approval.
- **`git_diff`**: Shows bounded unified git diffs (`tools.git_diff_context` lines, unstaged or `--staged`).
- **`run_command`**: Executes shell commands pinned to non-inference `harness_cpus` (and active mode `nice_level`), truncating verbose output head+tail within `8 KiB` so model KV budgets stay bounded.
