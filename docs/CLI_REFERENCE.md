# `wisp` CLI Reference

`wisp` uses a single binary (`wisp`) with synchronous Unix Domain Socket (UDS) client calls for instant startup, automatically spawning the headless background daemon (`wispd`) on demand unless `--no-daemon` is passed.

---

## Global Options

These flags apply to any subcommand:

- `--json` — Emit structured NDJSON events or JSON objects to `stdout` instead of human-readable formatting (automatically disables ANSI styling).
- `--color <auto|always|never>` — Control ANSI color output (`auto` checks TTY + `NO_COLOR`).
- `-h, --help` — Show command-specific help.
- `-V, --version` — Print binary version.

### Output Streams & Terminal Adaptation

- **Clean `stdout` for pipelines:** During `wisp ask` and `wisp run`, `stdout` receives **only raw generated answer tokens** (or raw NDJSON `AgentEvent` lines with `--json`). Route decisions, tool calls, child events, reasoning deltas, and telemetry footers go strictly to `stderr`.
- **Width-aware layout:** `wisp` reads `COLUMNS` or queries TTY width cleanly via `terminal_size`, clamping table/card layout between `36` and `120` columns (`< 72` cols renders compact stacked cards; `>= 72` cols renders adaptive tables; `TERM=dumb` or non-UTF8 `C`/`POSIX` locales use ASCII borders).

---

## Subcommands

### `wisp doctor [--no-daemon]`
Probe host CPU topology, `MemAvailable`, SIMD flags, inference backend reachability, discovered models, and the computed [`AdaptiveProfile`](../crates/wisp-proto/src/lib.rs).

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
| `--nvim-socket` | `<PATH>` | Override Neovim RPC socket (`$NVIM`) |
| `--ide-socket` | `<PATH>` | Alias overriding `--nvim-socket` |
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

### `wisp config <init [--force] | path>`
Initialize starter `$XDG_CONFIG_HOME/wisp/wisp.conf` and `init.lua` files, or inspect active config/session/socket paths.

```bash
wisp config init
wisp config init --force
wisp config path
```

---

### `wisp server-cmd` & `wisp server <start | stop>`
Print hardware-pinned `taskset` / `-t` / `-c` `llama-server` arguments derived from `[llama]` (or `[fast_llama]` with `--fast`), or launch/stop detached local server processes.

```bash
wisp server-cmd --model /models/qwen3-4b.gguf
wisp server-cmd --fast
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
Hot-reload `wisp.conf`, user `init.lua` hooks/tools/harnesses, clear cached model/worker state, and rebuild `LocalHttpClient` connections if backend or URLs changed.

```bash
wisp reload
```

---

### `wisp sessions [--search <QUERY>] [--limit <N>]`
List or search recorded plain-text sessions stored in `$XDG_DATA_HOME/wisp/sessions/` (`index.tsv` + `<session_id>.log`, default `--limit 20`).

```bash
wisp sessions --search "refactor" --limit 10
```

---

## Built-In Agent Tools

`wisp run` exposes up to `profile.max_tools_exposed` bounded tools cleanly inside the model prefix:

- **`read_file`**: Reads up to 120 lines per call (`path`, optional `start_line`, `end_line`).
- **`edit_file`**: Applies targeted `SEARCH/REPLACE` blocks cleanly via Neovim `on_diff_proposal` (when interactive) or direct verified patch application, rejecting ambiguous matches.
- **`grep_search`**: Bounded workspace substring search (`pattern`, optional `path`, `max_matches`).
- **`run_command`**: Executes shell commands pinned to non-inference `harness_cpus` (and `nice -n 10` on `daily_driver`/`eco`), truncating verbose output head+tail within `8 KiB` so model KV budgets stay bounded.
