# `wisp` Configuration & Tailscale Guide

This guide covers every configuration layer in `wisp`: how minimal `wisp.conf` and modular Lua `init.lua` override one another, how to tune CPU/RAM headroom, how to connect `llama-server` (over Linux Unix sockets, local TCP, or Tailscale) and `Ollama`, and how to configure orchestration, tools, verification, prompts, and sampling.

> Starter templates: see [wisp.conf.example](wisp.conf.example) and [init.lua.example](init.lua.example).

---

## 1. Configuration Layers & Precedence

`wisp` resolves configuration from lowest to highest precedence:

1. **Built-in adaptive defaults** (`WispConfig::baseline()`)
2. **`wisp.conf`** (`$XDG_CONFIG_HOME/wisp/wisp.conf`, or `$WISP_CONF` if set) — minimal bootstrap/daemon settings
3. **`WISP_*` environment variables** (e.g., `WISP_BACKEND`, `WISP_PROFILE`, `WISP_LLAMACPP_URL`)
4. **Global modular Lua config** (`$XDG_CONFIG_HOME/wisp/init.lua` or `$WISP_LUA_INIT`, plus `conf.d/*.lua` and `lua/*.lua` via `require`)
5. **Project-local modular Lua config** (`$PWD/.wisp/init.lua`, `.wisp/conf.d/*.lua`, `.wisp/lua/**/*.lua`, enabled only after `wisp trust <path>`)
6. **CLI flags** passed on individual `wisp ask` / `wisp run` invocations

### Live Reload Without Restarting `wispd`

When you edit `wisp.conf` or any Lua file (`init.lua`, `conf.d/*.lua`, `lua/*.lua`), run:

```bash
wisp reload
```

`DaemonRuntime::reload_lua_and_conf()` reloads `wisp.conf` and Lua scripts, clears cached models and workspace workers, and rebuilds the underlying HTTP/UDS client when `backend`, `ollama_url`, `llamacpp_url`, or `fast_llamacpp_url` changes.

---

## 2. Machine Profiles & Custom Modes

Controlled via `machine_profile` in `wisp.conf`, `WISP_PROFILE`, or `wisp.setup({ machine_profile = ... })`:

| Profile | Intended Workload | Default OS Reserved Cores (`auto`) | Default `MemAvailable` Reserve (`auto`) | Tool/Build `nice` Level |
| :--- | :--- | :--- | :--- | :--- |
| `daily_driver` *(default)* | Coding laptop / workstation running compositor, browser, LSP, IDE | `1` physical core (+ SMT siblings) when host has `>= 6` preferred/physical cores | At least `1536 MiB` (scales up cleanly on larger RAM) | `nice -n 10` |
| `pure_ai` | Dedicated inference server / headless node | `0` cores reserved; opens all preferred cores to compute | `1024 MiB` reserve unlocking larger context & co-residency | `0` (normal priority) |
| `eco` | Battery / cool-and-quiet mode | `2` physical cores on `>= 6`-core hosts (`1` on `>= 4`-core hosts) | Conservative reserve (`2048–6144 MiB`) preventing swap pressure | `nice -n 10` |

You can also customize built-in profiles or define new modes dynamically in Lua using `wisp.register_mode(name, spec_or_fn)` and `wisp.sys.info()` (see [LUA_GUIDE.md](LUA_GUIDE.md#3-custom-modes--minimal-wispsysinfo)).

Key memory/swap settings:
- `os_reserved_cores = auto | 0 | 1 | 2 | ...` — explicit physical cores reserved for OS/UI responsiveness.
- `min_avail_ram_mib = auto | <MiB>` — floor under which the daemon watchdog trims KV slots and reaps waiting child models.
- `max_swap_used_mib = <MiB>` — default `512`; set `0` for strict zero-swap protection.

---

## 3. Backends & Remote Tailscale Setup

### Local `llama-server` (`backend = llama_cpp`)

On Linux, `wisp` defaults `llama.host` to `$XDG_RUNTIME_DIR/wisp-llama.sock` (`unix://...`) and `fast_llama.host` to `$XDG_RUNTIME_DIR/wisp-fast-llama.sock` for minimal IPC overhead. Setting `port` (or `host = 127.0.0.1`) switches to TCP (`http://127.0.0.1:<port>`).

Under `[llama]` in `wisp.conf` or `llama = { ... }` in `init.lua`, configure managed command generation (`wisp server cmd`, `wisp server start`, `wisp server stop`, or `auto_start = true`):

```ini
[llama]
bin = llama-server
model = /models/Qwen3-4B-Q4_K_M.gguf
# Defaults to Unix socket on Linux; uncomment port or host for TCP:
# host = 127.0.0.1
# port = 8080
ctx_size = auto
threads = auto
parallel = 1
flash_attn = true
cache_type_k = q8_0
cache_type_v = q8_0
batch_size = 512
ubatch_size = 256
# auto_start = true
# extra_args = --jinja --spec-type ngram-simple --draft-max 4
```

For custom launchers (`ollama serve`, wrappers, extra env vars), configure `backend_exec` in Lua `init.lua`:

```lua
wisp.setup({
  backend_exec = {
    cmd = "llama-server",
    args = { "-m", "/models/coder.gguf", "--host", "127.0.0.1", "--port", "8080", "--jinja" },
    env = { OMP_NUM_THREADS = "4" },
    health_path = "/health",
    ready_timeout_secs = 20,
    auto_start = true,
  },
})
```

### Local `Ollama` (`backend = ollama`)

```ini
backend = ollama
ollama_url = http://127.0.0.1:11434
```

> **Note:** `wisp` checks whether discovered Ollama models support tool calling via `/api/show` and routes `wisp run` accordingly.

---

### Remote Inference over Tailscale

Because `wisp` uses `hyper` HTTP/1.1 + `unix://` with TLS/HTTP2 compiled out, traffic over Tailscale uses plain `http://` across your WireGuard tailnet rather than `https://`. WireGuard encrypts all node-to-node packets at the kernel/network layer automatically.

#### Setup Steps on the Remote Inference Machine

1. Note your remote node's Tailscale IP (`tailscale ip -4`, e.g. `100.64.0.12`) or MagicDNS hostname (e.g. `desktop.tailnet-abc.ts.net`).
2. Bind `llama-server` or `Ollama` **only** to that Tailscale IP (do **not** bind `0.0.0.0` on untrusted LANs):
   - **`llama-server`:**
     ```bash
     llama-server --host 100.64.0.12 --port 8080 -m /models/your-model.gguf -c 16384 -fa on
     ```
   - **`Ollama`:**
     ```bash
     OLLAMA_HOST=100.64.0.12:11434 ollama serve
     ```

#### Setup on Your Local Machine

In `~/.config/wisp/wisp.conf`:

```ini
backend = llama_cpp
llamacpp_url = http://100.64.0.12:8080
# Optional fast sidecar on the same remote box:
# fast_llamacpp_url = http://100.64.0.12:8081
```

Or via Lua in `~/.config/wisp/init.lua`:

```lua
wisp.setup({
  backend = "llama_cpp", -- or "ollama"
  llamacpp_url = "http://desktop.tailnet-abc.ts.net:8080",
  -- ollama_url = "http://desktop.tailnet-abc.ts.net:11434",
})
```

Verify connectivity, model footprint discovery, and computed token budgets:

```bash
wisp doctor --no-daemon
```

How `LocalHttpClient` handles Tailscale links cleanly:
- Enables `TCP_NODELAY` and `30s` OS TCP keepalive probes to prevent NAT/DERP idle drops during slow prefill or long reasoning generations.
- Keeps a `60s` persistent HTTP/1.1 connection pool (up to `4` idle sockets per host).
- Uses a `5s` connect timeout and `8s` model-discovery timeout to tolerate Tailscale DERP relays cleanly.
- If `https://...` is passed by mistake, `wisp` returns a clear config error reminding you to use `http://` over the Tailscale WireGuard IP or SSH + `unix://`.

---

## 4. Orchestration, Single-Model Mode & Child Lifelines

Configure how `wisp` uses your primary `Think` model alongside an optional smaller `Fast` sidecar (`0.5B–1B`) under `[orchestrator]` in `wisp.conf` or `orchestrator = { ... }` in `init.lua`:

```ini
[orchestrator]
mode = auto                        # auto | single_model | orchestrator
child_lifeline = free_immediately  # free_immediately | idle_ttl | wait_for_user
idle_ttl_secs = 30                 # grace period when child_lifeline = idle_ttl
child_slot = 0                     # KV slot pinned for child requests
spawn_child_server = false         # auto-spawn [fast_llama] process on demand
```

| `child_lifeline` | Behavior After Sidecar Step Completes |
| :--- | :--- |
| `free_immediately` | Erases child KV slot, unloads model (`unload_model`), and kills any `wisp`-managed child server process right away. Best for tighter RAM. |
| `idle_ttl` | Keeps child warm for `idle_ttl_secs` so follow-up steps reuse warm KV/weights, then reaps via the daemon watchdog. |
| `wait_for_user` | Retains child until you run `wisp child release [child_id]` or hit memory pressure. |

Override per run without editing config:

```bash
wisp run --mode single_model "Fix borrow checker error in src/lib.rs"
wisp run --mode orchestrator --child-lifeline idle_ttl --idle-ttl-secs 45 "Audit tests/"
```

---

## 5. Lua-Configured Policy: `tools`, `verify`, `ide`, `prompt`, `sampling` & `[lua]`

`tools`, `verify`, `ide`, `modes`, `backend_exec`, `prompt`, and `sampling` are configured in Lua (`~/.config/wisp/init.lua` or `conf.d/*.lua`), keeping `wisp.conf` minimal:

- **`tools` (Lua):**
  - `max_tools`: maximum tool schemas injected into the model prompt (reduces KV bloat on small models).
  - `enabled` / `disabled`: tool filter across `read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`.
  - `command_timeout_secs`: shell timeout (default `30`).
  - `find_ignore`: directory/file names skipped by `find_files` (default `{ ".git", "target", "node_modules" }`).
  - `git_diff_context`: unified context lines for `git_diff` (default `3`).
- **`verify` (Lua):**
  - `auto_verify = true` runs post-edit checks automatically after `edit_file` / `write_file`.
  - `lsp_diagnostics = true` fetches fresh diagnostics from the connected IDE bridge (`--ide-socket`).
  - `command = "cargo check --quiet"` optionally runs a shell verifier after edits (truncated safely to `8 KiB`).
- **`ide` (Lua):**
  - `adapter = "auto" | "socket" | "none"`
  - `socket = "/path/to/ide.sock"` (optional default; `--ide-socket` overrides per run)
  - `max_diagnostics = 15`
  - `interactive_approval = true` (prompts the IDE via `propose_diff` / `request_approval` when `--auto-approve` is off)
- **`prompt` & `sampling` (Lua):**
  - Configure `prompt.system`, `prompt.append`, `prompt.user_prefix`, `prompt.user_suffix`, `prompt.chat_template_kwargs`, `prompt.stop`, and per-effort `sampling.{off,low,high}`.
- **`[lua]` (`wisp.conf` + `sandbox` in Lua):**
  - `enabled = true`
  - `init = ~/.config/wisp/init.lua`
  - `capabilities = fs_read, ide_rpc, infer` *(comma-separated allowlist from `fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `infer`)*
  - `max_instructions = 250000`, `max_memory_kib = 16384`

See [LUA_GUIDE.md](LUA_GUIDE.md) for the full Lua reference.

---

## 6. Environment Variables

Every runtime setting below overrides `wisp.conf` when set and non-empty:

| Variable | Effect |
| :--- | :--- |
| `WISP_CONF` | Custom path to `wisp.conf` |
| `WISP_BACKEND` | `llama_cpp` \| `ollama` \| `mock` |
| `WISP_PROFILE` | `daily_driver` \| `pure_ai` \| `eco` \| custom Lua mode name |
| `WISP_OS_CORES` | `auto` or physical core count (`0`, `1`, `2`, ...) |
| `WISP_LLAMACPP_URL` | Primary `llama-server` URL (`unix:///...` or `http://...`) |
| `WISP_FAST_LLAMACPP_URL` | Optional `Fast` sidecar `llama-server` URL |
| `WISP_SOCKET` | Override daemon UDS path (`$XDG_RUNTIME_DIR/wisp.sock`) |
| `WISP_SESSIONS_DIR` / `WISP_DB_PATH` | Override plain-text session store directory |
| `WISP_DEFAULT_TIER` | `think` \| `fast` |
| `WISP_FAST_MODEL` / `WISP_THINK_MODEL` | Explicit model name overrides |
| `WISP_THREADS` / `WISP_NUM_CTX` | Override compute threads / context window |
| `WISP_HARNESS_CPUS` | Comma/dash CPU IDs pinned to `wispd` + tools (`6-10` or `6,7,8`) |
| `WISP_SUBAGENT_MODE` | `reserved_core` \| `serialized` |
| `WISP_PRIMARY_SLOT` | Primary KV slot ID (default `0`) |
| `WISP_WARMUP` | `prefix` \| `ping` \| `off` |
| `WISP_MIN_AVAIL_RAM_MIB` / `WISP_MAX_SWAP_MIB` | Memory reserve & swap pressure ceiling |
| `WISP_COMPACT_AT_TOKENS` | Rolling history compaction token trigger |
| `WISP_ORCHESTRATOR_MODE` | `auto` \| `single_model` \| `orchestrator` |
| `WISP_CHILD_LIFELINE` | `free_immediately` \| `idle_ttl` \| `wait_for_user` |
| `WISP_IDE_ADAPTER` / `WISP_IDE_SOCKET` | `auto` \| `socket` \| `none`, explicit IDE socket |
| `WISP_HARNESS` | Default custom Lua harness name or script path |
| `WISP_LUA_INIT` / `WISP_LUA_ENABLED` / `WISP_LUA_CAPS` | Override Lua `init.lua`, toggle runtime, or set capabilities CSV |
| `COLUMNS` | Override terminal column width used by CLI formatting |
| `NO_COLOR` | Disable ANSI colors cleanly when non-empty |
