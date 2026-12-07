# `wisp` Configuration & Tailscale Guide

This guide covers every configuration layer in `wisp`: how settings override one another, how to tune CPU/RAM headroom, how to connect to `llama-server` / `Ollama` (locally or over Tailscale), and how to configure orchestration, tools, verification, and sandboxing.

> Starter template: see [wisp.conf.example](wisp.conf.example) for a complete, ready-to-copy config file.

---

## 1. Configuration Layers & Precedence

`wisp` resolves configuration from lowest to highest precedence:

1. **Built-in adaptive defaults** (`WispConfig::default()`)
2. **`wisp.conf`** (`$XDG_CONFIG_HOME/wisp/wisp.conf`, or `$WISP_CONF` if set)
3. **`WISP_*` environment variables** (e.g., `WISP_BACKEND`, `WISP_PROFILE`, `WISP_LLAMACPP_URL`)
4. **Global Lua config** (`$XDG_CONFIG_HOME/wisp/init.lua` or `$WISP_LUA_INIT` via `wisp.setup({...})`)
5. **Project-local Lua config** (`$PWD/.wisp/init.lua`, enabled only after `wisp trust .wisp/init.lua`)
6. **CLI flags** passed on individual `wisp ask` / `wisp run` invocations

### Live Reload Without Restarting `wispd`

When you change `wisp.conf` or `~/.config/wisp/init.lua`, run:

```bash
wisp reload
```

`DaemonRuntime::reload_lua_and_conf()` reloads `wisp.conf` and Lua scripts, clears cached models and workspace workers, and automatically rebuilds the underlying HTTP client when `backend`, `ollama_url`, `llamacpp_url`, or `fast_llamacpp_url` changes.

---

## 2. Machine Profiles & OS Headroom

Controlled via `machine_profile` in `wisp.conf`, `WISP_PROFILE`, or `wisp.setup({ machine_profile = ... })`:

| Profile | Intended Workload | Default OS Reserved Cores (`auto`) | Default `MemAvailable` Reserve (`auto`) | Tool/Build `nice` Level |
| :--- | :--- | :--- | :--- | :--- |
| `daily_driver` *(default)* | Coding laptop / workstation running compositor, browser, LSP, Neovim | `1` physical core (+ SMT siblings) when host has `>= 6` preferred/physical cores | At least `1536 MiB` (scales up cleanly on larger RAM) | `nice -n 10` |
| `pure_ai` | Dedicated inference server / headless node | `0` cores reserved; opens all preferred cores to compute | Lower reserve (`512–1024 MiB`) unlocking larger context & co-residency | `0` (normal priority) |
| `eco` | Battery / cool-and-quiet mode | `2` physical cores on `>= 6`-core hosts | Conservative reserve preventing swap pressure | `nice -n 10` |

Key memory/swap settings:
- `os_reserved_cores = auto | 0 | 1 | 2 | ...` — explicit physical cores reserved for OS/UI responsiveness.
- `min_avail_ram_mib = auto | <MiB>` — floor under which the daemon watchdog trims KV slots and reaps waiting child models.
- `max_swap_used_mib = <MiB>` — default `512`; set `0` for strict zero-swap protection.

---

## 3. Backends & Remote Tailscale Setup

### Local `llama-server` (`backend = llama_cpp`)

Default endpoint is `http://127.0.0.1:8080`, or set a Unix Domain Socket if `llama-server` runs locally:

```ini
backend = llama_cpp
llamacpp_url = http://127.0.0.1:8080
# Or Unix socket:
# llamacpp_url = unix:///run/user/1000/llama.sock
```

Under `[llama]`, configure managed command generation (`wisp server-cmd`, `wisp server start`, `wisp server stop`):

```ini
[llama]
bin = llama-server
model = /models/Qwen3-4B-Q4_K_M.gguf
host = 127.0.0.1
port = 8080
ctx_size = auto
threads = auto
parallel = 1
flash_attn = true
cache_type_k = q8_0
cache_type_v = q8_0
batch_size = 512
ubatch_size = 256
# extra_args = --jinja --spec-type ngram-simple --draft-max 4
```

### Local `Ollama` (`backend = ollama`)

```ini
backend = ollama
ollama_url = http://127.0.0.1:11434
```

> **Note:** `wisp` checks whether discovered Ollama models support tool calling via `/api/show` and routes `wisp run` accordingly.

---

### Remote Inference over Tailscale

Because `wisp` uses **Option A (`hyper` HTTP/1.1 + `unix://`, zero TLS bloat)**, traffic over Tailscale should use plain `http://` across your WireGuard tailnet rather than `https://` (`tailscale serve`). WireGuard encrypts all node-to-node packets at the kernel/network layer automatically.

#### Setup Steps on the Remote Inference Machine

1. Note your remote node's Tailscale IP (`tailscale ip -4`, e.g. `100.64.0.12`) or MagicDNS hostname (e.g. `desktop.tailnet-abc.ts.net`).
2. Bind `llama-server` or `Ollama` **only** to that Tailscale IP (do **not** bind `0.0.0.0` on untrusted LANs):
   - **`llama-server`:**
     ```bash
     llama-server --host 100.64.0.12 --port 8080 -m /models/your-model.gguf -c 16384 -fa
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

Configure how `wisp` uses your primary `Think` model alongside an optional smaller `Fast` sidecar (`0.5B–1B`) under `[orchestrator]`:

```ini
[orchestrator]
mode = auto                  # auto | single_model | orchestrator
child_lifeline = free_immediately  # free_immediately | idle_ttl | wait_for_user
idle_ttl_secs = 30           # grace period when child_lifeline = idle_ttl
child_slot = 0               # KV slot pinned for child requests
spawn_child_server = false   # auto-spawn [fast_llama] process on demand
```

| `child_lifeline` | Behavior After Sidecar Step Completes |
| :--- | :--- |
| `free_immediately` | Erases child KV slot, unloads model (`unload_model`), and kills any `wisp`-managed child server process right away. Best for tighter RAM. |
| `idle_ttl` | Keeps child warm for `idle_ttl_secs` so follow-up steps reuse warm KV/weights, then reaps via the daemon watchdog. |
| `wait_for_user` | Retains child until you run `wisp child release [child_id]`, call `:WispChildRelease`, or hit memory pressure. |

Override per run without editing config:

```bash
wisp run --mode single_model "Fix borrow checker error in src/lib.rs"
wisp run --mode orchestrator --child-lifeline idle_ttl --idle-ttl-secs 45 "Audit tests/"
```

---

## 5. Tools, Verification, IDE & Lua Sections

- **`[tools]`:**
  - `max_tools`: maximum tool schemas injected into the model prompt (reduces KV bloat on small models).
  - `enabled` / `disabled`: comma-separated tool filter (`edit_file`, `grep_search`, `read_file`, `run_command`).
  - `command_timeout_secs`: shell timeout (default `30`).
- **`[verify]`:**
  - `auto_verify = true` runs post-edit checks automatically when `edit_file` modifies files.
  - `lsp_diagnostics = true` fetches fresh diagnostics from Neovim (when connected).
  - `command = cargo check --quiet` optionally runs a shell verifier after edits (stderr/stdout output is truncated safely to `8 KiB` before returning to the model).
- **`[ide]`:**
  - `adapter = auto | nvim | none`
  - `socket = /path/to/nvim.sock` (optional override; `$NVIM` is auto-detected)
  - `max_diagnostics = 15`
  - `interactive_approval = true` (prompts Neovim via `on_diff_proposal` / `on_approval` when `--auto-approve` is off)
- **`[lua]`:**
  - `enabled = true`
  - `init = ~/.config/wisp/init.lua`
  - `capabilities = fs_read, ide_rpc, infer` *(comma-separated allowlist from `fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `nvim_rpc`, `infer`)*
  - `max_instructions = 250000`, `max_memory_kib = 16384`

---

## 6. Environment Variables

Every runtime setting below overrides `wisp.conf` when set and non-empty:

| Variable | Effect |
| :--- | :--- |
| `WISP_CONF` | Custom path to `wisp.conf` |
| `WISP_BACKEND` | `llama_cpp` \| `ollama` \| `mock` |
| `WISP_PROFILE` | `daily_driver` \| `pure_ai` \| `eco` |
| `WISP_OS_CORES` | `auto` or physical core count (`0`, `1`, `2`, ...) |
| `WISP_LLAMACPP_URL` | Primary `llama-server` URL (`http://...` or `unix:///...`) |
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
| `WISP_IDE_ADAPTER` / `WISP_IDE_SOCKET` | `auto` \| `nvim` \| `none`, explicit IDE socket |
| `WISP_NVIM_SOCKET` / `NVIM` | Neovim RPC listen socket (`$NVIM` auto-detected inside Neovim) |
| `WISP_HARNESS` | Default custom Lua harness name or script path |
| `WISP_LUA_INIT` / `WISP_LUA_ENABLED` / `WISP_LUA_CAPS` | Override Lua `init.lua`, toggle runtime, or set capabilities CSV |
| `COLUMNS` | Override terminal column width used by CLI formatting |
| `NO_COLOR` | Disable ANSI colors cleanly when non-empty |
