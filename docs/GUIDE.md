# `wisp` Complete User & Developer Guide

This guide walks you through installing `wisp`, connecting `llama-server` (over Linux Unix sockets or remote Tailscale) or `Ollama`, splitting your configuration into modular Lua files, defining custom hardware-aware modes, tuning backend prompts and sampling, and pairing `wisp` with Neovim (`wisp.nvim`).

---

## 1. Prerequisites & Installation

### Requirements
- **Rust toolchain** (`>= 1.89`, Edition `2024`) to build `wisp`
- **Inference backend:**
  - [`llama.cpp` (`llama-server`)](https://github.com/ggml-org/llama.cpp) *(recommended for KV slot pinning, `q8_0` KV cache, speculative decoding, and Unix socket transport)*, or
  - [Ollama](https://ollama.com/), or
  - Any custom OpenAI-compatible HTTP/UDS server launched via `backend.exec`
- **Lua Runtime:**
  - `luajit` (`/usr/bin/luajit` or `lua` on `$PATH`) for Lua configuration (`init.lua`, `lua/*.lua`), hooks, custom modes, custom tools, and custom harnesses
  - [`wisp.nvim`](../../wisp.nvim) for Neovim (`>= 0.12.7`) sidebar UI, floating diff/approval modals, and `vim.lsp` bridge

### Build & Install

```bash
git clone https://github.com/ST3ALT4/wisp.git
cd wisp
cargo install --path crates/wisp-cli --locked
```

Verify the installed binary and check active configuration paths:

```bash
wisp --version
wisp config path
```

---

## 2. First-Run Setup

Initialize `~/.config/wisp/init.lua` in `$XDG_CONFIG_HOME/wisp/`:

```bash
wisp config init            # Interactive terminal setup wizard (pass --defaults for scripted minimal file)
```

In an interactive terminal, running `wisp config init` (or bare `wisp` when no `init.lua` exists yet) walks you through hardware probing, backend choice, machine profile, and model/URL setup before writing a minimal:
- **`~/.config/wisp/init.lua`** — keeps only strictly needed entrypoint settings (`wisp.setup(...)`) plus optional `require(...)` calls into `~/.config/wisp/lua/*.lua`. *Note: In non-TTY / scripted runs, `wisp` seeds minimal defaults automatically if `init.lua` does not exist yet.*

Next, inspect your detected CPU topology, live `MemAvailable`, SIMD capabilities, backend reachability, and computed `AdaptiveProfile`:

```bash
wisp doctor --no-daemon
```

---

## 3. Connecting a Model Backend

### Option A: Local `llama-server` (Linux Unix Socket Default)

On Linux, `wisp` defaults `backend.llama.host` to `$XDG_RUNTIME_DIR/wisp-llama.sock` (or `/tmp/wisp-llama-<user>.sock`) and connects over `unix://...` with no TCP loopback overhead.

Configure your GGUF model in `~/.config/wisp/init.lua`:

```lua
wisp.setup({
  backend = {
    kind = "llama_cpp",
    llama = {
      model = "/models/Qwen3-4B-Q4_K_M.gguf",
      -- Defaults to $XDG_RUNTIME_DIR/wisp-llama.sock on Linux.
      -- Set `port = 8080` (or `host = "127.0.0.1"`) to use TCP instead.
      flash_attn = true,
      cache_type_k = "q8_0",
      cache_type_v = "q8_0",
      auto_start = true, -- wispd spawns & monitors llama-server automatically
    },
  },
})
```

You can also inspect or manually manage the `taskset`-pinned `llama-server` command:

```bash
wisp server cmd            # Print exact taskset-pinned launch command
wisp server start          # Launch detached llama-server
wisp server stop           # Stop managed llama-server
```

### Option B: Custom Backend Launcher (`backend.exec`)

To launch `ollama serve`, a wrapper script, or any custom OpenAI-compatible server with explicit flags and environment variables:

```lua
wisp.setup({
  backend = {
    kind = "llama_cpp",
    url = "http://127.0.0.1:8080",
    paths = { health = "/health" },
    exec = {
      cmd = "llama-server",
      args = { "-m", "/models/coder.gguf", "--host", "127.0.0.1", "--port", "8080", "--jinja" },
      env = { OMP_NUM_THREADS = "4" },
      ready_timeout_secs = 20,
      auto_start = true,
    },
  },
})
```

### Option C: Local `Ollama`

```lua
wisp.setup({
  backend = {
    kind = "ollama",
    url = "http://127.0.0.1:11434",
  },
})
```

### Option D: Remote Inference over Tailscale

Plain `http://` is fine inside Tailscale's WireGuard tunnel (`wisp` also speaks `https://` via `hyper-rustls` for public endpoints). Bind the remote server strictly to its Tailscale IP:

```bash
# On remote inference box:
llama-server --host 100.64.0.12 --port 8080 -m /models/your-model.gguf -c 16384 -fa on
```

```lua
-- On your local laptop (~/.config/wisp/init.lua):
wisp.setup({
  backend = {
    kind = "llama_cpp",
    url = "http://100.64.0.12:8080",
  },
})
```

---

## 4. Modular Lua Configuration

You do not need to keep everything in a single `init.lua`. `wisp-lua` supports modular Lua organization:

```text
~/.config/wisp/
├── init.lua               # Minimal entrypoint (essential wisp.setup + require(...))
└── lua/                   # Optional user modules loaded via require("...")
    ├── modes.lua
    ├── backends.lua
    └── prompts.lua
```

- **Deep-merging `wisp.setup({...})`:** Calling `wisp.setup` across `init.lua` and required `lua/*.lua` modules merges nested tables (`backend`, `fast_backend`, `prompt`, `sampling`, `orchestrator`, `tools`, `verify`, `ide`, `sandbox`, `modes`) instead of clobbering sibling keys.
- **Hot reload:** Edit `init.lua` or any file under `lua/` and run `wisp daemon reload`. `LuaWorker` tracks module mtimes, clears cached custom modules from `package.loaded`, and rebuilds providers if backend URLs changed.
- **Project-local overrides:** Repository configs at `.wisp/init.lua` and `.wisp/lua/*.lua` are blocked by default until you approve their SHA-256 hash:
  ```bash
  wisp trust .wisp/init.lua
  ```

---

## 5. Custom Modes with Live `sysinfo`

Built-in presets are `daily_driver`, `pure_ai`, and `eco`. You can customize them or register new modes in Lua using `wisp.register_mode(name, spec_or_fn)`. When given a function, `wisp` passes a minimal raw numeric snapshot (`wisp.sys.info()`):

- `physical_cores`
- `logical_cpus`
- `total_ram_mib`
- `available_ram_mib`
- `swap_used_mib`
- `load_avg_1m`

```lua
-- ~/.config/wisp/lua/modes.lua
wisp.register_mode("gaming", function(sys)
  local reserve_cores = math.max(2, math.floor(sys.physical_cores / 2))
  local reserve_ram = math.max(4096, math.floor(sys.total_ram_mib * 0.25))
  return {
    os_reserved_cores = reserve_cores,
    min_avail_ram_mib = reserve_ram,
    max_ram_pct = sys.available_ram_mib < 8192 and 45 or 60,
    max_threads = math.max(2, sys.physical_cores - reserve_cores),
    max_ctx_cap = 4096,
    nice_level = 15,
    daemon_worker_threads = 1,
  }
end)

wisp.setup({
  profile = "gaming", -- or set WISP_PROFILE=gaming
})
```

---

## 6. Prompt Formatting & Sampling Tuning

Customize how prompts, template kwargs, stop tokens, and sampling curves are sent to `llama-server` or `Ollama`:

```lua
wisp.setup({
  prompt = {
    -- system = "...", -- replaces default agent system prompt
    append = "Keep SEARCH/REPLACE diffs minimal and preserve existing comments.",
    user_prefix = "",
    user_suffix = "",
    chat_template_kwargs = { enable_thinking = true },
    stop = {},
  },
  sampling = {
    off = { temperature = 0.7, top_p = 0.80, top_k = 20, presence_penalty = 1.5 },
    low = { temperature = 1.0, top_p = 0.95, top_k = 20, presence_penalty = 0.0 },
    high = { temperature = 1.0, top_p = 0.95, top_k = 20, presence_penalty = 0.0, max_tokens = 2048 },
  },
})
```

---

## 7. Everyday Workflows (Terminal & Neovim)

### Terminal Pipelines (`wisp ask`)

`stdout` receives **only the answer**; tool/edit lines and anything your `lua/ui.lua` prints go to `stderr`:

```bash
git diff | wisp ask "Draft a concise commit message"
cargo test 2>&1 | wisp ask "Explain the failing assertion"
```

### Multi-Turn Coding Agent (`wisp run`)

```bash
wisp run "Fix the clippy warning in crates/wisp-core/src/tools/mod.rs"
wisp run --max-steps 6 "Add unit tests for parse_config"
wisp run --auto-approve "Format and verify error paths"
wisp run --harness quick_ask "Summarize README.md"
```

Built-in tools are token-compact and workspace-bounded (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`). You can restrict or tune them in Lua via `wisp.setup({ tools = { max_tools = ..., enabled = ..., disabled = ..., find_ignore = ..., git_diff_context = ... } })`.

### Inspecting Sessions & Daemon Health

```bash
wisp status                       # Daemon up? Which child models are loaded?
wisp status --release             # Unload child models immediately
wisp sessions --limit 15          # List recent sessions
wisp sessions show <SESSION_ID>   # Print chronological plain-text transcript
```

Want a stats footer, routing notes, or child-model events while `wisp run` streams? That output is rendered by Lua; edit `~/.config/wisp/lua/ui.lua` (see [LUA_GUIDE.md](LUA_GUIDE.md#cli-output-is-yours-lua-ui)).

### Pairing with Neovim (`wisp.nvim`)

[`wisp.nvim`](../../wisp.nvim) is a separate Neovim (`>= 0.12.7`) plugin that connects over `wisp-ide`'s Unix Domain Socket NDJSON bridge (`--ide-socket`):
- **Zero duplicate LSP processes:** `lsp_query` (`diagnostics`, `definition`, `references`, `hover`, `symbols`) routes directly through Neovim's attached `vim.lsp` clients.
- **Docked Sidebar & Diff Modals:** Use `:WispToggle`, `:WispRun`, `:WispAsk`, `:WispDoctor`, and review proposed hunks in floating diff previews (`[a]` apply, `[d]` deny).
- **Automatic Buffer Reloads:** Applied edits trigger `:checktime` inside Neovim.

See [IDE_PROTOCOL.md](IDE_PROTOCOL.md) for the exact wire contract and [wisp.nvim README](../../wisp.nvim/README.md) for installation via `vim.pack`.

---

## 8. Troubleshooting

- **`wisp doctor --no-daemon` shows backend unreachable:** Check that `llama-server` / `ollama` is running or set `auto_start = true` with a valid `model` path in `init.lua`. On Linux, check `$XDG_RUNTIME_DIR/wisp-llama.sock` permissions or pass `port = 8080` to use TCP.
- **Lua module changes didn't apply:** Run `wisp daemon reload` (or check `wisp trust <path>` if editing workspace `.wisp/*.lua` files).
- **High RAM / swap pressure:** Switch to `eco` or a custom `wisp.register_mode`, lower `min_avail_ram_mib` / `max_swap_used_mib`, or set `orchestrator.child_lifeline = "free_immediately"`.
- **Neovim diagnostics/LSP issues:** Run `:checkhealth wisp` inside Neovim to verify Neovim `>= 0.12.7`, `wisp` binary resolution, socket binding, and attached LSP clients.
