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
  - Nothing extra for Lua: LuaJIT is built into `wisp` (in-process via `mlua`) for configuration (`init.lua`, `lua/*.lua`), hooks, custom modes, custom tools, and custom harnesses
  - [`wisp.nvim`](../../wisp.nvim) for Neovim (`>= 0.12.7`): editor half of the CLI (native diff review, LSP, statusline, `:WispSend`, inline completion)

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
- **`~/.config/wisp/init.lua`**: only what differs from wisp's built-in defaults (`wisp.setup(...)`). *In non-TTY / scripted runs nothing is written: wisp runs on its defaults and tells you if it needs a model.*

Next, inspect your detected CPU topology, live `MemAvailable`, SIMD capabilities, backend reachability, and computed `AdaptiveProfile`:

```bash
wisp doctor --no-daemon
```

---

## 3. Connecting Models

Model config answers three questions: **`backends`** (where models live), **`models`** (how each runs; optional), and **`roles`** (who does what). See [CONFIGURATION.md](CONFIGURATION.md) for every field.

### Option A: Local GGUFs, wisp manages `llama-server`

```lua
wisp.setup({
  backends = { laptop = { dirs = { "~/models" } } },   -- every *.gguf here is a model; wisp runs it
})
```

With one model in the folder that is all: it becomes `main`. With several, pick one (any unique part of the file name works) and tune it if you like:

```lua
wisp.setup({
  backends = { laptop = { dirs = { "~/models" } } },
  models = { ["qwen3-4b"] = { ctx = 16384 } },
  roles = { main = "qwen3-4b" },
})
```

`wisp config show` lists every model it found, which roles use it, and whether it loads at start. On Linux each managed model listens on `unix://$XDG_RUNTIME_DIR/wisp-<model>.sock` (no TCP overhead) and is pinned to the right cores. Inspect or drive it by model name:

```bash
wisp server cmd                     # the exact taskset-pinned command (roles.main)
wisp server start qwen3-4b-q4_k_m   # launch detached
wisp server stop qwen3-4b-q4_k_m
wisp server bench                   # measure threads + speculative decoding; prints settings to paste
```

### Option B: Two models: a thinker or a worker next to main (Tailscale)

The small model runs every step at full speed. The big one, here on another machine over Tailscale, is the `assistant` as a `thinker`: asked only when needed, through an `ask_assistant` tool, or automatically after repeated verify failures. (Flip it around with `works_as = "worker"`: a big `main` plans and hands tasks to a small, fast assistant through a `delegate` tool.)

```bash
# On the remote box (bind to its Tailscale IP):
llama-server --host 100.64.0.12 --port 8080 -m /models/qwen2.5-coder-14b.gguf -c 16384 -fa on
```

```lua
wisp.setup({
  backends = {
    laptop = { dirs = { "~/models" } },
    tower  = { kind = "llama_cpp", url = "http://100.64.0.12:8080" },
  },
  roles = {
    main = "coder-3b",
    assistant = { model = "tower/qwen2.5-coder-14b", works_as = "thinker", when = { "ask", "stuck" }, max_calls = 3 },
  },
})
```

A local assistant works too: put its GGUF in `~/models` and name it (`model = "coder-14b"`). The two never decode at the same time, so both can use the P-cores. Add `after = "unload"` to start the assistant only when it is called and free its RAM right after (or `"keep_warm"` / `"keep"`). If one of its turns fails, its server is freed whatever `after` says, so the next task starts on a clean server; set `on_error = "keep"` on the role to follow `after` instead. A run that is interrupted or errors out also frees any child server it still held. To try another model without editing the config: `wisp run --role assistant=27b ...` (or `:Wisp model assistant 27b` in Neovim) unloads the old one and loads the new one.

### Option C: Ollama or any OpenAI-compatible server

```lua
wisp.setup({
  backends = {
    ollama = { kind = "ollama", url = "http://127.0.0.1:11434" },
    -- openai = { kind = "openai", url = "https://api.openai.com/v1", api_key_env = "OPENAI_API_KEY" },
  },
  models = { coder = { backend = "ollama", name = "qwen3:8b" } },
  roles = { main = "coder" },
})
```

### Option D: Custom launcher (`backends.<name>.exec`)

For servers wisp doesn't know how to start, give the command:

```lua
wisp.setup({
  backends = {
    vllm = {
      kind = "openai",
      url = "http://127.0.0.1:8000/v1",
      exec = { cmd = "vllm", args = { "serve", "Qwen/Qwen3-8B" }, ready_timeout_secs = 120, auto_start = true },
    },
  },
  models = { coder = { name = "Qwen/Qwen3-8B" } },
  roles = { main = "coder" },
})
```

---

## 4. Modular Lua Configuration

You do not need to keep everything in a single `init.lua`. `wisp-lua` supports modular Lua organization:

```text
~/.config/wisp/
├── init.lua               # Settings: wisp.setup({...})
├── plugin/                # Every *.lua here loads automatically, subfolders too (hooks, tools, roles)
└── lua/                   # Optional user modules loaded via require("...")
    ├── modes.lua
    ├── backends.lua
    └── prompts.lua
```

- **Deep-merging `wisp.setup({...})`:** Calling `wisp.setup` across `init.lua` and required `lua/*.lua` modules merges nested tables (`backends`, `models`, `roles`, `prompt`, `sampling`, `tools`, `verify`, `ide`, `sandbox`, `modes`) instead of clobbering sibling keys.
- **Hot reload:** Edit `init.lua` or any file under `lua/` and run `wisp daemon reload`. `LuaWorker` tracks module mtimes, clears cached custom modules from `package.loaded`, and rebuilds providers if backend URLs changed.
- **Project-local overrides:** Repository configs at `.wisp/init.lua` and `.wisp/lua/*.lua` are blocked by default until you approve their SHA-256 hash:
  ```bash
  wisp trust .wisp/init.lua
  ```

---

## 5. Custom Modes with Live `sysinfo`

The default modes `daily_driver`, `max` and `eco` are defined in `~/.config/wisp/plugin/profiles.lua` (written by `wisp config init`). Edit or delete them there, or register new modes in Lua with `wisp.register_mode(name, spec_or_fn)`. Only modes defined in Lua exist. When given a function, `wisp` passes a minimal raw numeric snapshot (`wisp.sys.info()`):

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
  machine = "gaming", -- or set WISP_PROFILE=gaming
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

### Project Instructions (`AGENTS.md`)

Every `ask` and `run` folds project instruction files into the system prompt, the same convention Codex, Claude Code and others use:

1. `~/.config/wisp/AGENTS.md` (your global rules), then
2. one file per directory from the **git root down to the working directory**, for each name in `prompt.instruction_files` (the starter `init.lua` sets `{ "AGENTS.md" }`; unset means nothing is loaded). Without a git root only the working directory is checked.

Files appear general-to-specific, so rules nearer your working directory come last and win. They sit in the static system prompt, so llama.cpp keeps them in the cached KV prefix instead of re-reading them every turn. The total is capped at `instructions_max_bytes` (default 32 KiB) **and** at a quarter of the model's context window, so a 3B model with a 4K context gets about 3 KiB. The budget goes to the most specific files first; a cut file ends with a note telling the model to `read_file` the rest.

The run prints a muted `instructions AGENTS.md, crates/core/AGENTS.md` line; `--json` emits an `instructions_loaded` event.

```lua
wisp.setup({
  prompt = {
    instruction_files = { "AGENTS.md", ".github/copilot-instructions.md" },
    instructions_max_bytes = 16384,
    -- instruction_files = {},  -- turn project instructions off
  },
})
```

> Instruction files come from the repository. Like any repo content they can carry prompt injection, so review `AGENTS.md` in untrusted checkouts before running with `--auto-approve`.

---

## 7. Everyday Workflows (Terminal & Neovim)

### Terminal Pipelines (`wisp ask`)

`stdout` receives **only the answer**; tool/edit lines and anything Lua prints with `wisp.notify` (e.g. the footer from `plugin/ui.lua`) goes to `stderr`:

```bash
git diff | wisp ask "Draft a concise commit message"
cargo test 2>&1 | wisp ask "Explain the failing assertion"
```

### Multi-Turn Coding Agent (`wisp run`)

```bash
wisp run "Fix the clippy warning in crates/wisp-tools/src/lib.rs"
wisp run --max-steps 6 "Add unit tests for parse_config"
wisp run --auto-approve "Format and verify error paths"
wisp run --harness quick_ask "Summarize README.md"
```

Built-in tools are token-compact and workspace-bounded (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`). File tools refuse paths outside the workspace (absolute paths elsewhere, `..`, or symlinks pointing out) unless you set `tools.allow_outside_workspace = true`. `read_file`, `edit_file`, `write_file`, `grep_search` and `run_command` are always offered; `max_tools` only caps the optional ones. You can restrict or tune them in Lua via `wisp.setup({ tools = { max_tools = ..., enabled = ..., disabled = ..., find_ignore = ..., git_diff_context = ..., allow_outside_workspace = ... } })`. If a server rejects a prompt as larger than its context, wisp shrinks the session to that server's real `n_ctx`, compacts, and retries the turn once.

### Inspecting Sessions & Daemon Health

```bash
wisp status                       # Daemon up? Which child models are loaded?
wisp status --release             # Unload child models immediately
wisp sessions --limit 15          # List recent sessions
wisp sessions show <SESSION_ID>   # Print chronological plain-text transcript
```

Want a stats footer, routing notes, or child-model events while `wisp run` streams? That output is rendered by Lua: `plugin/ui.lua`, which you can edit, delete, or turn off with `plugins = { ui = false }` (see [LUA_GUIDE.md](LUA_GUIDE.md#cli-output-is-yours-lua-ui)).

### Pairing with Neovim (`wisp.nvim`)

wisp stays a CLI; [`wisp.nvim`](../../wisp.nvim) makes Neovim its editor half. Keep Neovim in one tmux pane and run `wisp` in another (or in `:Wisp`, a toggleable terminal):

```bash
wisp run "make the parser accept trailing commas"   # no flags: finds the Neovim open on this project
```

- **Discovery:** Neovim writes `$XDG_RUNTIME_DIR/wisp/ide/<pid>.json`; `wisp run` attaches to the editor whose working directory contains yours (see [IDE_PROTOCOL.md](IDE_PROTOCOL.md#finding-the-editor)).
- **Review in real diffs:** each proposed edit opens a tab with `:diffthis` (current vs proposed). Tweak the right side freely, then `ga` (or `:w`) to accept, `gr` / `q` to reject.
- **Send code:** `:'<,'>WispSend` types `@src/parser.rs:40-72 ` into the wisp prompt (the `:Wisp` terminal, else your tmux pane). `wisp` expands `@path:L-R` into that line range.
- **Status:** `require("wisp").statusline()` shows `wisp ▸ edit_file`, `wisp ▸ assistant (stuck)`, `wisp ✓ 18.2 tok/s`.
- **LSP without duplicates:** `lsp_query` goes through Neovim's attached clients.
- **Inline completion:** ghost text from a small local FIM model declared like any other model and started on demand:
  ```lua
  -- ~/.config/wisp/init.lua
  models = { fim = { backend = "laptop", file = "~/models/qwen2.5-coder-1.5b-q8_0.gguf", ctx = 8192, threads = 4, preload = false } }
  ```
  ```lua
  -- Neovim
  require("wisp").setup({ complete = { model = "fim" } })   -- <Tab> accepts, <S-Tab> accepts one line
  ```

## 8. Troubleshooting

- **`wisp doctor --no-daemon` shows backend unreachable:** Check that `llama-server` / `ollama` is running, or that `models.<key>.file` points to a real GGUF (`wisp server cmd` shows the launch line). On Linux, check `$XDG_RUNTIME_DIR/wisp-<key>.sock` permissions, or set `llama = { port = 8080 }` to use TCP.
- **Lua module changes didn't apply:** Run `wisp daemon reload` (or check `wisp trust <path>` if editing workspace `.wisp/*.lua` files).
- **High RAM / swap pressure:** Switch to `eco` or a custom `wisp.register_mode`, lower `machine.keep_free_ram_mib` / `machine.max_swap_used_mib`, or set `after = "unload"` on roles with on-demand servers.
- **Neovim diagnostics/LSP issues:** Run `:checkhealth wisp` inside Neovim: it checks the `wisp` binary, the socket and lockfile, attached LSP clients, and the completion server.
