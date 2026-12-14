# Configuration Reference

Defaults live in wisp itself; Lua only says what differs. Layers, lowest first:

1. **Built-in defaults**, computed from the CPU topology and `/proc/meminfo` (threads, context, llama-server flags) and one fallback machine mode for when Lua defines none.
2. **`WISP_*` environment variables**
3. **Your config** (`$XDG_CONFIG_HOME/wisp/`, default `~/.config/wisp/`)
   - `init.lua`: settings, `wisp.setup({ ... })`. Optional: without it wisp runs on its defaults and tells you when it needs a model.
   - `plugin/**/*.lua`: hooks, tools, roles, modes and harnesses, like nvim's `plugin/`: every file at any depth loads after `init.lua`, named after its file (`plugin/git/router.lua` is `router`). `wisp config init` writes `plugin/profiles.lua` and `plugin/ui.lua`.
   - `lua/*.lua`: modules for `require(...)` (not loaded unless required).
   - `lua/wisp_meta.lua` + `.luarc.json`: editor completion. wisp owns these and rewrites the stubs on `daemon start` and `config show` when an upgrade changed them.
4. **Workspace** (`$PWD/.wisp/init.lua` and `.wisp/plugin/**/*.lua`, each file SHA-256 trust-gated)
5. **CLI Flags** (`--model <key>` on `ask` / `run` picks another `models` entry for one run)

Inspect the resolved configuration and active profile description at any time:

```bash
wisp config show
wisp config show --json
wisp config path
```

`wisp config show` prints your machine (cores, RAM), the budget wisp will use, every model with the roles using it and whether it loads at start, and what each role runs on.

---

## The shape of `wisp.setup`

Four sections, one job each:

| Section | Question it answers |
| :--- | :--- |
| `machine` | What is this machine, and how much of it may wisp use? |
| `backends` | Where do models live? Folders of GGUFs wisp runs, or servers that already run. |
| `models` | How does each model run? ctx, threads, llama.cpp flags. Optional. |
| `roles` | Who does what by default? `main`, an optional `assistant`, any custom roles. |

The smallest useful config, one GGUF in a folder:

```lua
wisp.setup({
  backends = { laptop = { dirs = { "~/models" } } },
})
```

That model becomes `main`. A fuller one:

```lua
wisp.setup({
  machine = { preset = "daily_driver", reserve_cores = 1, max_ram_pct = 65 },

  backends = {
    laptop = { dirs = { "~/models", "/mnt/ssd/gguf" } },             -- wisp runs these
    ollama = { kind = "ollama", url = "http://127.0.0.1:11434" },
    tower  = { kind = "llama_cpp", url = "http://100.64.0.12:8080" }, -- another machine
  },

  models = {
    ["coder-3b"] = { ctx = 16384, threads = 6, llama = { cache_type_k = "q8_0" } },
    ["tower/qwen2.5-coder-14b"] = { ctx = 32768 },
  },

  roles = {
    main    = "coder-3b",
    assistant = { model = "tower/qwen2.5-coder-14b", when = { "ask", "stuck" }, after = "keep" },
    fast    = { model = "ollama/qwen2.5-coder:0.5b", after = "keep_warm", keep_warm_secs = 120 },
    review  = "coder-3b",  -- one model can fill several roles
  },
})
```

---

## `machine`

Either a mode name or a table that starts from a mode and overrides parts of it.

Modes exist only when Lua defines them. `wisp config init` writes `~/.config/wisp/plugin/profiles.lua` with three of them; that file is yours: edit the numbers, delete a `wisp.register_mode` block to remove a mode, or add your own with `wisp.register_mode("<name>", function(sys) ... end)` (here or in `init.lua`). Choosing a mode that is not defined is a config error. With no `machine` set and no mode defined, wisp uses one built-in fallback with the `daily_driver` numbers.

| Mode (in `profiles.lua`) | For |
| :--- | :--- |
| `daily_driver` *(default)* | Desktop or laptop you also work on: keeps a core and some RAM free, models use up to 65% of RAM, tools run at lower priority. |
| `max` | Dedicated inference box: every core, up to 80% of RAM, context floor 16384 on hosts with >10 GiB free, prefill on E-cores too. |
| `eco` | Battery and quiet: keeps up to 2 cores free, 55% of RAM, context capped at 4096. |

| Field | Meaning |
| :--- | :--- |
| `preset` | Mode to start from (any name registered with `wisp.register_mode`) |
| `reserve_cores` | Physical cores kept free for the OS, editor and LSP |
| `keep_free_ram_mib` | RAM always left free |
| `max_ram_pct` | Largest share (10–95 %) of available RAM models may use |
| `max_swap_used_mib` | Swap use above which wisp stops loading more models (default 512) |
| `max_threads`, `max_ctx` | Upper bounds on inference threads and context |

---

## `backends.<name>`: where models live

| Field | Meaning |
| :--- | :--- |
| `dirs` | Folders scanned for `*.gguf` (plus one level of subfolders). wisp runs these models itself. |
| `kind` | `"llama_cpp"` (default), `"ollama"`, `"openai"`, `"mock"` (no aliases; use `"openai"` for vLLM, LM Studio, OpenRouter, …) |
| `url` | `unix://`, `http://`, `https://` of a server that already runs. Omit when wisp runs the models. |
| `api_key_env` / `api_key` | Bearer token (prefer the env var) |
| `headers`, `paths`, `capabilities` | Extra headers; endpoint path overrides; `supports_tools`, `send_llama_fields`, `send_reasoning_effort` |
| `exec` | Generic launcher `{ cmd, args, env, cwd, ready_timeout_secs, auto_start }` for non-llama servers |

### Referring to a model

Anywhere a model is named (in `roles`, as a `models` key, or from Lua):

- **A file from `dirs`** by its lowercased file name without `.gguf`: `"qwen2.5-coder-3b-instruct-q4_k_m"`.
- **A unique part of that name**: `"coder-3b"`. If it matches several files, the error lists them.
- **`"<backend>/<model>"`**: always works. For a server this is the model it serves (`"ollama/qwen2.5-coder:7b"`) and needs no `models` entry.
- **Any key you declared** under `models` with `file` or `name`.

Folder scanning skips vision projectors (`mmproj*`) and keeps only the first part of split GGUFs (`name-00001-of-00003` becomes `name`). Two files with the same name in different folders are an error.

---

## `models.<ref>`: how each model runs

Optional. An entry with only tuning fields (no `file`, `name` or `backend`) tunes the model it refers to. An entry with `file` or `name` declares a model under that key.

| Field | Meaning |
| :--- | :--- |
| `ctx`, `threads`, `threads_batch` | `-c`, `-t` (decode), `-tb` (prefill). Defaults come from the machine and CPU topology. |
| `speculative` | `{ type, draft, max, min, p_min, threads, gpu }`. `type`: `ngram-mod`, `ngram-simple`, `ngram-cache` (no extra RAM) or `draft-simple` (needs `draft`). `gpu` places the draft model: `"auto"` (default; the first device `llama-server --list-devices` reports with room for it, e.g. an integrated GPU on a Vulkan build, else the CPU), `"off"` (CPU), or a device id (`"Vulkan0"`). Main always stays on the pinned CPU cores (`-ngl 0`). If the server fails to start with the draft on a GPU, wisp retries once with it on the CPU. `wisp server bench` tries both and prints the winner. |
| `preload` | Start with the daemon. Default: no. No model loads at boot unless Lua sets `preload = true` on it; otherwise it starts on demand when first used. |
| `placement` | `"main"` (default) or `"side"`: a side model gets a reserved core so it can run next to main |
| `supports_tools` | Model handles tool calls (default `true`) |
| `llama` | `bin`, `host`, `port`, `parallel`, `flash_attn` (default `true`), `cache_type_k/v` (default `"q8_0"`), `batch_size` (512), `ubatch_size` (256), `cache_reuse` (256, `0` = off), `load_mode`, `poll`, `lazy_mode`, `extra_args`. The defaults apply to servers wisp runs; set a field to change it (`flash_attn = false`, `cache_type_k = "f16"`, `cache_reuse = 0`). |
| `backend`, `file`, `name` | Declare a model explicitly (a GGUF outside `dirs`, or a served model under a short key) |

---

## `roles`: who does what

| Role | Fields |
| :--- | :--- |
| `main` | A model reference, or `{ model, reasoning_effort, max_tokens, keep_thinking }`. `reasoning_effort` (`"off"`, `"low"` default, `"high"`) is the thinking level for every main turn, so `"off"` makes a thinking model answer directly. `max_tokens` caps tokens generated per turn, thinking included. `on_route` can still override per turn. `keep_thinking` (default `true`) sends main's thinking back with the later steps of a run; `false` keeps it out of history, which saves context on models that think a lot. Runs every step with all compute threads and KV slot 0. Optional when exactly one model exists. |
| `assistant` | Must be a model on its own server (not main's model or main's llama-server: main keeps that server's KV cache to itself). `model`, `works_as` (`"thinker"`), `when`, `after`, `keep_warm_secs`, `max_calls` (3), `max_steps` (8, worker), `max_tokens` (512), `reasoning` (`"high"`), `context_tokens` (4096) |
| any other | `model`, `after`, `keep_warm_secs`, `system_prompt`, `reasoning_effort`, `max_tokens`, `temperature`, `keep_thinking` (same as `wisp.register_role`) |

**`after`**: what happens to the role's model when it finishes:

| Value | Meaning |
| :--- | :--- |
| `"unload"` | Stop its server and free the RAM (default for custom roles) |
| `"keep_warm"` | Stay loaded for `keep_warm_secs` (default 30), then unload |
| `"keep"` | Stay loaded until `wisp status --release role:<name>` or RAM pressure |

An `assistant` without `after` is loaded when the daemon starts and stays loaded. With `after`, it starts at its first call and follows `after`.

**`works_as`**: where the assistant sits next to `main`:

| Value | Meaning |
| :--- | :--- |
| `"thinker"` | Main asks it for advice (`ask_assistant` tool, and after repeated failed fixes). It answers in text and never edits. Use a bigger model than main. (default) |
| `"worker"` | Main hands it tasks with a `delegate` tool (`{ task, files }`). It does them with the same tools and approvals, up to `max_steps` steps, and reports back; main then verifies the files it changed. Use a smaller, faster model than main. |

```lua
roles = {
  main      = "35b-a3b",                                    -- plans and checks
  assistant = { model = "9b", works_as = "worker", when = { "ask" } },  -- does the legwork
}
```

**`when`** (required): `"ask"` gives `main` the tool; `"stuck"` (thinker only) calls it after 2 failed verifications in a row. There is no default; an assistant without `when` is a config error.

**Switching per task or stage** is Lua, not config: return `{ role = "review" }` from `wisp.on("on_route", fn)` to run a turn on another role's model. See the [Lua guide](LUA_GUIDE.md#routing-and-compaction-are-lua) and [`examples/router.lua`](examples/router.lua).

**How a thinker works:** the small `main` model runs the whole tool loop at full speed. When it calls `ask_assistant`, or verification fails twice in a row, wisp sends the big model a digest of the transcript since its last call, plus the question. The thinker's conversation is append-only and cached (`cache_prompt`), so each call only prefills what is new. The advice comes back as the tool result, or as an `[assistant]` message. Lua can observe or rewrite advice with `wisp.on("on_assistant", ...)`.

### Switching models per run

`main` and `assistant` can run on another model for one run, without editing `init.lua`:

```sh
wisp run --role main=27b --role assistant=9b --assistant worker "..."
```

(`:Wisp model main 27b` in Neovim does the same for its chat.) The model is a `models` key or a unique part of one; `--model <key>` is the same as `--role main=<key>`.

**One model per role is loaded.** When a run asks for another model, the daemon unloads that role's previous model (unless another role still uses it, e.g. a `fast` role with `after = "keep"`) and loads the new one. A swap waits for runs already in progress. A run that names no model uses `init.lua`'s choice, so the next CLI run swaps back.

Programs that talk to a model's server directly (not through wisp, e.g. another machine pointed at `http://nuc:8080`) lose it while it is swapped out.

### Continuing a chat

Every run saves its chat. `wisp run --continue <session_id> "..."` puts the earlier turns before the new prompt; `--compact` first folds them into one summary (your `on_compact` hook writes it if you have one). Neovim does this for you, and compacts after a model switch.

### Context compaction

When the history nears the context limit (about 75% of `num_ctx`, or `agent.compaction_trigger_tokens`), older turns are folded into one summary. The task you gave is carried forward word for word, and the summary is a structured digest built from the tool calls themselves, with no model involved:

```
Files edited (re-read before editing again):
- src/parse.rs (3 hunks)
Files read:
- Cargo.toml
Commands run:
- `cargo test` -> exit 101
Open problems:
- `cargo test` failed (exit 101): error[E0308]: mismatched types
Agent's latest notes:
- The test fails on a type mismatch; next I will fix the return type.
```

Repeated compactions merge into the same lists, and a command that passes later clears its earlier failure. The digest is free and instant, and the same history always gives the same summary.

To also keep the *why* (decisions, the current plan), name a role whose model adds a few lines of notes:

```lua
wisp.setup({
  agent = { compaction_summarizer = "fast", compaction_timeout_secs = 120 },
})
```

The summarizer reads the digest plus the agent's last few messages (about 1-2k tokens, never the raw transcript), and its bullets go under `Notes:`. The file, command and problem lists stay deterministic, so the model cannot invent them. The summarizer role must run on a model with its own server: a role on main's server would replace main's cached prompt, and the next step would re-read the whole conversation, so wisp keeps the digest there and prints a notice once per session. If it fails or takes longer than the timeout, wisp keeps the digest and prints a notice. It is never used for emergency compaction under memory pressure. An `on_compact` Lua hook that returns `{ summary = "..." }` overrides both.

### Rules
- With no `models` and no `roles`, wisp uses a default `llama_cpp` endpoint on `unix://$XDG_RUNTIME_DIR/wisp-llama.sock`.
- wisp runs one `llama-server` per model it manages, on `unix://$XDG_RUNTIME_DIR/wisp-<model>.sock`, pinned to the right cores. Roles that name the same model share it.
- Main's server should keep `parallel = 1`: wisp uses one KV slot for main, and llama-server splits `-c` between slots, so each slot only gets `ctx / parallel` tokens. A server with `parallel` above 1 logs a warning with the per-slot context when wisp starts it.
- Typos fail loudly and say what exists, e.g. `roles.main = "smal": no models.smal (have: big, small)` or ``roles.x.after: unknown `sleep` (use "unload" …)``.

### Older names

These still work, so existing configs keep running:

| Older | Now |
| :--- | :--- |
| `profile = "eco"` | `machine = "eco"` |
| `resources = { os_reserved_cores, min_avail_ram_mib, max_ram_pct, … }` | `machine = { reserve_cores, keep_free_ram_mib, max_ram_pct, … }` |
| `modes = { eco = { max_ctx_cap = … } }` | `machine = { preset = "eco", max_ctx = … }` |
| `lifeline = "free_immediately" / "idle_ttl" / "wait_for_user"` | `after = "unload" / "keep_warm" / "keep"` |
| `idle_ttl_secs` | `keep_warm_secs` |
| assistant `on = { … }` | `when = { … }` |

`machine` cannot be combined with `profile` or `resources`.

Renamed: the `pure_ai` machine mode is now `max` (run `wisp config init` to get `plugin/profiles.lua` if your config predates it). Removed: `roles.advisor` and `wisp.on("on_advice", …)` now fail with a "renamed" error; use `roles.assistant` (`works_as = "thinker"`) and `wisp.on("on_assistant", …)`. Main is only offered `ask_assistant` / `delegate`.

### Supported Backends & Transports
- **`llama_cpp`**: Local or remote `llama-server`. Without `url`, wisp manages one hardware-pinned `llama-server` per model (`wisp server cmd|start|stop|bench [MODEL]`).
- **`ollama`**: Local or remote Ollama (`http://127.0.0.1:11434`).
- **`openai`**: Any OpenAI-compatible server over `http://`, `https://` (TLS via `hyper-rustls`), or `unix://` (vLLM, LM Studio, OpenRouter, LiteLLM, SGLang, llamafile, etc.). Automatically omits `llama-server`-specific payload fields unless `capabilities.send_llama_fields = true`, and adapts `/chat/completions` vs `/v1/chat/completions` when `url` already includes a base path like `/v1`.
- **`mock`**: Deterministic offline mock provider for testing.

---

## `plugins`: turning plugin files on and off

Plugins are Lua files that add behaviour with the same API as `init.lua` (`wisp.on`, `wisp.register_tool`, `wisp.register_role`, `wisp.register_harness`, `wisp.register_mode`). wisp loads, in order:

1. `init.lua`, then the trusted workspace `.wisp/init.lua`
2. every `~/.config/wisp/plugin/**/*.lua`, then every trusted `.wisp/plugin/**/*.lua` (subfolders included, sorted by path)

`wisp config init` writes two of them: `plugin/profiles.lua` (the machine modes) and `plugin/ui.lua` (the stats footer after `wisp run`). They are ordinary files you own; deleting one removes what it defines. `wisp config init` puts back any that are missing, and `--force` overwrites them (and `init.lua`) with this build's versions.

Each one is named after its file. Turn any of them off in `init.lua`:

```lua
wisp.setup({ plugins = { ui = false, router = false } })
```

---

## Environment Variables (`WISP_*`)

Models and backends are defined only in Lua. Environment variables cover machine policy and paths:

| Variable | Description |
| :--- | :--- |
| `WISP_PROFILE` | Machine mode to use; must be defined in Lua (`daily_driver`, `max`, `eco`, …) |
| `WISP_OS_CORES` | Physical cores reserved for the OS/editor (`auto` or a number) |
| `WISP_MIN_AVAIL_RAM_MIB` | Minimum available RAM reserve (MiB, or `auto`) |
| `WISP_MAX_SWAP_MIB` | Swap ceiling before pressure handling (MiB) |
| `WISP_HARNESS_CPUS` | CPU list for `wispd` and tools (e.g. `2,5,7-9`) |
| `WISP_COMPACT_AT_TOKENS` | History compaction trigger |
| `WISP_HARNESS` | Default Lua harness |
| `WISP_LUA_INIT` | Path to `init.lua` |
| `WISP_LUA_CAPS` | Comma-separated Lua sandbox capabilities |
| `WISP_IDE_ADAPTER` / `WISP_IDE_SOCKET` | IDE bridge adapter / socket |
| `WISP_SOCKET` | Daemon Unix socket path |
| `WISP_SESSIONS_DIR` | Session transcript directory |
