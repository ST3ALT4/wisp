# Configuration

Defaults live in wisp; Lua only says what differs. `wisp config show` prints the resolved result (machine, budget, every model and the roles using it), `wisp --json config show` prints every setting, and `wisp config path` lists the files in use.

Layers, lowest first:

1. **Built-in defaults**, computed from the CPU topology and `/proc/meminfo`.
2. **`WISP_*` environment variables** ([below](#environment-variables)).
3. **Your config** in `$XDG_CONFIG_HOME/wisp/` (default `~/.config/wisp/`):
   - `init.lua`: `wisp.setup({ ... })`. Optional; without it wisp runs on defaults and says when it needs a model.
   - `plugin/**/*.lua`: hooks, tools, roles and modes, loaded after `init.lua` ([Lua guide](LUA_GUIDE.md)).
   - `lua/*.lua`: modules for `require(...)`.
4. **Workspace** `.wisp/init.lua` and `.wisp/plugin/**/*.lua`, each allowed only after `wisp trust <file>`.
5. **CLI flags**: `--model`, `--role` for one run.

`wisp.setup` can be called from several files; nested tables merge instead of replacing each other. Unknown keys and typos fail loudly and list what exists. Hover any field in an editor with `lua-language-server` for its docs.

---

## The shape of `wisp.setup`

| Section | Answers |
| :--- | :--- |
| [`machine`](#machine) | How much of this machine may wisp use? |
| [`backends`](#backends) | Where do models live? |
| [`models`](#models) | How does each model run? (optional) |
| [`roles`](#roles) | Who does what? |
| [`agent`, `tools`, `verify`, `prompt`, `sampling`](#agent-tools-and-prompts) | How the agent loop behaves |
| [`plugins`](#plugins) | Which plugin files are on |

A fuller example:

```lua
wisp.setup({
  machine = { preset = "daily_driver", reserve_cores = 1 },
  backends = {
    laptop = { dirs = { "~/models" } },                               -- wisp runs these
    ollama = { kind = "ollama", url = "http://127.0.0.1:11434" },
    tower  = { kind = "llama_cpp", url = "http://100.64.0.12:8080" }, -- another machine
  },
  models = {
    ["coder-3b"] = { ctx = 16384, threads = 6 },
  },
  roles = {
    main      = "coder-3b",
    assistant = { model = "tower/qwen2.5-coder-14b", when = { "ask", "stuck" } },
    fast      = { model = "ollama/qwen2.5-coder:0.5b", after = "keep_warm" },
  },
})
```

---

## `machine`

A mode name, or a table that starts from a mode (`preset`) and overrides parts of it.

Modes exist only when Lua defines them. `wisp config init` writes `plugin/profiles.lua` with three; edit, delete or add to them with `wisp.register_mode` ([Lua guide](LUA_GUIDE.md#machine-modes)). With no mode defined, wisp uses one built-in fallback with the `daily_driver` numbers.

| Mode | For |
| :--- | :--- |
| `daily_driver` *(default)* | A machine you also work on: keeps a core and some RAM free, models use up to 65% of RAM. |
| `max` | A dedicated inference box: every core, up to 80% of RAM, prefill on E-cores too. |
| `eco` | Battery and quiet: keeps up to 2 cores free, 55% of RAM, context capped at 4096. |

| Field | Meaning |
| :--- | :--- |
| `preset` | Mode to start from |
| `reserve_cores` | Physical cores kept free for the OS, editor and LSP |
| `keep_free_ram_mib` | RAM always left free (at least 256) |
| `max_ram_pct` | Largest share (10–95 %) of available RAM models may use |
| `max_swap_used_mib` | Swap use above which wisp stops loading models (default 512) |
| `max_mem_stall_pct` | Memory-stall share (PSI) that counts as pressure (default 10, `0` = off) |
| `idle_unload_secs` | Stop managed model servers after this long without a request (default `0` = never) |
| `max_threads`, `max_ctx` | Upper bounds on the threads and context wisp picks; a model's own `threads` / `ctx` win |
| `harness_cpus` | Logical CPUs `wispd` and its tools are pinned to (default: those inference does not use) |

---

## `backends`

Where models live: folders of GGUFs wisp runs itself, or servers that already run.

| Field | Meaning |
| :--- | :--- |
| `dirs` | Folders scanned for `*.gguf` (one level of subfolders too). wisp runs these. |
| `kind` | `"llama_cpp"` (default), `"ollama"`, `"openai"` (vLLM, LM Studio, OpenRouter, …), `"mock"` |
| `url` | `unix://`, `http://` or `https://` of a running server. Omit when wisp runs the models. |
| `api_key_env` / `api_key` | Bearer token (prefer the env var) |
| `headers`, `paths`, `capabilities` | Extra headers; endpoint path overrides; `supports_tools`, `send_llama_fields`, `send_reasoning_effort` |
| `exec` | Launcher for servers wisp can't start itself: `{ cmd, args, env, cwd, ready_timeout_secs, auto_start }` |

wisp runs one `llama-server` per managed model on `unix://$XDG_RUNTIME_DIR/wisp-<model>.sock`, pinned to the right cores. `wisp server cmd` prints the exact command.

### Referring to a model

Anywhere a model is named (`roles`, `models` keys, `--model`, Lua):

- a file from `dirs` by its lowercased name without `.gguf`: `"qwen2.5-coder-3b-instruct-q4_k_m"`;
- a unique part of that name: `"coder-3b"` (an ambiguous match lists the candidates);
- `"<backend>/<model>"` for a model a server serves: `"ollama/qwen2.5-coder:7b"`;
- any key declared under `models` with `file` or `name`.

Scanning skips vision projectors (`mmproj*`) and keeps only the first part of split GGUFs.

### Remote models over Tailscale

Run `llama-server` on the other machine bound to its Tailscale address, then point a backend at it:

```bash
llama-server --host 100.64.0.12 --port 8080 -m /models/qwen2.5-coder-14b.gguf -c 16384 -fa on
```

```lua
backends = { tower = { kind = "llama_cpp", url = "http://100.64.0.12:8080" } },
roles = { main = "coder-3b", assistant = { model = "tower/qwen2.5-coder-14b", when = { "ask" } } },
```

---

## `models`

Optional. An entry with only tuning fields tunes the model its key refers to; an entry with `file` or `name` declares a new model under that key.

| Field | Meaning |
| :--- | :--- |
| `ctx`, `threads`, `threads_batch` | `-c`, `-t` (decode), `-tb` (prefill). Defaults come from the machine. `wisp server bench` measures the best values. |
| `speculative` | `{ type, draft, max, min, p_min, threads, gpu }`. `type`: `ngram-mod`, `ngram-simple`, `ngram-cache` (no extra RAM) or `draft-simple` (needs `draft`). `gpu`: `"auto"` (default: a device `llama-server --list-devices` reports with room, else CPU), `"off"`, or a device id. Main always stays on the CPU; a failed GPU start retries on the CPU. |
| `preload` | Start with the daemon (default: start on first use) |
| `placement` | `"main"` (default) or `"side"`: a side model gets a reserved core so it can run next to main |
| `supports_tools` | Model handles native tool calls (default `true`) |
| `llama` | `bin`, `host`, `port`, `parallel`, `flash_attn` (`true`), `cache_type_k/v` (`"q8_0"`), `batch_size` (512), `ubatch_size` (256), `cache_reuse` (256, `0` = off), `load_mode`, `poll`, `lazy_mode`, `extra_args` |
| `backend`, `file`, `name` | Declare a model explicitly (a GGUF outside `dirs`, or a served model under a short key) |

Keep `parallel = 1` on main's server: llama-server splits `ctx` between slots, and wisp uses one slot for main.

`threads_batch` is capped at the CPUs the server is pinned to: more prefill threads than pinned cores only oversubscribes them (measured ~25% slower prefill, see [Benchmarks](BENCHMARKS.md)).

`load_mode = "mlock"` needs an `RLIMIT_MEMLOCK` at least as large as the GGUF, or llama.cpp loads without locking and the weights stay pageable. wisp warns at server start and in `wisp doctor` when the limit is too low. Raise it for the daemon's service: `LimitMEMLOCK=infinity` on a system unit, and for a systemd **user** unit (such as `wispd.service`) also the user manager's ceiling, e.g. on NixOS `systemd.user.extraConfig = "DefaultLimitMEMLOCK=infinity";` plus `security.pam.loginLimits` for `memlock` if your login sessions need it.

---

## `roles`

`roles` is the default assignment. Switching per task or stage is Lua: return `{ role = "review" }` from an `on_route` hook ([Lua guide](LUA_GUIDE.md#routing)).

| Role | Fields |
| :--- | :--- |
| `main` | A model, or `{ model, reasoning_effort, max_tokens, keep_thinking }`. Runs every step. Optional when only one model exists. `reasoning_effort`: `"off"`, `"low"` (default), `"high"`. `keep_thinking = false` drops thinking from history to save context. |
| `assistant` | A second model main works with. `{ model, works_as, when, after, keep_warm_secs, on_error, max_calls (3), max_steps (8), max_tokens (512), reasoning ("high"), context_tokens (4096) }`. Must run on its own server, not main's. |
| any other | `{ model, after, keep_warm_secs, on_error, system_prompt (added after the shared one), reasoning_effort, max_tokens, temperature, keep_thinking }` |

**`works_as`** — how the assistant helps:

| Value | Meaning |
| :--- | :--- |
| `"thinker"` (default) | Main asks it for advice through an `ask_assistant` tool. It answers in text and never edits. Use a bigger model than main. |
| `"worker"` | Main hands it tasks through a `delegate` tool. It works with the same tools and approvals for up to `max_steps`, then main verifies its changes. Use a smaller, faster model than main. |

**`when`** (required): `"ask"` gives main the tool; `"stuck"` (thinker only) also calls it after 2 failed verifications in a row.

**`after`** — what happens to a role's model when it finishes:

| Value | Meaning |
| :--- | :--- |
| `"unload"` | Stop its server and free the RAM (default for custom roles) |
| `"keep_warm"` | Stay loaded for `keep_warm_secs` (default 30) |
| `"keep"` | Stay loaded until `wisp status --release` or RAM pressure |

An `assistant` that wisp runs starts at its first call. Without `after` it then stays loaded (set `preload = true` on its model to load it with the daemon). A failed turn frees the role's server whatever `after` says, unless `on_error = "keep"`.

### Switching models for one run

```bash
wisp run --role main=27b --role assistant=9b --assistant worker "..."
```

Only one model per role is loaded: the role's previous model is unloaded (unless another role still uses it) and the new one loaded once in-flight runs finish. The next run without `--role` swaps back to `init.lua`'s choice. `--model <key>` is short for `--role main=<key>`.

---

## Agent, tools and prompts

| Section | Fields |
| :--- | :--- |
| `agent` | `max_steps` (8), `auto_approve` (`false`), `compaction_trigger_tokens`, `compaction_summarizer`, `compaction_timeout_secs` (120), `default_harness` |
| `tools` | `enabled`, `disabled`, `max_tools`, `command_timeout_secs` (30), `find_ignore`, `git_diff_context` (3), `allow_outside_workspace` (`false`), `allow_commands`, `deny_commands`, `keep_env` |
| `verify` | `auto_verify` (`true`), `lsp_diagnostics` (`true`), `command` (e.g. `"cargo check --quiet"`), `timeout_secs` (30) |
| `prompt` | `system` (replace), `append`, `user_prefix`, `user_suffix`, `chat_template_kwargs`, `stop`, `instruction_files`, `instructions_max_bytes` (32768) |
| `sampling` | Per reasoning effort: `off`, `low`, `high`, each `{ temperature, top_p, top_k, min_p, presence_penalty, repeat_penalty, max_tokens }` |
| `ide` | `adapter` (`"auto"`, `"socket"`, `"none"`), `socket`, `max_diagnostics` (15), `interactive_approval` (`true`) |
| `sandbox` | `capabilities` (default `{ "fs_read", "ide_rpc", "infer" }`) |

Approval rules (`allow_commands`, `deny_commands`) are described in the [CLI reference](CLI_REFERENCE.md#approvals).

### Project instructions

With `prompt.instruction_files = { "AGENTS.md" }` (the starter config sets it), every `ask` and `run` adds to the system prompt `~/.config/wisp/AGENTS.md`, then one matching file per directory from the git root down to the working directory, most specific last. They sit in the cached prompt prefix, so they cost prefill once. The total is capped at `instructions_max_bytes` and a quarter of the context window; a cut file tells the model to `read_file` the rest.

Instruction files come from the repository and can carry prompt injection; review them in untrusted checkouts before using `--auto-approve`.

### Context compaction

Near the context limit (about 75%, or `agent.compaction_trigger_tokens`), older turns fold into a deterministic digest built from the tool calls: files edited and read, commands with exit codes, open problems, the agent's latest notes. The task is carried forward word for word. No model is involved, so it is free and repeatable.

`agent.compaction_summarizer = "fast"` lets a role add a few lines of notes (decisions, plan) on top. That role must run on its own server; on main's server it would evict main's cached prompt, so wisp keeps the plain digest. An `on_compact` hook overrides both.

---

## `plugins`

Every `plugin/**/*.lua` (and trusted `.wisp/plugin/**/*.lua`) loads after `init.lua`, sorted by path, named after its file. `wisp config init` writes `profiles.lua` (machine modes) and `ui.lua` (the run footer); they are yours to edit or delete, and `wisp config init --force` restores them. Turn one off by name:

```lua
wisp.setup({ plugins = { ui = false } })
```

---

## Environment variables

Models and backends are Lua-only. Environment variables cover machine policy and paths. A value wisp cannot use is an error, as in `init.lua`:

| Variable | Meaning |
| :--- | :--- |
| `WISP_PROFILE` | Machine mode (must be defined in Lua) |
| `WISP_OS_CORES` | Reserved physical cores (`auto` or a number) |
| `WISP_MIN_AVAIL_RAM_MIB` | RAM always left free (`auto` or MiB) |
| `WISP_MAX_SWAP_MIB` | Swap ceiling (MiB) |
| `WISP_HARNESS_CPUS` | CPU list for the daemon and tools, e.g. `2,5,7-9` |
| `WISP_COMPACT_AT_TOKENS` | Compaction trigger |
| `WISP_HARNESS` | Default Lua harness |
| `WISP_LUA_INIT` | Path to `init.lua` |
| `WISP_LUA_CAPS` | Lua sandbox capabilities, comma-separated |
| `WISP_IDE_ADAPTER` / `WISP_IDE_SOCKET` | IDE bridge adapter / socket |
| `WISP_SOCKET` | Daemon socket path |
| `WISP_SESSIONS_DIR` | Session transcript directory |
