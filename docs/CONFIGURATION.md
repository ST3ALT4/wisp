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
| `max_threads`, `max_ctx` | Upper bounds on the threads and context (default 32768) wisp picks for models on this machine; a model's own `threads` / `ctx` win |
| `harness_cpus` | Logical CPUs `wispd` and its tools are pinned to (default: those inference does not use) |

---

## `backends`

Where models live: folders of GGUFs wisp runs itself, or servers that already run.

| Field | Meaning |
| :--- | :--- |
| `dirs` | Folders scanned for `*.gguf` (one level of subfolders too). wisp runs these. |
| `kind` | `"llama_cpp"` (default), `"ollama"`, `"openai"` (vLLM, LM Studio, OpenRouter, …), `"mock"` |
| `url` | `unix://`, `http://` or `https://` of a running server. Omit when wisp runs the models. |
| `remote` | `true` / `false`: whether the server runs on another machine. wisp then does not wait for this machine's cores, sends Ollama no thread count unless the model sets `threads`, and does not size the context by this machine's memory: it uses the model's `ctx`, else what the server reports, else 32768. Default: told by the host in `url`; loopback addresses, `0.0.0.0`, Unix sockets and this machine's host name are local. Set it for an SSH tunnel on `localhost` (`true`) or for this machine's own network address (`false`). |
| `api_key_env` / `api_key` | Bearer token (prefer the env var) |
| `headers`, `paths`, `capabilities` | Extra headers; endpoint path overrides; `send_llama_fields`, `send_reasoning_effort` |
| `exec` | Launcher for servers wisp can't start itself: `{ cmd, args, env, cwd, ready_timeout_secs, auto_start }`. wisp waits for a server to load as long as its model file suggests, 5 minutes at most; a longer `ready_timeout_secs` is used as it is |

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
| `ctx`, `threads`, `threads_batch` | `-c`, `-t` (decode), `-tb` (prefill). Defaults come from the machine: `ctx` is the largest that fits the memory where the model runs, up to `max_ctx`. It stays on a dedicated GPU if 8192 tokens or more fit there. For a cloud model it is what the server reports; if it reports nothing, wisp assumes 32768 and says so. `wisp server bench` measures the best thread counts. |
| `device` | Where it runs: `"auto"` (default), `"cpu"`, or a device id ([GPU](#gpu)) |
| `gpu_layers` | Layers to put on the GPU (default: as many as fit) |
| `speculative` | `{ type, draft, max, min, p_min, threads, device }`. Default: `ngram-mod` on a dedicated GPU, set in `plugin/performance.lua`; `{ type = "none" }` turns it off. `type`: `ngram-mod`, `ngram-simple`, `ngram-cache` (no extra RAM) or `draft-simple` (needs `draft`). `device`: where the draft runs. `"auto"` (default) = where its model runs, `"cpu"`, or a device id. |
| `preload` | Start with the daemon (default: start on first use) |
| `placement` | `"main"` (default) or `"side"`: a side model gets a reserved core so it can run next to main |
| `supports_tools` | Model handles native tool calls (default `true`) |
| `llama` | `bin`, `host`, `port`, `parallel`, `flash_attn` (`true`), `cache_type_k/v` (`"q8_0"`), `batch_size` (512), `ubatch_size` (256), `cache_reuse` (256, `0` = off), `load_mode`, `poll`, `lazy_mode`, `extra_args` |
| `backend`, `file`, `name` | Declare a model explicitly (a GGUF outside `dirs`, or a served model under a short key) |

### GPU

A model wisp runs uses a GPU when your `llama-server` lists one (`llama-server --list-devices`). With `device = "auto"` it goes to the first of these that holds all of it, its context (`ctx`) included, with the memory free at that moment:

1. a dedicated GPU, or all dedicated GPUs together
2. an integrated GPU
3. the CPU

`roles.main` picks first: other models leave room for it even while it is not loaded. Main may also be split between a dedicated GPU and the CPU when at least half of it fits.

If a server does not start on the GPU, wisp starts it on the CPU and says so in the next run. If it hangs while it loads the weights, wisp first tries the GPU again without memory mapping ([`load_mode`](#load_mode)). `wisp doctor` shows where each model runs. The first start on a GPU can take a minute, because the driver compiles its shaders once.

```lua
models = {
  small = { file = "~/models/small.gguf", device = "Vulkan1" },  -- this device
  big   = { file = "~/models/big.gguf", gpu_layers = 20 },       -- 20 layers, the rest on the CPU
  side  = { file = "~/models/side.gguf", device = "cpu" },       -- leave the GPU to the others
}
```

An integrated GPU generates about as fast as the CPU, reads prompts faster, and leaves the CPU free ([measured](BENCHMARKS.md#gpu-offload)). One without fast int8 math is likely slower than the CPU, so wisp uses it only when you name it. When `llama-server` lists no device, it was built without GPU support; on Arch, install `ggml-vulkan` or `ggml-cuda`.

#### Different models on different hardware

Give each model its own device and they can answer at the same time:

```lua
models = {
  coder  = { file = "~/models/coder.gguf", device = "Vulkan1" },   -- dedicated GPU
  review = { file = "~/models/review.gguf", device = "Vulkan0" },  -- integrated GPU
  small  = { file = "~/models/small.gguf", device = "cpu" },       -- CPU
}
roles = { main = "coder", review = "review", quick = "small" }
```

Models that share hardware take turns, and main goes next when it waits; an answer that has started is not interrupted. A model with `gpu_layers`, or one too big for its GPU, uses the GPU and the CPU, so it waits for both. Leave `gpu_layers` unset when the model fits.

A model that fits on a GPU gets one CPU thread, away from the cores that models on the CPU use. Setting `threads` on it overrides that and slows those models down.

#### A draft model on another GPU

A draft model for speculative decoding runs where its model runs. Name a device to put it elsewhere, for example a model on the CPU with an integrated GPU drafting for it:

```lua
models = {
  coder = {
    file = "~/models/coder.gguf",
    device = "cpu",
    speculative = { type = "draft-simple", draft = "~/models/coder-tiny.gguf", device = "Vulkan0" },
  },
}
```

The two count as one model that uses both devices. An `"auto"` model does not take a GPU you named for its draft. If the draft cannot start there, the model runs without it. A draft can also make a model slower, so compare first with `wisp server bench`.

Keep `parallel = 1` on main's server: llama-server splits `ctx` between slots, and wisp uses one slot for main.

`threads_batch` is capped at the CPUs the server is pinned to: more prefill threads than pinned cores only oversubscribes them (measured ~25% slower prefill, see [Benchmarks](BENCHMARKS.md)).

#### `load_mode`

How `llama-server` reads the weights (`--load-mode`). It affects loading and RAM use, not the answers.

| Value | |
|---|---|
| `"auto"` | llama-server's default: `"mmap"` where the device supports it |
| `"mmap"` | Map the file; the system reads parts as they are needed and can drop them again |
| `"none"` | Read the file into memory. Use it when a model hangs while it loads onto the GPU |
| `"mlock"`, `"mmap+mlock"` | Keep the weights in RAM |

Unset, a load onto a GPU that makes no progress is stopped and tried again with `"none"`, then on the CPU. wisp remembers what worked until the daemon stops; set `llama = { load_mode = "none" }` on the model to skip the attempt that hangs. A value you set is never changed.

`load_mode = "mlock"` needs an `RLIMIT_MEMLOCK` at least as large as the GGUF, or llama.cpp loads without locking and the weights stay pageable. wisp warns at server start and in `wisp doctor` when the limit is too low. Raise it for the daemon's service: `LimitMEMLOCK=infinity` on a system unit, and for a systemd **user** unit (such as `wispd.service`) also the user manager's ceiling, e.g. on NixOS `systemd.user.extraConfig = "DefaultLimitMEMLOCK=infinity";` plus `security.pam.loginLimits` for `memlock` if your login sessions need it.

---

## `roles`

`roles` is the default assignment. Switching per task or stage is Lua: return `{ role = "review" }` from an `on_route` hook ([Lua guide](LUA_GUIDE.md#routing)).

| Role | Fields |
| :--- | :--- |
| `main` | A model, or `{ model, reasoning_effort, max_tokens, keep_thinking }`. Runs every step. Optional when only one model exists. `reasoning_effort`: `"off"`, `"low"` (default), `"high"`. `keep_thinking = false` drops thinking from history to save context. |
| `assistant` | A second model main works with. `{ model, works_as, when, after, keep_warm_secs, on_error, max_calls (3), max_steps (the run's limit), max_tokens (512), reasoning_effort ("high"), context_tokens (4096), system_prompt (replaces the built-in brief) }`. Must run on its own server, not main's. |
| any other | `{ model, after, keep_warm_secs, on_error, system_prompt (added after the shared one), system_prompt_at (`"system"` or `"end"`), reasoning_effort, max_tokens, temperature, keep_thinking }` |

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
| `agent` | `max_steps` (no limit), `auto_approve` (`false`; apply edits and run commands without asking), `stop_repeats` (`true`; stop an answer once the model only repeats the same text, and a run once the same tool call gave the same result 8 times), `compaction` (`{ trigger_pct (75), trigger_tokens, keep_recent (4), summarizer, summarizer_on_main (false), system_prompt (replaces the summarizer's), timeout_secs (120) }`), `continue_with` (`"answers"` or `"full"`, see [Speed, cache or context](#speed-cache-or-context)), `default_harness` |
| `tools` | `output` (`{ max_pct (12.5), max_kib (8), read_max_kib (48) }`), `enabled`, `disabled`, `max_tools`, `command_timeout_secs` (30), `find_ignore`, `git_diff_context` (3), `allow_outside_workspace` (`false`), `allow_commands`, `deny_commands`, `keep_env`, `sandbox` (`"auto"`, or `{ mode, network, write, hide }`) |
| `verify` | `auto_verify` (`true`), `lsp_diagnostics` (`true`), `command` (e.g. `"cargo check --quiet"`), `timeout_secs` (30) |
| `prompt` | `system` (replace), `append`, `user_prefix`, `user_suffix`, `chat_template_kwargs`, `stop`, `instruction_files`, `instructions_max_bytes` (32768). To decide per project or model, use the [`on_prefix`](LUA_GUIDE.md#hooks) hook |
| `sampling` | Per reasoning effort: `off`, `low`, `high`, each `{ temperature, top_p, top_k, min_p, presence_penalty, repeat_penalty, max_tokens }` |
| `ide` | `enabled` (`true`), `socket`, `max_diagnostics` (15), `interactive_approval` (`true`: ask about commands in the editor, not the terminal) |
| `lua` | What Lua scripts may use: `capabilities` (default `{ "fs_read", "ide_rpc", "infer" }`), `max_instructions_per_hook` (250000), `max_memory_kib` (16384). The list replaces the default one; [what each allows](LUA_GUIDE.md#sandbox) |

Approval rules (`allow_commands`, `deny_commands`) are described in the [CLI reference](CLI_REFERENCE.md#approvals).

### Command sandbox

On Linux with [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) installed, every command wisp runs in the workspace is sandboxed: `run_command`, the git tools and `verify.command`, approved or not.

- **Writes:** only the workspace and a private `/tmp` that is emptied after each command. Writes to `~/.cache` and `~/.cargo` go to a throwaway layer (bwrap 0.11 or newer; older versions keep them read-only).
- **Git:** commits work, also from a subfolder, a linked worktree or a submodule, whose git folder is outside the workspace. Hooks and config are read-only, and `.git` cannot be replaced. Hooks and settings that could run a program are disabled when a command leaves them in a new or nested repository: they are renamed to `*.disabled-by-wisp`, and wisp tells you. The same goes for files that would send git to another folder (`.git/commondir`, or a `.git` that names no repository in the workspace), and for hooks and settings in a folder that a command makes git use.
- **Reads:** the rest of the system, except credentials and private data such as `~/.ssh`, `~/.aws`, `~/.config/gh`, browser profiles and wisp's own config and sessions.
- **No network,** and no access to D-Bus, Docker, other processes or the wisp daemon.

```lua
wisp.setup({
  tools = {
    sandbox = {                       -- or just `sandbox = "required"`
      mode = "required",                -- "auto" (default), "required" or "off"
      network = true,                   -- e.g. to let commands download dependencies
      write = { "~/.cache/go-build" },  -- keep a build cache between commands
      hide = { "~/work/clients" },      -- more paths no command may read
    },
  },
})
```

With `"auto"`, commands run unsandboxed where `bwrap` does not work; `wisp doctor` and runs with `agent.auto_approve` say so. `"required"` refuses them instead. Ubuntu 24.04 blocks `bwrap` until its AppArmor profile allows user namespaces.

What it does not cover: a command can still change any file in the workspace, including build scripts you run yourself later, and hook scripts or config files in the workspace that your git config already points to (`core.hooksPath`, `include.path`). What a command prints goes to the model, so a cloud backend sees it. File tools do not use the sandbox; they have their own check that paths stay in the workspace. Your Lua code and the model servers are not sandboxed.

### Project instructions

With `prompt.instruction_files = { "AGENTS.md" }` (the starter config sets it), every `ask` and `run` adds to the system prompt `~/.config/wisp/AGENTS.md`, then one matching file per directory from the git root down to the working directory, most specific last. They sit in the cached prompt prefix, so they cost prefill once. The total is capped at `instructions_max_bytes` and a quarter of the context window; a cut file tells the model to `read_file` the rest. A project file that links out of the project is skipped, unless `tools.allow_outside_workspace = true`.

Instruction files come from the repository and can carry prompt injection; review them in untrusted checkouts before using `agent.auto_approve`.

### Context compaction

Near the context limit (`agent.compaction.trigger_pct`, 75%, or a fixed `trigger_tokens`), older turns fold into a deterministic digest built from the tool calls: files edited and read, commands with exit codes, open problems, the agent's latest notes. The task is carried forward word for word. No model is involved, so it is free and repeatable.

`agent.compaction = { summarizer = "fast" }` lets a role add a few lines of notes (decisions, plan) on top. That role must run on its own server; on main's server it would evict main's cached prompt, so wisp keeps the plain digest unless you set `summarizer_on_main = true`. An `on_compact` hook overrides both, and can skip a compaction or change how many messages it keeps.

### Speed, cache or context

These choices trade reading speed, the KV cache and context against each other. The defaults are Lua too: `wisp config init` writes them to `plugin/performance.lua`, which is yours to edit. `init.lua` wins over that file. If it is missing, wisp uses the same values built in, but without speculative decoding. The defaults are listed first.

| Choice | Options |
| :--- | :--- |
| `agent.continue_with` | `"answers"`: a continued chat holds prompts and final answers. Small, but the model reads files again. `"full"`: tool results and thinking too, so the model still has the files it read, but the context fills sooner. The server reuses its cache only if the chat template leaves earlier thinking in place. Qwen3.5's removes it, so there the first continued turn reads the last run's tool results again. |
| `roles.<name>.system_prompt_at` | `"system"`: strongest effect, but a role on main's server reads the whole history again when it takes over. `"end"`: the cached history is reused. |
| `agent.compaction.trigger_pct` | `75` percent of the window. Lower leaves more room for replies, but main reads its history again more often. `trigger_tokens` sets a fixed size instead. |
| `tools.output` | `{ max_pct = 12.5, max_kib = 8, read_max_kib = 48 }`: how much one tool result, or one `read_file`, may add. Bigger results need fewer calls but fill the context sooner. |
| `agent.compaction.keep_recent` | `4`. More keeps more detail; fewer leaves more room until the next compaction, after which main reads the history again. |
| `agent.compaction.summarizer_on_main` | `false`: keep main's cache. `true`: better notes, but main may read its prompt again. |
| `on_server_start`, `on_compact`, `on_memory_pressure` | Decide case by case in a [hook](LUA_GUIDE.md#hooks). |

Per model: `speculative`, `threads_batch` and `llama.cache_reuse` ([`models`](#models)). Per machine mode: `prefill_e_cores`.

---

## `plugins`

Every `plugin/**/*.lua` (and trusted `.wisp/plugin/**/*.lua`) loads after `init.lua`, sorted by path, named after its file. `wisp config init` writes `profiles.lua` (machine modes), `performance.lua` (speed, cache and context) and `ui.lua` (the run footer); they are yours to edit or delete, and `wisp config init --force` restores them. Turn one off by name:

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
| `WISP_LUA_CAPS` | `lua.capabilities`, comma-separated; `init.lua` wins |
| `WISP_IDE_ENABLED` / `WISP_IDE_SOCKET` | Connect to an editor (`true` or `false`) / its socket |
| `WISP_SOCKET` | Daemon socket path |
| `WISP_SESSIONS_DIR` | Session transcript directory |
