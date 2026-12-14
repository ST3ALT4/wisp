# Lua Configuration & Extensibility Guide

`wisp` runs a sandboxed **LuaJIT** runtime in-process (`wisp-lua`, via `mlua` on its own thread; no `luajit` install needed) for configuration, custom workload profiles, lifecycle hooks, custom tools, and custom agent harnesses.

> **Sandbox:** config, hooks, tools and harnesses run without `io`, `debug`, `package`, `ffi`, `dofile`/`loadfile` or `os.execute` (`os.time`, `os.clock`, `os.date`, `os.difftime` and `os.getenv` remain). `require` still loads your `lua/*.lua` modules. Reach files, shells and models through the capability-gated `wisp.*` SDK instead. `print` goes to stderr. The network is reachable only through `wisp.http.get`, and only when `sandbox.capabilities` lists `"net"` (it is not granted by default). Workspace `.wisp/` scripts run from the exact bytes that passed the `wisp trust` check; a `.lua` file added there later is never loaded.

---

## LuaLS (`lua_ls`) IDE Support

Both this repository and `~/.config/wisp/` include full LuaLS type definitions:
- **Repository:** [`.luarc.json`](../.luarc.json) points `workspace.library` at [`crates/wisp-lua/meta`](../crates/wisp-lua/meta/wisp.lua).
- **User Config (`~/.config/wisp/`):** `wisp config init` writes `.luarc.json` and `lua/wisp_meta.lua`; wisp rewrites the stubs on `daemon start` and `config show` whenever an upgrade changed them, so completion always matches the installed binary.

Open `~/.config/wisp/init.lua` or any `plugin/**/*.lua` in an editor with `lua-language-server` for autocompletion, hover docs, and type checking of `wisp.setup({...})`, `wisp.register_mode(...)`, `wisp.on(...)`, and `wisp.sys.info()`.

---

## Config Bundle Layout (`~/.config/wisp/`)

```text
~/.config/wisp/
├── .luarc.json          # LuaLS workspace config (LuaJIT + lua/wisp_meta.lua)
├── init.lua             # Your settings: wisp.setup({...}), only what differs from the defaults
├── plugin/              # Every *.lua here loads after init.lua, subfolders too (hooks, tools, roles, modes)
│   ├── profiles.lua     # Machine modes daily_driver, max, eco (yours: edit or delete)
│   └── ui.lua           # Stats footer after `wisp run` (yours: edit or delete)
└── lua/
    ├── wisp_meta.lua    # LuaLS ---@meta definitions (wisp-owned, kept current)
    └── *.lua            # Optional modules for require(...)
```

`wisp config init` writes `init.lua` and the two default plugins once; after that they are yours, and wisp never rewrites them (`--force` does). The only rule built into Rust is a fallback machine mode for when Lua defines none. See [`docs/init.lua.example`](init.lua.example) for the starter `init.lua`.

---

## Streamlined `wisp.setup({...})` Schema

Unknown keys are rejected (`#[serde(deny_unknown_fields)]`) so typos fail loudly at startup.

```lua
wisp.setup({
  -- machine → where models live → how they run → who does what (full reference: CONFIGURATION.md)
  machine = "daily_driver", -- or { preset = "daily_driver", reserve_cores = 2, max_ram_pct = 65 }

  backends = { laptop = { dirs = { "~/models" } } },  -- every *.gguf here is a model
  models = {
    ["coder-3b"] = { ctx = 16384 },                    -- a file name, or a unique part of one
  },
  roles = {
    main = "coder-3b",                                 -- optional with a single model
    -- assistant = { model = "coder-14b", works_as = "thinker", when = { "ask", "stuck" }, after = "unload" },
  },

  agent = {
    max_steps = 16,
    auto_approve = false,
  },
})
```

---

## Custom Modes (`wisp.register_mode`) & Hardware Introspection

`wisp.sys.info()` exposes a live snapshot (`physical_cores`, `preferred_cores`, `logical_cpus`, `total_ram_mib`, `available_ram_mib`, `swap_used_mib`, `load_avg_1m`) so a `register_mode` function can compute explicit thread/RAM targets:

```lua
local sys = wisp.sys.info()

wisp.register_mode("daily_driver", {
  description = "Balanced workstation profile: reserves desktop cores and caps RAM at 65%.",
  max_ram_pct = 65,
  threads = math.max(1, math.floor(sys.physical_cores * 0.75)),
  concurrency_gate = "conservative",
})
```

Both `wisp.register_mode(name, spec)` and `wisp.setup({ modes = { [name] = spec } })` merge field-by-field into `state.modes`, so `init.lua` can override a single field (such as `max_ram_pct = 70`) without erasing `description` or other fields of the preset.

---

## Hooks, Custom Tools & Harnesses

- `wisp.on(event_name, fn)` — Register lifecycle hooks (`on_session_start`, `on_session_end`, `pre_prompt`, `on_context_pack`, `on_route`, `on_child_start`, `on_child_done`, `pre_tool_call`, `post_edit`, `on_verify`, `on_verify_fail`, `on_approval`, `on_compact`, `on_assistant`, `on_response`). Payloads and return values are documented in `lua/wisp_meta.lua`. `on_approval` runs before an edit or command would be put to you (IDE or terminal) and receives `{ kind = "edit"|"shell", summary, detail }` (`detail` is the diff or the command); return `"allow"` to skip the prompt, `"deny"` or `{ action = "deny", reason = "..." }` to refuse, or `nil` to ask as usual. It is not consulted inside custom harnesses, and `wisp.*` SDK calls are unavailable in it. `on_verify_fail` receives `{ diagnostics, failures, fail_streak }` after a failed verification; return `{ consult = true, question = "..." }` to ask the thinker assistant now, or `{ consult = false }` to skip the built-in "ask after two failures" rule. `on_assistant` receives `{ works_as, trigger, model, question, advice }`; return `{ advice = "..." }` to replace the advice before the main model sees it.
- `wisp.register_role(name, spec)` — Register a custom role (`model` = a `models` key on any backend; `main` and `assistant` are reserved).
- `wisp.register_tool(spec)` — Register custom sandboxed Lua tools.
- `wisp.register_harness(name, { run = fn })` — Replace the whole agent loop. Harnesses use the Host SDK: `wisp.infer`, `wisp.tool(name, args)` (built-in tools, with the same workspace confinement, terminal approvals and `wisp undo` journal as the built-in loop), `wisp.child.*`, `wisp.models.*`, `wisp.verify.run`, `wisp.http.get` (needs the `net` capability), `wisp.config.get`, `wisp.context.*`, `wisp.sys.*`, `wisp.ide.*`, `wisp.notify`. Prefer a hook when you only need to change one step: a harness also replaces verify, compaction, routing and the assistant.

---

## Routing and Compaction Are Lua

wisp has no built-in router. Every turn runs on `main` with `low` reasoning (`high` after two failed repairs) unless a hook says otherwise. To change that default without a hook, set it on the role: `roles = { main = { model = "35b", reasoning_effort = "off", max_tokens = 1024 } }`. Rust supplies the roles and their servers; Lua picks.

- **`on_route`** runs before each turn with `{ prompt, step, repair_attempt, role, model, reasoning_effort, roles, filetype, ... }`. Return any of `{ role, model, reasoning_effort, sampling, lifeline }` (`lifeline` takes the same values as `after`); `role` may be any registered role name (see `ev.roles`).
- **`on_child_start` / `on_child_done`** run around turns whose role has an on-demand server (`child_id = "role:<name>"`). Return `{ cancel = true }` to run on `main` instead, or `{ action = "free" | "idle_ttl" | "wait_for_user" }` afterwards.
- **`on_compact`** receives the messages being folded and wisp's structured deterministic `digest` (files edited and read, commands with exit codes, open problems, the agent's latest notes). Return `{ summary = "..." }` to use your own. For model-written notes you usually don't need a hook: `agent = { compaction_summarizer = "fast" }` adds them on top of the digest (see [Configuration](CONFIGURATION.md#context-compaction)).
- **`on_response`** runs after every model turn of the built-in loop, before its tool calls run, with `{ text, tool_calls, native_tool_calls, role, step }`. Return `{ tool_calls = { { name, arguments, id? }, ... } }` to replace the calls and/or `{ text = "..." }` to replace the reply. Calls you supply for a turn without native ones run in *text mode*: the turn stays plain text in history and the results come back as one user message (`result_template`, default `<tool_response name="{name}">\n{output}\n</tool_response>`), so models without tool support work. [`examples/text_tools.lua`](examples/text_tools.lua) parses `<tool_call>{...}</tool_call>` blocks this way.

```lua
wisp.on("on_route", function(ev)
  if ev.step == 1 and ev.prompt:lower():find("commit message", 1, true) then
    return { role = "fast", reasoning_effort = "off" }
  end
end)
```

`roles` in `wisp.setup` is only the default assignment, so changing who does what per task or per stage is a few lines of `on_route`. Give the other model a role, then pick it:

```lua
wisp.setup({
  roles = {
    main    = "coder-3b",
    planner = { model = "coder-14b", after = "keep_warm", keep_warm_secs = 300 },
    review  = { model = "coder-14b", system_prompt = "Review the change; list concrete problems." },
  },
})

wisp.on("on_route", function(ev)
  if ev.prompt:lower():find("review", 1, true) then return { role = "review" } end  -- per task
  if ev.step <= 2 then return { role = "planner" } end                               -- per stage: plan big, then execute small
end)
```

[`docs/examples/router.lua`](examples/router.lua) is a complete routing policy (install it by copying it to `~/.config/wisp/plugin/`): keyword heuristics and optional GBNF triage through the `fast` role. Effort escalation on repairs and model-written compaction notes (`agent.compaction_summarizer`) are built in, so it only adds what wisp does not already do.

---

## CLI Output Is Yours: Lua UI

The `wisp` CLI prints only the essentials: answer tokens on stdout, and tool/edit lines on stderr. Everything else is opt-in from Lua:

- `wisp.notify(text)` prints one line on the CLI's stderr. It never mixes into piped stdout, unlike `wisp.emit`, which streams answer text.
- `on_session_end` receives `{ session_id, steps, stats = { model, ttft_ms, prompt_tokens, prompt_eval_ms, decode_tokens, decode_ms, decode_tok_s, cache_hit_tokens }, profile = { threads, ctx } }`. `stats` is `nil` if the backend reported none.
- `on_route`, `on_compact`, `on_child_done`, and the other hooks can `notify` too.

`plugin/ui.lua` (written by `wisp config init`) prints a one-line footer:

```lua
wisp.on("on_session_end", function(ev)
  local st = ev.stats
  if not st then return end
  wisp.notify(string.format("%s · %d step%s · ttft %dms · %.1f tok/s",
    st.model, ev.steps, ev.steps == 1 and "" or "s", st.ttft_ms, st.decode_tok_s))
end)
```

To show more, edit `~/.config/wisp/plugin/ui.lua` (it has commented-out examples); for silent runs delete it or set `wisp.setup({ plugins = { ui = false } })`. For machine consumption, use `wisp --json run ...`, which streams every `AgentEvent`.
