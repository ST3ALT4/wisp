# Lua Guide

Rust provides the mechanisms (providers, KV slots, CPU placement, on-demand servers, the tool loop); Lua decides how to use them. wisp embeds LuaJIT (`mlua`, on its own thread), so nothing extra is installed.

## Files

```text
~/.config/wisp/
├── init.lua           # wisp.setup({...}): settings only
├── plugin/            # every *.lua at any depth loads after init.lua
│   ├── profiles.lua   # machine modes (written by `wisp config init`, yours)
│   ├── performance.lua # speed, KV cache and context policy (written by `wisp config init`, yours)
│   └── ui.lua         # run footer (written by `wisp config init`, yours)
├── lua/               # modules for require("...")
│   └── wisp_meta.lua  # LuaLS type stubs (wisp keeps them current)
└── .luarc.json        # LuaLS workspace config
```

- A plugin is named after its file (`plugin/git/router.lua` is `router`); `plugins = { router = false }` turns it off.
- `init.lua` is optional: a wisp folder with only `plugin/` works too.
- `wisp daemon reload` re-reads everything.
- Project files in `.wisp/` (`init.lua`, `plugin/`, `lua/`) load only after `wisp trust <file>`, and run from the exact bytes that were hashed.
- Open the folder in an editor with `lua-language-server` for completion and hover docs on every `wisp.*` call and config field.

## Style

The API follows a few rules, so you can guess the rest:

- One name per idea, with the unit at the end: `keep_warm_secs`, `max_ram_pct`, `keep_free_ram_mib`.
- A plain string is short for a table: `main = "coder"` is `main = { model = "coder" }`. Both forms merge when several files set the same thing.
- Related options share a table: `tools.sandbox = { mode, network, write, hide }`.
- `wisp.register_*(name, spec)`: the name first, then a table.
- Hooks are named `on_*` and return a table or nothing. A decision is `{ action = "deny", reason = "..." }`.
- A misspelled setting is an error. An old name is an error that tells you the new one.
- A plugin that ships settings uses `wisp.defaults({...})`: the fields of `wisp.setup`, used only where `init.lua` sets nothing.
- `init.lua` holds settings; hooks, tools and modes go in `plugin/`.

## Sandbox

Scripts run without `io`, `debug`, `package`, `ffi`, `dofile`/`loadfile` or `os.execute`; `os.time`, `os.clock`, `os.date`, `os.difftime` and `os.getenv` remain, and `require` loads the modules in your wisp folder and its `lua/` (never from the current directory or `LUA_PATH`). `print` goes to stderr.

Files, shells, models and the network are reached through the `wisp.*` SDK. Scripts may read files, talk to the editor and ask models; the rest you allow in your own `init.lua`, with the full list of what they may use:

```lua
wisp.setup({ lua = { capabilities = { "fs_read", "ide_rpc", "infer", "fs_write", "shell" } } })
```

| Capability | Allows | Default |
|---|---|---|
| `fs_read` | the reading tools of `wisp.tool` | yes |
| `ide_rpc` | `wisp.ide.*` (`propose_diff` also needs `fs_write`) | yes |
| `infer` | `wisp.infer`, `wisp.child`, `wisp.models`, `wisp.llama.erase_slot` | yes |
| `fs_write` | `wisp.tool("edit_file")`, `wisp.tool("write_file")`, `wisp.ide.propose_diff` | no |
| `shell` | `wisp.tool("run_command")`, `wisp.verify.run` | no |
| `net` | `wisp.http.get` | no |

In plan mode (`--plan`) scripts still run, but nothing they call writes a file, and only commands in `tools.allow_commands` run. `wisp.verify.run({ command = ... })` and `wisp.ide.propose_diff` follow the same rules and approvals as the built-in tools.

A refused call names the capability it needs. A project's `.wisp/init.lua` runs with the capabilities of your own config; a list of its own does not change them.

A hook, tool or script that uses too much memory or too many instructions is stopped, and `pcall` cannot catch that. A harness has no instruction limit; it is stopped when its run is cancelled. A failing hook is reported without stopping the agent.

A reload starts from a clean Lua state. When a script fails to load, the previous ones stay active.

---

## Machine modes

`wisp.register_mode(name, spec_or_fn)` defines a mode for `machine = "<name>"`. A function receives the live host from `wisp.sys.info()`: `physical_cores`, `preferred_cores` (P-cores on hybrid CPUs), `logical_cpus`, `total_ram_mib`, `available_ram_mib`, `swap_used_mib`, `load_avg_1m`.

```lua
-- ~/.config/wisp/plugin/gaming.lua
wisp.register_mode("gaming", function(sys)
  local reserve = math.max(2, math.floor(sys.physical_cores / 2))
  return {
    description = "Leave half the cores to a game",
    reserve_cores = reserve,
    keep_free_ram_mib = math.max(4096, math.floor(sys.total_ram_mib / 4)),
    max_ram_pct = 50,
    max_ctx = 4096,
    nice_level = 15,
  }
end)
```

Fields: `description`, `reserve_cores`, `keep_free_ram_mib`, `max_ram_pct`, `max_threads`, `max_ctx`, `min_ctx`, `prefill_e_cores`, `nice_level`, `daemon_worker_threads`, `build_jobs` (parallel jobs for build tools; default: from cores and free RAM). See `plugin/profiles.lua` for the three default modes.

---

## Hooks

`wisp.on(event, fn)` registers a hook. Payloads and return values are typed in `lua/wisp_meta.lua`; the ones that change behaviour:

| Hook | Receives | Return to change behaviour |
| :--- | :--- | :--- |
| `on_route` | `{ prompt, step, repair_attempt, role, model, reasoning_effort, roles, language_id, … }` before each turn | `{ role, model, reasoning_effort, sampling, after, keep_warm_secs }` |
| `on_approval` | `{ kind = "edit"\|"shell", summary, detail }` before you are asked; `detail` is the command, or the diff with every changed line | `{ action = "allow" }`, `{ action = "deny", reason }`, or `nil` to ask |
| `on_tool_call` | `{ id, name, arguments }` before each tool call | `{ action = "deny", reason }`, `{ action = "modify", arguments }`, or `nil` to go on to the approval |
| `on_response` | `{ text, tool_calls, native_tool_calls, role, step }` after each model turn | `{ tool_calls = {...} }` and/or `{ text = "..." }` |
| `on_verify_fail` | `{ diagnostics, failures, fail_streak }` | `{ consult = true, question }` to ask the thinker now, `{ consult = false }` to skip |
| `on_assistant` | `{ works_as, trigger, model, question, advice }` | `{ advice = "..." }` |
| `on_compact` | `{ messages, digest, before_tokens, forced }` | `{ summary = "..." }`, `{ skip = true }`, `{ keep_recent = n }`. A `forced` one cannot be skipped or keep more |
| `on_memory_pressure` | `{ level, available_ram_mib, swap_used_mib, keep_free_ram_mib, session_id?, ctx?, max_ctx?, compact, unload_idle, erase_slot }` once per episode | The plan fields to change: `{ max_ctx = n\|false, compact, unload_idle, erase_slot }` |
| `on_prefix` | `{ kind = "run"\|"ask", cwd, model, ctx, read_only, system, instructions, tools }` when the static start of the prompt is built | `{ system, instructions, tools = { <name> = { description } } }` |
| `on_server_start` | `{ model, main, runs_on = "gpu"\|"split"\|"cpu", devices, dedicated, ctx? }` before wisp starts a `llama-server` | `{ speculative, threads, threads_batch, llama = {...} }` |
| `on_child_start` | `{ child_id, role, model, prompt, after, keep_warm_secs?, step }` | `{ cancel = true }` to run on main, or `{ model, after, keep_warm_secs }` |
| `on_child_done` | `{ child_id, model, duration_ms, after, keep_warm_secs?, output }` | `{ after = "unload"\|"keep_warm"\|"keep", keep_warm_secs }` |
| `on_session_end` | `{ session_id, steps, stats, profile }` | — |

Also: `on_session_start`, `on_prompt`, `on_context_pack`, `on_edit`, `on_verify` (return `{ ok = false, message }` to report a failure; `message` is optional, and a hook that fails counts as a failure). `on_approval` cannot call the SDK and is not consulted inside custom harnesses. It also runs with `agent.auto_approve`, where a denial still counts. An "allow" for an edit inside `.git` still asks the user.

Several hooks on one event run in order: each sees the event with earlier answers merged in, and a denial ends the chain. An "allow" keeps what an earlier hook modified. A hook returns a table or nothing; an unknown key in it is reported. A hook that fails is reported and skipped, except `on_tool_call` and `on_approval`: there the action is refused, also when the answer is unclear.

`on_prefix` edits what every request starts with. The prompt is `system`, then `instructions` (your project's instruction files); return `instructions = ""` to leave them out or to place them yourself:

```lua
wisp.on("on_prefix", function(ev)
  if ev.kind == "ask" then return end
  return {
    system = ev.instructions .. "\n\n" .. ev.system .. "\nRun tests with cargo nextest.",
    instructions = "",
    tools = { run_command = { description = "Run a shell command in the workspace." } },
  }
end)
```

It runs for each run, `wisp ask` and `wisp warm`. The model server keeps this text cached, so answer the same for the same event: with a date or a random value in it, the model reads its whole prompt again each time. Only descriptions of tools can change, not their parameters, and a tool that is not offered is skipped. SDK calls are unavailable.

`on_server_start` chooses flags once wisp knows where a model will run. What `models.<key>` sets in `init.lua` wins, and if the server does not start with the hook's flags, wisp starts it without them:

```lua
wisp.on("on_server_start", function(ev)
  if ev.runs_on == "cpu" then
    return { threads_batch = 8 }
  end
end)
```

It runs in a Lua state of its own, so it shares no globals with other hooks and cannot make SDK calls. Only your own files count, not a project's. `wisp server cmd` prints the resulting command.

`on_memory_pressure` decides what to give up. This keeps main's cached prompt whatever happens:

```lua
wisp.on("on_memory_pressure", function(ev)
  return { erase_slot = false, compact = ev.level == "critical" }
end)
```

The default policy is the hook in `plugin/performance.lua`; edit it there, or add your own in another file. The daemon also calls it between runs, without `session_id`. Then only `unload_idle` and `erase_slot` count, SDK calls are unavailable, and hooks from a workspace's own Lua files do not run.

`on_response` can turn tool calls written as text into real ones for models without native tool support; [`examples/text_tools.lua`](examples/text_tools.lua) does this for `<tool_call>{...}</tool_call>` blocks.

```lua
wisp.on("on_approval", function(ev)
  if ev.kind == "edit" and ev.summary:match("%.md ") then return { action = "allow" } end
  if ev.kind == "shell" and ev.detail:match("sudo") then
    return { action = "deny", reason = "no sudo" }
  end
end)
```

---

## Routing

wisp has no built-in router: every turn runs on `main` at its `reasoning_effort` (`"low"` by default, `"high"` after two failed repairs). Give other models roles, then pick them in `on_route`:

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
  if ev.step <= 2 then return { role = "planner" } end                               -- per stage
end)
```

A role on main's server shares main's single KV slot and would evict its cached prompt; give routed roles their own server. [`examples/router.lua`](examples/router.lua) is a complete policy (keyword heuristics plus optional triage through a `fast` role); copy it to `plugin/` to use it.

---

## Custom roles, tools and harnesses

- **Roles**: `roles.<name>` in `wisp.setup`, a model or a table. Every `setup` call adds to the earlier ones, so a plugin can add a role too.
- **`wisp.register_tool(name, { description, parameters, capability, execute = function(args, ctx) ... end })`**: `parameters` is a JSON Schema; `execute` returns `{ output = "..." }`.
- **`wisp.register_harness(name, { run = fn })`**: replaces the whole agent loop for `wisp run --harness <name>`. `ctx.system` is the system prompt a normal run would send. It drives the Host SDK: `wisp.infer`, `wisp.tool(name, args)` (built-in tools, with the same confinement, approvals and undo journal), `wisp.child.release` / `status`, `wisp.models.*`, `wisp.verify.run`, `wisp.http.get`, `wisp.config.get`, `wisp.context.*`, `wisp.sys.*`, `wisp.ide.*`, `wisp.notify`. A harness also replaces verify, compaction, routing and the assistant, so prefer a hook when you only need to change one step.

`wisp.infer` asks any role's model and starts its server when needed:

```lua
local r = wisp.infer({
  role = "review",
  prompt = "Review this diff:\n" .. diff,   -- or messages = { { role = "user", content = ... } }
  sampling = { max_tokens = 400 },
  after = "keep_warm", keep_warm_secs = 120, -- default: what the role says
})
wisp.notify(r.text)
```

---

## CLI output

The CLI prints the answer on stdout and tool lines on stderr; everything else comes from Lua. `wisp.notify(text)` prints a line on stderr, never mixed into piped stdout. The default `plugin/ui.lua` prints a footer from `on_session_end`:

```lua
wisp.on("on_session_end", function(ev)
  local st = ev.stats   -- nil if the backend reported none
  if not st then return end
  wisp.notify(string.format("%s · %d steps · ttft %dms · %.1f tok/s",
    st.model, ev.steps, st.ttft_ms, st.decode_tok_s))
end)
```

Edit it to show more, or turn it off with `plugins = { ui = false }`. Scripts should use `wisp --json run`, which streams every `AgentEvent`.
