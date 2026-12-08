# LuaJIT Extensibility, Modular Config & Sandbox Guide

`wisp` keeps streaming I/O, HTTP, UDS IPC, context budgets, and diff patching in pure Rust while exposing an out-of-process sandboxed `/usr/bin/luajit` (or `lua`) control plane in `wisp-lua`.

---

## 1. Modular Script Discovery & Trust Gate

`wisp` discovers and loads Lua scripts in deterministic order:

1. **User configuration (`~/.config/wisp/`, or `$WISP_LUA_INIT`):**
   - `~/.config/wisp/init.lua` *(single minimal entrypoint)*
   - Modules imported explicitly via `require(...)` from `~/.config/wisp/?.lua`, `~/.config/wisp/lua/?.lua`, and `~/.config/wisp/lua/?/init.lua`
2. **Project-local scripts (`$PWD/.wisp/`):**
   - `$PWD/.wisp/init.lua` and `$PWD/.wisp/lua/**/*.lua` are **refused automatically** unless each script's SHA-256 digest matches `~/.local/share/wisp/trusted_scripts.tsv`:
     ```bash
     wisp trust .wisp/init.lua
     ```
   - Any modification invalidates the stored digest until re-trusted.

### Sandbox & Reload Invariants
- Scripts run inside a dedicated child LuaJIT process pinned to `harness_cpus`.
- Dangerous OS/debug globals are removed (`os.execute`, `io`, `debug` access stripped before user scripts execute). `package.path` is restricted to configured `wisp` directories, and custom modules loaded via `require(...)` are cleared from `package.loaded` on reload.
- `LuaWorker` tracks mtimes across `init.lua` and `lua/**/*.lua`, so `wisp reload` picks up edits to required modules automatically.
- Each hook call is bounded by `max_memory_kib` (default `16384 KiB`) and `max_instructions` (`250000` VM instructions via `debug.sethook`).
- Every host SDK call checks explicit `capabilities` (`fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `infer`).
- Hooks are tracked via a lock-free `u32` bitmask in `LuaWorker`, incurring **0 IPC calls** for unhooked events.

---

## 2. `wisp.setup({...})` Configuration Schema

Keep `~/.config/wisp/init.lua` minimal (`backend`, `machine_profile`, `llama.model`) and move optional settings into `~/.config/wisp/lua/*.lua` loaded with `require(...)`. Settings declared inside `wisp.setup({...})` deep-merge across calls and reload live via `wisp reload`:

```lua
wisp.setup({
  backend = "llama_cpp",            -- "llama_cpp" | "ollama" | "mock"
  machine_profile = "daily_driver", -- "daily_driver" | "pure_ai" | "eco" | custom mode name
  os_reserved_cores = 1,
  -- llamacpp_url = "unix:///run/user/1000/wisp-llama.sock", -- or "http://100.64.0.12:8080"
  -- ollama_url = "http://127.0.0.1:11434",
  -- fast_llamacpp_url = "http://127.0.0.1:8081",
  default_tier = "think",           -- "think" | "fast"
  warmup = "prefix",                -- "prefix" | "ping" | "off"
  max_steps = 8,
  auto_approve = false,

  llama = {
    bin = "llama-server",
    model = "/models/Qwen3-4B-Q4_K_M.gguf",
    -- host = "/run/user/1000/wisp-llama.sock", -- Linux default; setting `port` switches to 127.0.0.1
    -- port = 8080,
    flash_attn = true,
    cache_type_k = "q8_0",
    cache_type_v = "q8_0",
    auto_start = false,
  },

  backend_exec = {
    -- Optional custom backend runner overriding default llama-server command when auto_start = true:
    -- cmd = "llama-server",
    -- args = { "-m", "/models/coder.gguf", "--host", "127.0.0.1", "--port", "8080", "--jinja" },
    -- env = { OMP_NUM_THREADS = "4" },
    -- cwd = "/path/to/workdir",
    health_path = "/health",
    ready_timeout_secs = 20,
    auto_start = false,
  },

  prompt = {
    -- system = "...", -- replaces default agent system prompt
    append = "Keep diffs minimal and idiomatic.",
    user_prefix = "",
    user_suffix = "",
    chat_template_kwargs = { enable_thinking = true },
    stop = {},
  },

  sampling = {
    off = { temperature = 0.7, top_p = 0.80, top_k = 20, presence_penalty = 1.5 },
    low = { temperature = 1.0, top_p = 0.95, top_k = 20, presence_penalty = 0.0 },
    high = { temperature = 1.0, top_p = 0.95, top_k = 20, presence_penalty = 0.0 },
  },

  orchestrator = {
    mode = "auto",                  -- "auto" | "single_model" | "orchestrator"
    child_lifeline = "free_immediately", -- "free_immediately" | "idle_ttl" | "wait_for_user"
    idle_ttl_secs = 30,
    child_slot = 0,
    spawn_child_server = false,
    roles = {
      summarizer = {
        model = "qwen2.5-coder:0.5b",
        reasoning_effort = "off",
        temperature = 0.2,
        lifeline = "idle_ttl",
        idle_ttl_secs = 45,
      },
    },
  },

  tools = {
    max_tools = 9,
    disabled = { "run_command" },
    command_timeout_secs = 30,
    find_ignore = { ".git", "target", "node_modules" },
    git_diff_context = 3,
  },

  verify = {
    auto_verify = true,
    lsp_diagnostics = true,
    command = "cargo check --quiet",
    timeout_secs = 30,
  },

  ide = {
    adapter = "auto",               -- "auto" | "socket" | "none"
    -- socket = "/run/user/1000/wisp-nvim.sock",
    max_diagnostics = 15,
    interactive_approval = true,
  },

  sandbox = {
    capabilities = { "fs_read", "ide_rpc", "infer" },
    max_instructions_per_hook = 250000,
    max_memory_kib = 16384,
  },
})
```

---

## 3. Custom Modes & Minimal `wisp.sys.info()`

You can define custom machine modes (or override `daily_driver` / `pure_ai` / `eco`) with `wisp.register_mode(name, spec_or_fn)` or inside `wisp.setup({ modes = { ... } })`.

`wisp.sys.info()` returns minimal raw numeric metrics for arithmetic calculations (no OS/hostname/process fingerprinting):

| Field | Type | Description |
| :--- | :--- | :--- |
| `physical_cores` | `integer` | Physical CPU cores |
| `logical_cpus` | `integer` | Logical CPU threads |
| `total_ram_mib` | `integer` | Total installed RAM (MiB) |
| `available_ram_mib` | `integer` | Currently available RAM (MiB) |
| `swap_used_mib` | `integer` | Currently used swap (MiB) |
| `load_avg_1m` | `number` | 1-minute system load average |

```lua
wisp.register_mode("gaming", function(sys)
  return {
    os_reserved_cores = math.max(2, math.floor(sys.physical_cores / 2)),
    min_avail_ram_mib = math.max(4096, math.floor(sys.total_ram_mib * 0.25)),
    max_ram_pct = 50,
    max_threads = math.max(2, sys.physical_cores - 2),
    max_ctx_cap = 4096,
    nice_level = 15,
    daemon_worker_threads = 1,
  }
end)
```

---

## 4. Lifecycle Hooks (`wisp.on`)

| Event Name | When It Runs | Useful Return Fields / Side Effects |
| :--- | :--- | :--- |
| `on_session_start` | Start of `wisp run` | Side-effect observation (`session_id`, `cwd`, `prompt`, `editor`) |
| `on_session_end` | Completion of `wisp run` | Telemetry cleanup (`session_id`, `steps`) |
| `pre_prompt` | Before sending user message | `{ prompt = "..." }` overrides prompt text |
| `on_context_pack` | After gathering git/editor context | `{ diagnostics = "..." }` injects custom context text |
| `on_route` | Before every inference turn | `{ role, model, reasoning_effort, sampling, child_lifeline, idle_ttl_secs }` |
| `on_child_start` | Before spawning/running `FastWorker` | `{ cancel = true }` falls back to Think; `{ lifeline, idle_ttl_secs, model }` overrides |
| `on_child_done` | Immediately after child completes | `{ action = "free" \| "keep" \| "idle_ttl", ttl_secs = 45 }` |
| `pre_tool_call` | Before each built-in/Lua tool | `{ action = "allow" }` \| `{ action = "deny", reason = "..." }` \| `{ action = "modify", arguments = {...} }` |
| `post_edit` | After applied edits (`file`, `hunks`) | Side-effect hook |
| `on_verify` | During post-edit verification | `{ ok = false, message = "..." }` injects failure feedback into next turn |
| `on_verify_fail` | When LSP/command/`on_verify` fails | Side-effect notification hook |
| `on_approval` | Custom pre-approval hook point | Intercept interactive confirmation |
| `on_compact` | Custom history compaction point | Customize historical turn digest |
| `on_adaptive_profile` | Adaptive profile computation hook | Observe hardware/model profile |
| `on_harness_run` | Custom harness execution hook | Used internally for registered harnesses |

### Example: Dynamic Routing + Child Lifetime + Tool Guard

```lua
wisp.on("on_route", function(ctx)
  if ctx.has_lsp_diagnostics then
    return {
      role = "think",
      reasoning_effort = "high",
      sampling = { temperature = 0.6 },
    }
  end
end)

wisp.on("on_child_done", function(ev)
  if ev.duration_ms > 4000 then
    return { action = "keep" }
  end
  return { action = "free" }
end)

wisp.on("pre_tool_call", function(call)
  if call.name == "run_command" and call.arguments.command:match("rm %-rf") then
    return { action = "deny", reason = "destructive rm blocked by init.lua" }
  end
  return { action = "allow" }
end)
```

---

## 5. Custom Roles, Tools, Harnesses & Host SDK

### Custom Roles (`wisp.register_role`)

```lua
wisp.register_role("commit_fast", {
  model = "qwen2.5-coder:0.5b",
  reasoning_effort = "off",
  temperature = 0.2,
  lifeline = "free_immediately",
})
```

### Custom Tools (`wisp.register_tool`)

```lua
wisp.register_tool({
  name = "git_branch",
  description = "Print current checked-out git branch",
  capability = "shell",
  parameters = { type = "object", properties = {} },
  execute = function(_args, _ctx)
    local res = wisp.tool("run_command", { command = "git branch --show-current" })
    return { output = res.output }
  end,
})
```

### Custom Harnesses (`wisp.register_harness`)
Run via `wisp run --harness <name> "<prompt>"` (or pass a standalone `.lua` file path):

```lua
wisp.register_harness("quick_ask", {
  description = "Zero-thinking direct answer pinned to Slot 0",
  run = function(ctx)
    local res = wisp.infer({
      role = "think",
      id_slot = 0,
      cache_prompt = true,
      reasoning_effort = "off",
      messages = {
        { role = "system", content = "Answer concisely." },
        { role = "user", content = ctx.prompt },
      },
    })
    return { text = res.text }
  end,
})
```

### Complete Host SDK Reference

| Namespace / Call | Description | Required Capability |
| :--- | :--- | :--- |
| `wisp.infer(opts)` | Run a turn against `"think"` or `"fast"` or named role (`messages`, `sampling`, `id_slot`, `reasoning_effort`, `tools`, `stop`) | `infer` |
| `wisp.tool(name, args)` | Execute a built-in Rust tool (`read_file`, `edit_file`, `write_file`, `grep_search`, `find_files`, `lsp_query`, `git_status`, `git_diff`, `run_command`) | matching tool cap |
| `wisp.child.run(opts)` | Acquire & run a named/custom child worker (`child_id`, `role`, `prompt`, `lifeline`) | `infer` |
| `wisp.child.status()` | List active/waiting child workers | *(read-only)* |
| `wisp.child.release(child_id)` | Release one (`child_id`) or all (`nil`) child workers immediately | *(read-only)* |
| `wisp.models.list()` / `unload(m)` | Discover loaded/available models or unload an inactive model | `infer` |
| `wisp.verify.run(opts)` | Execute bounded verification command inside workspace `cwd` | `shell` |
| `wisp.ide.snapshot()` / `propose_diff` / `approve` / `reload` | Inspect active IDE snapshot + diagnostics, propose hunks, ask confirmation, or reload buffers | `ide_rpc` |
| `wisp.config.get()` | Read sanitized runtime config snapshot | *(read-only)* |
| `wisp.context.truncate(text, head, tail, max_bytes)` / `estimate_tokens(msgs)` | Access Rust's zero-copy truncator & token estimator | *(read-only)* |
| `wisp.sys.info()` / `ram_mib()` / `cpus()` | Inspect raw numeric sysinfo, free RAM (`MiB`), and pinned `harness_cpus` | *(read-only)* |
| `wisp.llama.erase_slot(slot_id)` | Clear a `llama-server` KV slot cleanly | `infer` |
| `wisp.emit(ev)` / `wisp.json.{encode,decode}` | Emit live progress/text events and parse/encode JSON | *(read-only)* |

---

## 6. External IDE Integration (`wisp-ide` & `wisp.nvim`)

Editor integrations live outside `wisp` and communicate over `wisp-ide`'s `SocketIdeBridge` (`--ide-socket`). See [IDE_PROTOCOL.md](IDE_PROTOCOL.md) for the wire contract and [`wisp.nvim`](../../wisp.nvim/README.md) for the standalone Neovim (`>= 0.12.7`) plugin.
