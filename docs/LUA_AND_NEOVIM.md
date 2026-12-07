# LuaJIT Extensibility, Security Sandbox & Neovim Guide

`wisp` keeps streaming I/O, HTTP, UDS IPC, context budgets, and diff patching in pure Rust while exposing an out-of-process sandboxed `/usr/bin/luajit` (or `lua`) control plane in `wisp-lua`, plus a first-class Neovim plugin (`wisp.nvim`) over `wisp-ide` / `wisp-nvim`.

---

## 1. Script Discovery & Trust Gate

`wisp` loads up to two Lua files per workspace session:
1. **User global script:** `~/.config/wisp/init.lua` (or `$WISP_LUA_INIT`) — trusted by default as user-owned configuration.
2. **Project-local script:** `$PWD/.wisp/init.lua` — **refused automatically** unless its SHA-256 digest matches `~/.local/share/wisp/trusted_scripts.tsv`:
   ```bash
   wisp trust .wisp/init.lua
   ```
   If the file changes later, `TrustRegistry` detects the digest mismatch and blocks execution until re-trusted.

### Sandbox Enforcement
- Scripts run inside a dedicated child LuaJIT process pinned to `harness_cpus`.
- Dangerous OS/debug globals are removed (`os.execute`, `io`, `package`, `debug` access stripped before user scripts execute).
- Each hook call is bounded by `max_memory_kib` (default `16384 KiB`) and `max_instructions` (`250000` VM instructions via `debug.sethook`), aborting infinite loops cleanly.
- Every host SDK call (`wisp.tool`, `wisp.infer`, `wisp.ide.*`, `wisp.child.*`, `wisp.verify.run`) checks explicit `capabilities` (`fs_read`, `fs_write`, `shell`, `net`, `ide_rpc`, `nvim_rpc`, `infer`).
- Hooks are tracked via a lock-free `u32` bitmask in `LuaWorker`, incurring **0 IPC calls** for unhooked events.

---

## 2. `wisp.setup({...})` Configuration Schema

Settings declared inside `wisp.setup({...})` override `wisp.conf` and can be reloaded live with `wisp reload` (`:WispReload` in Neovim):

```lua
wisp.setup({
  backend = "llama_cpp",            -- "llama_cpp" | "ollama" | "mock"
  machine_profile = "daily_driver", -- "daily_driver" | "pure_ai" | "eco"
  os_reserved_cores = 1,
  -- llamacpp_url = "http://100.64.0.12:8080",
  -- ollama_url = "http://127.0.0.1:11434",
  -- fast_llamacpp_url = "http://127.0.0.1:8081",
  default_tier = "think",           -- "think" | "fast"
  warmup = "prefix",                -- "prefix" | "ping" | "off"
  max_steps = 8,
  auto_approve = false,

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
    disabled = { "run_command" },
    command_timeout_secs = 30,
  },

  verify = {
    auto_verify = true,
    lsp_diagnostics = true,
    command = "cargo check --quiet",
    timeout_secs = 30,
  },

  ide = {
    adapter = "auto",               -- "auto" | "nvim" | "none"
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

## 3. Lifecycle Hooks (`wisp.on`)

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
    return { action = "keep" } -- retain warm child via wait_for_user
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

## 4. Custom Roles, Tools, Harnesses & Host SDK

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
Run via `wisp run --harness <name> "<prompt>"` (or pass a `.lua` file path cleanly):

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
| `wisp.infer(opts)` | Run a turn against `"think"` or `"fast"` or named role (`messages`, `sampling`, `id_slot`, `reasoning_effort`, `tools`) | `infer` |
| `wisp.tool(name, args)` | Execute a built-in Rust tool (`read_file`, `edit_file`, `grep_search`, `run_command`) | matching tool cap |
| `wisp.child.run(opts)` | Acquire & run a named/custom child worker (`child_id`, `role`, `prompt`, `lifeline`) | `infer` |
| `wisp.child.status()` | List active/waiting child workers | *(read-only)* |
| `wisp.child.release(child_id)` | Release one (`child_id`) or all (`nil`) child workers immediately | *(read-only)* |
| `wisp.models.list()` / `unload(m)` | Discover loaded/available models or unload an inactive model | `infer` |
| `wisp.verify.run(opts)` | Execute bounded verification command inside workspace `cwd` | `shell` |
| `wisp.ide.snapshot()` / `propose_diff` / `approve` / `reload` | Inspect active buffer + LSP diagnostics, propose hunks, ask confirmation, or reload buffers (`wisp.nvim` aliases cleanly) | `ide_rpc` / `nvim_rpc` |
| `wisp.config.get()` | Read sanitized runtime config snapshot | *(read-only)* |
| `wisp.context.truncate(text, head, tail, max_bytes)` / `estimate_tokens(msgs)` | Access Rust's zero-copy truncator & token estimator | *(read-only)* |
| `wisp.sys.ram_mib()` / `cpus()` | Inspect live free RAM (`MiB`) and pinned `harness_cpus` | *(read-only)* |
| `wisp.llama.erase_slot(slot_id)` | Clear a `llama-server` KV slot cleanly | `infer` |
| `wisp.emit(ev)` / `wisp.json.{encode,decode}` | Emit live progress/text events and parse/encode JSON | *(read-only)* |

---

## 5. Neovim Plugin (`wisp.nvim`)

Add the repository directory to your Neovim runtime path (for example with `lazy.nvim`):

```lua
{
  dir = "~/projects/wisp",
  config = function()
    require("wisp").setup({
      bin = "wisp",             -- path or binary name on $PATH
      auto_approve = false,     -- prompt interactively before writing edits or running commands
      split_cmd = "botright vnew",
    })
  end,
}
```

### Available Neovim Commands

- `:WispRun <prompt>` — Streams `wisp --json run --nvim-socket <v:servername>` into a split scratch buffer, passing live file, cursor, selection, and LSP diagnostics.
- `:WispHarness <name> <prompt>` — Launches a custom Lua harness from Neovim (`wisp run --harness <name> ...`).
- `:WispReload` — Runs `wisp reload` cleanly inside `wispd`.
- `:WispChildStatus` — Displays active/waiting orchestrator child models via `vim.notify`.
- `:WispChildRelease [child_id]` — Frees one or all waiting child workers back to system RAM.

### Interactive Callbacks & Custom UI Overrides

You can override `require("wisp").on_diff_proposal(file, hunks, auto_approve)` or `require("wisp").on_approval(kind, summary, detail)` inside your Neovim config (`wisp-nvim` automatically invokes them via `nvim_exec_lua` whenever connected over `$NVIM` or `--nvim-socket`).
