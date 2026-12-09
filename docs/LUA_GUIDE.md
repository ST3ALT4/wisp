# Lua Configuration & Extensibility Guide

`wisp` uses a sandboxed out-of-process **LuaJIT** worker (`wisp-lua`) for configuration, custom workload profiles, lifecycle hooks, custom tools, and custom agent harnesses.

---

## LuaLS (`lua_ls`) IDE Support

Both this repository and `~/.config/wisp/` include full LuaLS type definitions:
- **Repository:** [`.luarc.json`](../.luarc.json) points `workspace.library` at [`crates/wisp-lua/meta`](../crates/wisp-lua/meta/wisp.lua).
- **User Config (`~/.config/wisp/`):** `wisp config init` generates `~/.config/wisp/.luarc.json` and `~/.config/wisp/lua/wisp_meta.lua` automatically.

Open `~/.config/wisp/init.lua` or `~/.config/wisp/lua/profiles.lua` in any editor with `lua-language-server` for autocompletion, hover docs, and type checking of `wisp.setup({...})`, `wisp.register_mode(...)`, `wisp.on(...)`, and `wisp.sys.info()`.

---

## Config Bundle Layout (`~/.config/wisp/`)

```text
~/.config/wisp/
├── .luarc.json          # LuaLS workspace config (LuaJIT + lua/wisp_meta.lua)
├── init.lua             # Concise user entrypoint: require("profiles"), require("ui"), wisp.setup({...})
└── lua/
    ├── wisp_meta.lua    # Embedded LuaLS ---@meta definitions
    ├── profiles.lua     # Explicit definitions of daily_driver, pure_ai, eco
    └── ui.lua           # Extra CLI output (run footer) via wisp.notify
```

See [`docs/init.lua.example`](init.lua.example) and [`docs/profiles.lua.example`](profiles.lua.example) for starter templates.

---

## Streamlined `wisp.setup({...})` Schema

Unknown keys are rejected (`#[serde(deny_unknown_fields)]`) so typos fail loudly at startup.

```lua
require("profiles")
require("ui")

wisp.setup({
  profile = "daily_driver", -- "daily_driver" | "pure_ai" | "eco"

  backend = {
    kind = "llama_cpp", -- "llama_cpp" | "ollama" | "openai" | "mock"
    -- url = "https://api.openai.com/v1",
    -- model = "gpt-4o-mini",
    -- api_key_env = "OPENAI_API_KEY",
    llama = {
      -- model = "/path/to/model.gguf",
      ctx_size = 16384,
      flash_attn = true,
    },
  },

  models = {
    tier = "auto",   -- "auto" | "single" | "dual"
    warmup = "auto", -- "auto" | "off" | "on"
  },

  resources = {
    -- max_ram_pct = 65,
    -- threads = 6,
    -- ctx = 16384,
    -- concurrency_gate = "conservative", -- "allow" | "conservative" | "forbid"
  },

  agent = {
    max_steps = 16,
    max_subagent_depth = 1,
    timeout_secs = 600,
    show_reasoning = false,
  },
})
```

---

## Custom Modes (`wisp.register_mode`) & Hardware Introspection

`wisp.sys.info()` exposes a live snapshot (`physical_cores`, `preferred_cores`, `logical_cpus`, `total_ram_mib`, `available_ram_mib`, `swap_used_mib`, `load_avg_1m`) so `lua/profiles.lua` can compute explicit thread/RAM targets:

```lua
local sys = wisp.sys.info()

wisp.register_mode("daily_driver", {
  description = "Balanced workstation profile: reserves desktop cores and caps RAM at 65%.",
  max_ram_pct = 65,
  threads = math.max(1, math.floor(sys.physical_cores * 0.75)),
  concurrency_gate = "conservative",
})
```

Both `wisp.register_mode(name, spec)` and `wisp.setup({ modes = { [name] = spec } })` merge field-by-field into `state.modes`, so `init.lua` can override a single field (such as `max_ram_pct = 70`) without erasing `description` or other fields from `lua/profiles.lua`.

---

## Hooks, Custom Tools & Harnesses

- `wisp.on(event_name, fn)` — Register lifecycle hooks (`on_session_start`, `on_turn_start`, `on_tool_call`, `on_tool_result`, `on_turn_end`, `on_child_done`, `on_verify_fail`).
- `wisp.register_tool(spec)` — Register custom sandboxed Lua tools.
- `wisp.register_harness(name, fn)` — Register custom agent loop harnesses with Host SDK access (`wisp.model.*`, `wisp.tools.*`, `wisp.child.*`, `wisp.ui.*`, `wisp.config.get()`).

---

## CLI Output Is Yours: Lua UI

The `wisp` CLI prints only the essentials: answer tokens on stdout, and tool/edit lines on stderr. Everything else is opt-in from Lua:

- `wisp.notify(text)` prints one line on the CLI's stderr. It never mixes into piped stdout, unlike `wisp.emit`, which streams answer text.
- `on_session_end` receives `{ session_id, steps, stats = { model, ttft_ms, prompt_tokens, prompt_eval_ms, decode_tokens, decode_ms, decode_tok_s, cache_hit_tokens }, profile = { threads, ctx } }`. `stats` is `nil` if the backend reported none.
- `on_route`, `on_compact`, `on_child_done`, and the other hooks can `notify` too.

`wisp config init` writes a starter `lua/ui.lua` that prints a one-line footer:

```lua
wisp.on("on_session_end", function(ev)
  local st = ev.stats
  if not st then return end
  wisp.notify(string.format("%s · %d step%s · ttft %dms · %.1f tok/s",
    st.model, ev.steps, ev.steps == 1 and "" or "s", st.ttft_ms, st.decode_tok_s))
end)
```

Edit it to show more, or remove `require("ui")` from `init.lua` for silent runs. For machine consumption, use `wisp --json run ...`, which streams every `AgentEvent`.
