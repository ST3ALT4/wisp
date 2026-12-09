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
├── init.lua             # Concise user entrypoint: require("profiles") + wisp.setup({...})
└── lua/
    ├── wisp_meta.lua    # Embedded LuaLS ---@meta definitions
    └── profiles.lua     # Explicit definitions of daily_driver, pure_ai, eco
```

See [`docs/init.lua.example`](init.lua.example) and [`docs/profiles.lua.example`](profiles.lua.example) for starter templates.

---

## Streamlined `wisp.setup({...})` Schema

Unknown keys are rejected (`#[serde(deny_unknown_fields)]`) so typos fail loudly at startup.

```lua
require("profiles")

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

`wisp.sys.info()` exposes live CPU topology (`physical_cores`, `logical_cores`, `preferred_cores`, `total_ram_mib`, `avail_ram_mib`, `swap_total_mib`, `swap_free_mib`) so `lua/profiles.lua` can compute explicit thread/RAM targets:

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
