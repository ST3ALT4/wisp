# Configuration Reference

`wisp` layers configuration from explicit built-in defaults, environment variables, Lua scripts, and CLI flags:

1. **Built-in Adaptive Defaults** (computed from hardware topology & `/proc/meminfo`)
2. **`WISP_*` Environment Variables**
3. **User Lua Bundle** (`$XDG_CONFIG_HOME/wisp/` — default `~/.config/wisp/`)
   - `init.lua` (`wisp.setup({ ... })`)
   - `lua/profiles.lua` (explicitly defines & describes `daily_driver`, `pure_ai`, `eco`)
   - `lua/ui.lua` (extra CLI output via `wisp.notify`, e.g. the run footer)
   - `lua/wisp_meta.lua` (LuaLS `---@meta` type definitions)
   - `.luarc.json` (LuaLS workspace configuration)
4. **Workspace Lua Override** (`$PWD/.wisp/init.lua`, SHA-256 trust-gated)
5. **CLI Flags** (`--model <key>` on `ask` / `run` picks another `models` entry for one run)

Inspect the resolved configuration and active profile description at any time:

```bash
wisp config show
wisp config show --json
wisp config path
```

---

## Workload Profiles (`profile` & `lua/profiles.lua`)

`wisp` ships with three explicit workload profiles defined in `lua/profiles.lua` using `wisp.register_mode(...)`:

| Profile | Description | RAM Ceiling | Concurrency Gate | CPU Policy |
| :--- | :--- | :--- | :--- | :--- |
| `daily_driver` *(default)* | Balanced workstation profile: reserves 25% of physical cores (min 1) for desktop/IDE responsiveness, caps RAM at 65%, and keeps `conservative` concurrency. | `65%` | `conservative` | Reserves desktop cores |
| `pure_ai` | Dedicated AI workstation profile: opens all physical cores, allows up to 85% RAM, and enables `allow` concurrency for parallel builds and inference. | `85%` | `allow` | All physical cores |
| `eco` | Battery/laptop saver profile: caps threads at 50% of physical cores, limits RAM to 50%, and forces `forbid` concurrency (single-model). | `50%` | `forbid` | 50% physical cores |

You can inspect or customize any profile directly in `~/.config/wisp/lua/profiles.lua`, or override individual fields in `init.lua` via `modes = { daily_driver = { max_ram_pct = 70 } }`.

---

## Models: `backends` → `models` → `roles`

Model configuration has three layers. Each answers one question:

1. **`backends`**: *where* models run (protocol, URL, auth).
2. **`models`**: *what* to load (a GGUF wisp starts, or a model a server already serves), plus per-model server flags.
3. **`roles`**: *who does what*. `main` runs every agent step. The optional `advisor` is a bigger model that `main` consults. Any other key (`fast`, `reviewer`, …) is a custom role that Lua picks per turn with `on_route` or calls with `wisp.infer{ role = ... }`.

```lua
wisp.setup({
  backends = {
    laptop = { kind = "llama_cpp" },                                   -- managed: wisp starts llama-server
    tower  = { kind = "llama_cpp", url = "http://100.64.0.12:8080" },  -- another machine (Tailscale)
    openai = { kind = "openai", url = "https://api.openai.com/v1", api_key_env = "OPENAI_API_KEY" },
  },
  models = {
    small = {
      backend = "laptop",
      file = "~/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
      ctx = 16384,                              -- default: from profile and RAM
      threads = 6, threads_batch = 14,          -- default: from CPU topology (see `wisp server bench`)
      speculative = { type = "ngram-mod" },     -- or { draft = "~/models/0.5b.gguf", max = 8 }
      preload = true,                           -- start with wispd (default true)
      llama = { cache_type_k = "q8_0", cache_reuse = 256, load_mode = "mlock" },
    },
    big = { backend = "tower", name = "qwen2.5-coder-14b" },
  },
  roles = {
    main = "small",
    advisor = { model = "big", on = { "ask", "stuck" }, max_calls = 3 },
    -- fast = { model = "tiny", reasoning_effort = "off", lifeline = "idle_ttl", idle_ttl_secs = 60 },
    -- reviewer = { model = "small", system_prompt = "Review the diff." },
  },
})
```

Rules:
- A role is either a `models` key (`main = "small"`) or a table with `model`.
- `roles.main` is required once `models` or `roles` is set. With neither, wisp uses a default `llama_cpp` endpoint on `unix://$XDG_RUNTIME_DIR/wisp-llama.sock`.
- `file` needs a `llama_cpp` backend *without* `url`. wisp runs one `llama-server` per model on `unix://$XDG_RUNTIME_DIR/wisp-<key>.sock`, pinned to the right cores. `name` is for models a server already serves (remote llama-server, Ollama, OpenAI-compatible).
- If two roles name the same model, they share one server.
- Custom roles run on their own model's backend: the same server as main, another machine, or an API. A wisp-managed model with `preload = false` is started the first time a turn is routed to its role, and its `lifeline` decides when it stops.
- Which role handles a turn is Lua policy, not config: see `on_route` in the [Lua guide](LUA_GUIDE.md#routing-and-compaction-are-lua) and [`examples/router.lua`](examples/router.lua).
- Typos fail loudly and name the bad reference, e.g. `roles.main = "smal": no models.smal (have: big, small)`. Old keys (`backend`, `fast_backend`, `orchestrator`, `models.think`, …) are rejected.

### `backends.<name>`

| Field | Meaning |
| :--- | :--- |
| `kind` | `"llama_cpp"` (default), `"ollama"`, `"openai"`, `"mock"` (aliases: `vllm`, `lmstudio`, `openrouter`, …) |
| `url` | `unix://`, `http://`, `https://`. Omit for wisp-managed `llama_cpp`. |
| `api_key_env` / `api_key` | Bearer token (prefer the env var) |
| `headers`, `paths`, `capabilities` | Extra headers; endpoint path overrides; `supports_tools`, `send_llama_fields`, `send_reasoning_effort` |
| `exec` | Generic launcher `{ cmd, args, env, cwd, ready_timeout_secs, auto_start }` for non-llama servers |

### `models.<key>`

| Field | Meaning |
| :--- | :--- |
| `backend` | `backends` name (optional if there is only one) |
| `file` / `name` | GGUF wisp loads, or the served model name |
| `ctx`, `threads`, `threads_batch` | `-c`, `-t` (decode), `-tb` (prefill). Defaults come from the profile and topology. |
| `speculative` | `{ type, draft, max, min, p_min, threads }`. `type`: `ngram-mod`, `ngram-simple`, `ngram-cache` (no extra RAM) or `draft-simple` (needs `draft`). |
| `preload` | Start the managed server with `wispd` (default `true`). With `false`, a custom role using it starts it on demand. |
| `placement` | `"main"` (default) or `"side"`: a side model gets a reserved core so it can run next to main (managed models only) |
| `supports_tools` | Model handles tool calls (default `true`) |
| `llama` | `bin`, `host`, `port`, `parallel`, `flash_attn`, `cache_type_k/v`, `batch_size`, `ubatch_size`, `cache_reuse` (default 256), `load_mode`, `poll`, `lazy_mode`, `extra_args` |

### `roles`

| Role | Fields |
| :--- | :--- |
| `main` | `"key"` or `{ model }`. Runs every step with all compute threads and KV slot 0. |
| `advisor` | `model`, `on` (`"ask"`: an `ask_advisor` tool; `"stuck"`: after 2 failed verifications in a row; default both), `max_calls` (3), `max_tokens` (512), `reasoning` (`"high"`), `context_tokens` (4096) |
| any other | `model`, `system_prompt`, `reasoning_effort`, `max_tokens`, `temperature`, `lifeline` (`free_immediately` / `idle_ttl` / `wait_for_user`), `idle_ttl_secs` (same as `wisp.register_role`) |

**How the advisor works:** the small `main` model runs the whole tool loop at full speed. When it calls `ask_advisor`, or verification fails twice in a row, wisp sends the big model a digest of the transcript since its last consultation, plus the question. The advisor's conversation is append-only and cached (`cache_prompt`), so each consultation only prefills what is new. The advice comes back as the tool result, or as an `[advisor]` message. The CLI prints `▸ advisor (asked|stuck)` while it waits, and Lua can observe or rewrite advice with `wisp.on("on_advice", ...)`.

### Supported Backends & Transports
- **`llama_cpp`**: Local or remote `llama-server`. Without `url`, wisp manages one hardware-pinned `llama-server` per model (`wisp server cmd|start|stop|bench [MODEL]`).
- **`ollama`**: Local or remote Ollama (`http://127.0.0.1:11434`).
- **`openai`**: Any OpenAI-compatible server over `http://`, `https://` (TLS via `hyper-rustls`), or `unix://` (vLLM, LM Studio, OpenRouter, LiteLLM, SGLang, llamafile, etc.). Automatically omits `llama-server`-specific payload fields unless `capabilities.send_llama_fields = true`, and adapts `/chat/completions` vs `/v1/chat/completions` when `url` already includes a base path like `/v1`.
- **`mock`**: Deterministic offline mock provider for testing.

---

## Environment Variables (`WISP_*`)

Models and backends are defined only in Lua. Environment variables cover machine policy and paths:

| Variable | Description |
| :--- | :--- |
| `WISP_PROFILE` | Workload profile or custom mode (`daily_driver`, `pure_ai`, `eco`, …) |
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
| `WISP_SESSIONS_DIR` (alias `WISP_DB_PATH`) | Session transcript directory |
