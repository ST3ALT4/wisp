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
5. **CLI Flags** (`--backend`, `--model`, `--profile`, `--threads`, `--ctx`, etc.)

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
| `pure_ai` | Dedicated AI workstation profile: opens all physical cores, allows up to 85% RAM, and enables `allow` concurrency for parallel subagents. | `85%` | `allow` | All physical cores |
| `eco` | Battery/laptop saver profile: caps threads at 50% of physical cores, limits RAM to 50%, and forces `forbid` concurrency (single-model). | `50%` | `forbid` | 50% physical cores |

You can inspect or customize any profile directly in `~/.config/wisp/lua/profiles.lua`, or override individual fields in `init.lua` via `modes = { daily_driver = { max_ram_pct = 70 } }`.

---

## Unified Backend Configuration (`backend` & `fast_backend`)

Both `backend` (primary `Think` slot) and `fast_backend` (optional `Fast` sidecar/leaf subagent) share the same `BackendConfig` schema:

```lua
wisp.setup({
  profile = "daily_driver",
  backend = {
    kind = "openai", -- "llama_cpp" | "ollama" | "openai" | "mock"
    url = "https://api.openai.com/v1", -- unix://, http://, or https://
    model = "gpt-4o-mini",
    api_key_env = "OPENAI_API_KEY", -- or api_key = "..." (redacted in `wisp config show`)
    headers = { ["HTTP-Referer"] = "https://example.com" },
    paths = { chat = "/chat/completions", models = "/models", health = "/models" },
    capabilities = {
      supports_tools = true,
      send_llama_fields = false,
      send_reasoning_effort = false,
    },
    exec = {
      cmd = "vllm",
      args = { "serve", "Qwen/Qwen2.5-Coder-7B-Instruct", "--port", "8000" },
      auto_start = false,
    },
    llama = {
      model = "/path/to/model.gguf",
      ctx_size = 16384,
      flash_attn = true,
      auto_start = false,
    },
  },
})
```

### Supported Backends & Transports
- **`llama_cpp`**: Local or remote `llama-server`. Defaults to `unix://$XDG_RUNTIME_DIR/wisp-llama.sock` on Linux (or `http://127.0.0.1:8080`). Supports `llama.*` hardware-pinned launch flags (`wisp server cmd|start|stop`).
- **`ollama`**: Local or remote Ollama (`http://127.0.0.1:11434`).
- **`openai`**: Any OpenAI-compatible server over `http://`, `https://` (TLS via `hyper-rustls`), or `unix://` (vLLM, LM Studio, OpenRouter, LiteLLM, SGLang, llamafile, etc.). Automatically omits `llama-server`-specific payload fields unless `capabilities.send_llama_fields = true`, and adapts `/chat/completions` vs `/v1/chat/completions` when `url` already includes a base path like `/v1`.
- **`mock`**: Deterministic offline mock provider for testing.

---

## Environment Variables (`WISP_*`)

| Variable | Description |
| :--- | :--- |
| `WISP_PROFILE` | Workload profile (`daily_driver`, `pure_ai`, `eco`) |
| `WISP_BACKEND` | Primary backend kind (`llama_cpp`, `ollama`, `openai`, `mock`) |
| `WISP_BACKEND_URL` | Primary backend URL (`unix://`, `http://`, `https://`) |
| `WISP_BACKEND_MODEL` | Primary backend model name |
| `WISP_BACKEND_API_KEY` | Primary backend Bearer API key |
| `WISP_FAST_BACKEND` | Fast sidecar backend kind |
| `WISP_FAST_BACKEND_URL` | Fast sidecar backend URL |
| `WISP_FAST_BACKEND_MODEL` | Fast sidecar model name |
| `WISP_FAST_BACKEND_API_KEY` | Fast sidecar Bearer API key |
| `WISP_THINK_MODEL` | Explicit `models.think` override |
| `WISP_FAST_MODEL` | Explicit `models.fast` override |
| `WISP_MODEL_TIER` | Model tier (`auto`, `single`, `dual`) |
| `WISP_WARMUP` | Warmup mode (`auto`, `off`, `on`) |
| `WISP_THREADS` | Inference thread count override |
| `WISP_CTX` | Context window size override |
| `WISP_MAX_RAM_PCT` | Maximum RAM percentage ceiling |
| `WISP_MIN_AVAIL_RAM_MIB` | Minimum available RAM reserve (MiB) |
| `WISP_MAX_SWAP_USED_MIB` | Maximum swap usage before pressure trigger (MiB) |
| `WISP_LUA_INIT` | Override path to `init.lua` |
| `WISP_SOCKET` | Override daemon Unix socket path |
