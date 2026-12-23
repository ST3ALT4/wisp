# wisp

A local-first coding agent for the hardware you already have. It reads your CPU and RAM, runs `llama-server` with settings that fit, keeps the prompt cache warm between turns, and lets you program the whole harness in Lua. Its own overhead is milliseconds next to seconds of inference ([benchmarks](docs/BENCHMARKS.md)).

- **CPU-first, GPU-optional.** Threads, context and memory limits come from the detected machine. A GPU is used when `llama-server` sees one, and models on different hardware can run at the same time.
- **Local by default.** Runs GGUF models through `llama-server`, or uses Ollama or any OpenAI-compatible server.
- **Asks first.** Edits and commands need your approval, commands run in a [sandbox](docs/CONFIGURATION.md#command-sandbox) without network, `wisp undo` reverts a run, and transcripts are plain text.
- **Programmable.** Models, roles, tools, hooks and whole agent loops are Lua.

wisp supports **Linux** (x86_64, aarch64). macOS is untested, and Windows is not supported.

## 1. Install

You need a model server: [`llama-server`](https://github.com/ggml-org/llama.cpp) (recommended; wisp runs it for you), [Ollama](https://ollama.com/), or an OpenAI-compatible API. `ripgrep` is optional and makes search faster. `bubblewrap` is optional but recommended: it sandboxes the commands the agent runs. LuaJIT is built in.

Download a binary from the [releases page](https://github.com/ST3ALT4/wisp/releases), or build with Rust 1.89 or newer and a C compiler:

```bash
git clone https://github.com/ST3ALT4/wisp.git
cd wisp
cargo install --path crates/wisp-cli --locked
```

## 2. Set up with your cloud AI

You don't have to learn the config. Let Claude, ChatGPT, Gemini or any other AI write it:

```bash
wisp config prompt | wl-copy       # or: xclip -selection clipboard
```

1. Paste it into your AI and answer its questions. The prompt holds your hardware, your model files and the config rules. wisp sends nothing itself, and leaves out your username and keys.
2. Save the reply as `reply.lua`, read it, and check it:

   ```bash
   wisp config check reply.lua
   ```

   If it reports an error, paste the message back to the AI.
3. Install it:

   ```bash
   mkdir -p ~/.config/wisp && mv reply.lua ~/.config/wisp/init.lua
   wisp doctor
   ```

Using a coding agent such as Claude Code or Codex? Point it at [docs/AI_SETUP.md](docs/AI_SETUP.md).

**Prefer to do it yourself?** `wisp config init` asks three questions. Or write `~/.config/wisp/init.lua` from an example [below](#config-by-hand).

## 3. Use it

```bash
wisp run "Fix the compiler warning in src/lib.rs"   # agent: reads, edits, runs commands, asks first
wisp -t                                             # full-screen terminal UI
wisp chat                                           # the same conversation, line by line
git diff | wisp ask "Write a commit message"        # one answer on stdout, easy to pipe
wisp undo                                           # revert what the last run changed
```

`wisp run --plan` reads and explains without editing. `wisp status` shows loaded models, and `wisp sessions` lists past runs. The background daemon starts by itself; `wisp daemon stop` ends it. The [CLI reference](docs/CLI_REFERENCE.md) has the rest.

## Config by hand

`backends` says where models live, `models` how each one runs, and `roles` who does what.

**A local GGUF**, run by wisp:

```lua
-- ~/.config/wisp/init.lua
wisp.setup({
  backends = { laptop = { dirs = { "~/models" } } },
})
```

**Two models.** The small one does every step and asks the bigger one, here on another machine, when it needs help:

```lua
wisp.setup({
  backends = {
    laptop = { kind = "llama_cpp" },
    tower  = { kind = "llama_cpp", url = "http://my-workstation:8080" },
  },
  models = {
    small = { backend = "laptop", file = "~/models/qwen2.5-coder-3b-q4_k_m.gguf" },
    big   = { backend = "tower", name = "qwen2.5-coder-14b" },
  },
  roles = {
    main = "small",
    assistant = { model = "big", works_as = "thinker", when = { "ask", "stuck" } },
  },
})
```

**Ollama, or an OpenAI-compatible API:**

```lua
wisp.setup({
  backends = {
    ollama = { kind = "ollama", url = "http://127.0.0.1:11434" },
    api = { kind = "openai", url = "https://api.openai.com/v1", api_key_env = "OPENAI_API_KEY" },
  },
  roles = { main = "ollama/qwen2.5-coder:7b" },   -- or "api/<model>"
})
```

`wisp config show` prints what wisp made of it. `wisp server bench` measures the best thread settings for a local model.

## Documentation

- [Configuration](docs/CONFIGURATION.md): every setting
- [CLI reference](docs/CLI_REFERENCE.md): every command
- [Lua guide](docs/LUA_GUIDE.md): hooks, tools, roles and harnesses
- [Architecture](docs/ARCHITECTURE.md), [IDE protocol](docs/IDE_PROTOCOL.md), [benchmarks](docs/BENCHMARKS.md)
- Neovim: [`wisp.nvim`](https://github.com/ST3ALT4/wisp.nvim) adds a chat sidebar and reviews edits in your buffer

## Troubleshooting

- **Backend unreachable:** `wisp server cmd` prints the exact launch line; check that the GGUF path exists or the server URL answers. A server wisp starts logs to `~/.local/state/wisp/llama/<model>.log` (`wisp doctor` prints the path), and a failed start quotes its last lines.
- **The first answer takes long, then wisp says a model hung on the GPU:** set `llama = { load_mode = "none" }` on that model ([details](docs/CONFIGURATION.md#load_mode)).
- **Lua changes not applied:** `wisp daemon reload`. Project `.wisp/*.lua` files run only after `wisp trust <file>`.
- **Broken `init.lua`:** wisp names the file and key and stops; it never falls back to built-in defaults. `wisp config check` tests a fix. A failed `wisp daemon reload` keeps the last good config.
- **RAM or swap pressure:** use `machine = "eco"`, or `after = "unload"` on extra roles.

## Contributing

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The tests run offline. Conventions are in [AGENTS.md](AGENTS.md), and changes in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
