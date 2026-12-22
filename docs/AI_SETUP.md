# Set up wisp with an AI

`wisp config prompt` prints everything an AI needs to write your config: your hardware, the models it found, the config rules, and examples. wisp contacts no AI service, and the prompt has no API keys, hostname or username.

## With a chat AI (Claude, ChatGPT, Gemini, ...)

1. Copy the prompt: `wisp config prompt | wl-copy` (X11: `| xclip -selection clipboard`).
2. Paste it, and answer the questions.
3. Save the Lua it returns as `reply.lua`, and read it. It is code that wisp will run, in a sandbox.
4. Run `wisp config check reply.lua`. If it fails, paste the message back to the AI. If it lists `Review` lines, make sure you agree with them.
5. Move the file to `~/.config/wisp/init.lua` and run `wisp doctor`.

## With a coding agent (Claude Code, Codex, ...)

Tell it: *"Set up wisp for me by following docs/AI_SETUP.md."*

Steps for the agent:

1. Check that `wisp`, `luajit` (or `lua`) and a model server (`llama-server` or `ollama`) are installed. If one is missing, tell the user the install command for their system and ask before running it. Build wisp with `cargo install --path crates/wisp-cli --locked` from a clone of the repository.
2. Run `wisp config prompt` and follow the instructions it prints. Ask the user its questions; don't guess the answers.
3. Write the result to a temporary file, not to `~/.config/wisp/init.lua`.
4. Run `wisp config check <file>` and fix the file until it passes.
5. Show the user the file, plus any `Warning` and `Review` lines. If `~/.config/wisp/init.lua` exists, say that it will be replaced. Install the file only after they agree, and keep a copy of the old one.
6. Run `wisp doctor`, then `wisp ask "Say hello"`. If a daemon was already running, run `wisp daemon reload` first.

Never put an API key in the config or ask the user to paste one. Use `api_key_env` with the name of an environment variable the user sets.
