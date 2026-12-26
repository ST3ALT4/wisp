# Changelog

## 0.2.0 - unreleased

First public release. Linux only; macOS is untested.

### Added
- `wisp config prompt` prints a prompt with your hardware and models, so your own cloud AI can write `init.lua`. wisp sends nothing itself.
- `wisp config check` validates the project's `.wisp/init.lua` and the installed `init.lua`. `wisp config check FILE` validates one file without installing it.
- `wisp -t` opens a full-screen terminal UI for chatting with the agent.
- The setup wizard offers the cloud-AI route first.
- `wisp warm` prefills the prompt cache, so the first reply starts sooner.
- Machine modes and the run footer are plugins in `~/.config/wisp/plugin/` that you can edit or remove.
- A draft model for speculative decoding runs where its model runs, or on the GPU you name in `speculative.device`.
- Output of a model server wisp starts goes to a log file; `wisp doctor` prints its path.

- Commands run in an OS sandbox where `bwrap` works: the host is read-only except the workspace, credentials are hidden, and there is no network. **This changes the default:** commands that download something need `tools.sandbox = { network = true }`, and `tools.sandbox = "off"` turns it off.
- Models run on a GPU when `llama-server` lists one: a dedicated one first, then an integrated one, then the CPU, whichever holds the whole model. `roles.main` picks first. Set `models.<key>.device` (`"auto"`, `"cpu"` or a device id) and `gpu_layers` in Lua. `wisp doctor` shows where each model runs, and a run says when a model did not start on its GPU.
- Models on different hardware (each GPU, the CPU) can answer at the same time; before, all models wisp runs on the main cores took turns. Main goes next when it waits.
- `wisp server bench` warns when other programs keep the machine busy.
- A run has no step limit unless you set one with `agent.max_steps` or `--max-steps`, and any number works. Before, runs stopped after 8 steps and could not go past 24.
- `plugin/performance.lua` holds the choices between speed, KV cache and context (compaction, tool result sizes, what to give up when memory runs short, `llama-server` flags), so you can edit them in Lua. Run `wisp config init` to add it to an existing setup. It turns on `ngram-mod` speculative decoding for models on a dedicated GPU.
- `wisp.defaults` sets values that `init.lua` can override. The hooks `on_server_start` and `on_memory_pressure` decide a model server's flags and what happens under memory pressure.
- The hook `on_prefix` edits the static start of the prompt: system text, project instructions and tool descriptions. `roles.assistant.system_prompt` and `agent.compaction.system_prompt` replace the built-in prompts of the assistant and the summarizer.
- `wisp-eval` (in the repository) measures how many of 30 coding tasks the agent solves.

### Removed
Old names are errors that say what to write instead (only `filetype` is just missing).
- **`concurrency_gate` in a machine mode: use `build_jobs = n`.** `plugin/profiles.lua` from an earlier `wisp config init` sets it, so edit or regenerate that file. The gate never paused builds; it only chose the number of jobs.
- `ide.adapter`: use `ide.enabled = true|false`. `WISP_IDE_ADAPTER` is now `WISP_IDE_ENABLED`.
- `wisp.child.run`: use `wisp.infer`, which now takes `prompt`, `system_prompt`, `child_id`, `after` and `keep_warm_secs`. It uses your `sampling` settings instead of a fixed temperature of 0.3, and the role's or default reasoning effort instead of `"off"`.
- `wisp.register_role`: use `roles.<name>` in `wisp.setup`.
- `capabilities.supports_tools` on a backend: set `supports_tools` on the model.
- `max_tokens` of `wisp.infer`: use `sampling = { max_tokens = n }`.
- `wisp.sys.ram_mib()`: use `wisp.sys.info().available_ram_mib`.
- `filetype` in `on_route` and `wisp.ide.snapshot()`: use `language_id`.

### Fixed
- Security:
  - An edit could be sent outside the workspace by a symlink planted where wisp puts its temporary file.
  - A sandboxed command could point `.git` at a prepared folder, or make a git config a link to a project file, and so run code on your next git command. Such links are now renamed to `*.disabled-by-wisp`. Edits to hooks and config in linked git folders (worktrees, submodules) ask first.
  - Approval prompts show control and invisible characters escaped, so a command cannot hide a part of itself. Keys typed before the question are ignored. Model output can no longer send escape sequences to your terminal; pipes still get the exact text.
  - `require` in Lua no longer searches the current directory or `LUA_PATH`, where a cloned repository could place a module.
  - A Lua script over its instruction limit, or whose run was cancelled, always stops. It could go on in a coroutine or with `pcall`, and block Lua until the daemon was restarted.
  - A failed reload of `init.lua` keeps the previous hooks; it used to remove `on_approval` and `on_tool_call` from runs in progress. An `allow` from one hook no longer undoes the `modify` of an earlier one.
  - `--plan` also stops Lua scripts from writing files and running commands. `wisp.verify.run({ command = ... })` follows `tools.deny_commands` and asks for approval.
  - Editors are found only when they run as your user.
  - `git_diff` no longer sees API keys, and more variable names count as secret (`PGPASSWORD`, `*_PAT`, `TOKEN`).
  - Instruction files and `@mentions` do not follow links out of the project. For an `AGENTS.md` linked from elsewhere, set `tools.allow_outside_workspace`.
- Model servers:
  - Roles on the same model share one server; the first to finish no longer stops it for the others. Two wisp processes no longer load the same model twice.
  - Ollama honours `max_tokens`, `stop`, `min_p`, `repeat_penalty`, `presence_penalty` and `response_format`, which were dropped. Answers may change.
  - Servers on another machine are no longer tuned for this one: no thread count unless you set `threads`, and no context sized by local memory. `backends.<name>.remote = true|false` overrides the detection, e.g. for an SSH tunnel.
  - `exec.ready_timeout_secs` above 300 is honoured. A server that never answers fails after 15 minutes instead of hanging, and connection errors name their cause.
  - Cancelling a run also stops a server that is still reading the prompt.
  - wisp finds a GPU that became available after the daemon started, and older `llama-server` builds that take `-fa` without a value start again.
  - ARM chips whose clusters look like separate sockets use their fast cores. A container at its memory limit counts as short of memory.
  - `wisp server bench` no longer suggests more threads than wisp gives the model cores for.
- Agent:
  - Tool results were credited to the wrong call with Ollama, and compaction could forget edited files.
  - `on_verify` returning `ok = false` without a message, or failing, counts as a failure. Editor warnings from before the run no longer make every check fail.
  - Tool output with few but long lines keeps its end, where the error usually is.
  - A file you save while its approval is open is not overwritten; the edit is refused. When the editor cannot show an edit or has gone, wisp asks in the terminal.
  - Approval previews are a real diff, and `on_approval` gets all of it in `detail`.
  - When the editor refuses an edit, for example because of unsaved changes, wisp no longer writes it to disk anyway with `auto_approve`.
  - An `edit_file` call with several blocks sent an editor the wrong line numbers for the later ones, so Neovim could change the wrong lines.
  - Edits made by Lua tools are verified and reach `on_edit`.
  - Reading a named pipe no longer freezes the daemon, big logs are read in parts, and command timeouts work without a `kill` program.
  - After a compaction, the assistant sees new messages again, and a custom `result_template` no longer makes wisp lose the task. A retry after a context overflow uses the size the server counted.
- Daemon:
  - Sessions are saved as they happen, so `--continue` works after the daemon was stopped or crashed.
  - A client that stops reading (Ctrl-S, a pager) no longer keeps the model from everyone else, and `wisp ask` no longer locks up with a hook that calls `wisp.infer`.
  - A run that waited behind a model switch used the model that had just been unloaded.
  - The daemon answers and can be stopped while it loads a model. `wisp daemon stop` returns when the model servers are gone.
  - After a broken `init.lua` reload, runs report the error until it is fixed, instead of using the old server.
  - One damaged last line no longer makes `wisp undo` fail for the whole session.
- `wisp server start` refuses a second start and says when the server stops at once; `stop` signals only the server it started.
- When the daemon cannot start, the error quotes its log.
- `wisp config check` lists loosened sandbox and approval settings under Review.
- `plugin/` works without an `init.lua`, also in a project's `.wisp`, and `tools.disabled = {}` in a project clears your own list.
- `wisp ask` ignored the project's `.wisp/init.lua`.
- Several `on_server_start` hooks add up their `llama` flags; the last one used to replace the others'. A hook may also `return ev`.
- A Lua harness gets the system prompt of a normal run as `ctx.system`; it had no way to know it.
- A model that hung while `llama-server` copied it from a memory-mapped file to the GPU ended up on the CPU after minutes. wisp notices sooner, loads it without mapping (`load_mode = "none"`) and says so.
- Cloud models without a size in their name (`gpt-5`, `deepseek-chat`) were taken for tiny ones and got 3072 tokens of context and 5 tools. They now get the context the server reports, or 32768 with a notice, and all tools.
- A local model's context followed from free RAM and the model's size class, at most 4096 tokens for small models. It is now the largest that fits where the model runs, by the model's own cost per token, up to 32768 (`max_ctx`).
- `tools.max_tools` was read but had no effect.
- `wisp ask` ignored `prompt.append`.
- A sandboxed command could leave a git hook in a new, nested or replaced repository, which then ran outside the sandbox on your next git command. Such hooks and settings are now disabled, and wisp tells you.
- `git commit` failed in the sandbox when the workspace is a subfolder of the repository, a linked worktree or a submodule.
- `read_file` left out the middle of anything over 65 lines. It now returns whole lines without a gap, as many as fit an eighth of the context window, and says where to continue.
- `grep_search` showed 5 matches per file and did not say there were more. It now says how many are left out and in which files.
- An answer cut off at the context or output token limit counted as finished. The history is now shortened and the model continues once; if that is cut off too, the run says so and ends with `complete: false` in `session_finished`.
- A model that repeats the same tool call with the same result is told after 3 times and stopped after 8 (`agent.stop_repeats`).
- A command that times out returns what it had printed.
- The agent could write files inside `.git`, such as a hook that git later runs outside the sandbox. You are now asked about every such edit, whatever is approved by default.
- After a crash of wisp, its model servers kept their memory and nothing stopped them. They now stop at once, with everything they started, even after `kill -9`. This covers `llama-server` and servers from `exec`. Servers you started yourself, `wisp server start` included, are left alone.
- A split model (`name-00001-of-00003.gguf`) counts with all its files when wisp decides where it fits.
- The memory a model's context takes counts when wisp decides where the model fits. A long context used to be planned onto a GPU that could not hold it.
- A model stuck in a loop no longer writes the same text until its context is full: wisp stops it and says so. `agent.stop_repeats = false` turns that off.
- `wisp doctor` and the next run say when a model needs more RAM than is free.
- A missing or damaged model file is named directly, instead of `taskset` exiting early.
- wisp respects the CPU set, CPU limit and memory limit of a container, and model servers start where `taskset` is missing.
- On ARM chips with several core clusters, cores of different clusters are no longer taken for one core.
- The generated starter config was rejected by wisp and silently replaced with defaults.
- A README example with an `assistant` role was missing the required `when`.
- A local model without `preload` now starts at its first request, as documented. Before, `ask` and `run` failed to connect. The same goes for a local `assistant` without `after`.
- `wisp doctor` says that such a model starts on first use instead of calling it unreachable.
- Errors in `init.lua` name the script and line, without positions from wisp's own Lua files.
- wisp builds with Rust 1.89 again; a dependency had come to need 1.95.
- Models and servers:
  - A reply cut off mid-stream, or an error sent inside the stream, fails the turn instead of passing as a finished answer.
  - `wisp doctor` no longer calls an OpenAI-compatible server reachable when nothing answers.
  - When a model server fails to start, the error includes its last log lines.
  - A reload or model switch waits for runs in progress, and Ctrl-C frees the daemon at once.
- Edits and commands:
  - Edits keep a file's permissions and CRLF line endings.
  - `find_files` and `grep_search` do not follow links out of the project.
  - A command that times out is killed with everything it started.
  - `tools.deny_commands` also matches commands inside a chain: `git push*` stops `cd app && git push`.
  - Session logs are readable only by you.
  - An `on_approval` hook also runs with `agent.auto_approve`, where its denials used to be skipped.
  - `on_approval` is no longer skipped while another session keeps Lua busy; the action waits for its answer.
- Lua:
  - The `on_assistant` hook runs. It never did before.
  - `ctx.max_steps` in a harness is the configured limit; it was 0 without `--max-steps`.
  - A hook that returns nothing no longer changes anything, and several hooks on one event each see the event.
  - Errors in hooks are shown. A failing `on_tool_call` or `on_approval` refuses the action.
  - A role's `system_prompt` is used when `on_route` picks that role.
  - Text returned by a harness is shown even if the harness streamed something first.
- `--model` with a name that neither `init.lua` nor the server knows is an error. Before, some servers answered with another model.
- `wisp.models.unload` in Lua raises an error when the server did not unload the model.
- `wisp sessions show` and `wisp status --release` fail on an unknown id.

### Changed
- **Lua scripts no longer get `fs_write` and `shell` by default**, as documented. List what yours need, e.g. `lua = { capabilities = { "fs_read", "ide_rpc", "infer", "shell" } }`; the error names what is missing. `wisp.ide.propose_diff` also needs `fs_write`, and its `auto_approve` no longer skips your approval.
- `wisp run` exits with 2 when it stopped before the model was done, and `wisp undo` with 1 when it had to leave files as they are.
- A model switch fails at once when a run using the loaded models waits for your approval. Otherwise it waits, and says for which run.
- When a reload changes a model's server, it restarts once no run uses it.
- After an upgrade, wisp replaces its background daemon when that is idle; a busy one goes on, with a note. Coming from an older build, run `wisp daemon stop` once, and `wisp server stop` before upgrading if you started servers that way.
- An edit that matches despite different indentation is indented like the file.
- `wisp.llama.erase_slot` raises an error when the server refuses.
- `wisp-eval` always uses the sandbox and hides its tasks and results from the agent, so older results are not comparable.
- LuaJIT is built in. `luajit` no longer has to be installed.
- A broken `init.lua` stops every command that needs it, instead of running with defaults. `doctor` still reports, then exits with an error.
- Without a terminal, a first run writes no config.
- With no model set up, errors name the command to run next.
- Cancelling the first-run wizard ends the command.
- A short form and a table form of one setting, such as `machine = "max"` and `machine = { max_ctx = 9000 }`, add up. Before, the later one replaced the other.
- Unknown names and out-of-range values in `init.lua`, and unusable `WISP_*` variables, are errors. Before, many were ignored.

### Removed
- `--auto-approve`. wisp asks before edits and commands; `tools.allow_commands` and an `on_approval` hook skip questions you do not need, and `agent.auto_approve` in Lua turns them off.
- Old config names: `profile` and `resources` (now `machine`), `roles.advisor` (`roles.assistant`), `on` (`when`), `lifeline` (`after`), the `on_advice` hook (`on_assistant`) and the `pure_ai` mode (`max`). Using one is an error.
- Names that did not follow one style. Using an old one is an error that names the new one:
  - `gpu` is `device`, with `"cpu"` instead of `"off"`; `roles.assistant.reasoning` is `reasoning_effort`; `preserve_thinking` in `wisp.infer` is `keep_thinking`.
  - Modes: `os_reserved_cores` is `reserve_cores`, `min_avail_ram_mib` is `keep_free_ram_mib`, `max_ctx_cap` is `max_ctx`, as in `machine`.
  - `sandbox` (limits for Lua scripts) is `lua`; `tools.sandbox_*` is `tools.sandbox = { mode, network, write, hide }`; `agent.compaction_*` is `agent.compaction = { trigger_tokens, summarizer, timeout_secs }`.
  - Hooks: `pre_prompt` is `on_prompt`, `pre_tool_call` is `on_tool_call`, `post_edit` is `on_edit`.
  - `wisp.register_tool` takes the name first: `wisp.register_tool(name, { ... })`.
- Hook answers other than a table. `on_approval` takes `{ action = "allow" }` or `{ action = "deny", reason }`; an unclear answer there or in `on_tool_call` refuses the action.
- `--color`. Colors are used in a terminal and never in a pipe; `NO_COLOR` turns them off.
