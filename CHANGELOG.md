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
- A draft model for speculative decoding can run on a detected GPU.
- Output of a model server wisp starts goes to a log file; `wisp doctor` prints its path.

### Fixed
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
  - An `on_approval` hook also runs with `--auto-approve`, where its denials used to be skipped.
- Lua:
  - The `on_assistant` hook runs. It never did before.
  - A hook that returns nothing no longer changes anything, and several hooks on one event each see the event.
  - Errors in hooks are shown. A failing `pre_tool_call` or `on_approval` refuses the action.
  - A role's `system_prompt` is used when `on_route` picks that role.
  - Text returned by a harness is shown even if the harness streamed something first.
- `--model` with a name that neither `init.lua` nor the server knows is an error. Before, some servers answered with another model.
- `wisp.models.unload` in Lua raises an error when the server did not unload the model.
- `wisp sessions show` and `wisp status --release` fail on an unknown id.

### Changed
- LuaJIT is built in. `luajit` no longer has to be installed.
- A broken `init.lua` stops every command that needs it, instead of running with defaults. `doctor` still reports, then exits with an error.
- Without a terminal, a first run writes no config.
- With no model set up, errors name the command to run next.
- Cancelling the first-run wizard ends the command.
- Unknown names and out-of-range values in `init.lua`, and unusable `WISP_*` variables, are errors. Before, many were ignored.

### Removed
- Old config names: `profile` and `resources` (now `machine`), `roles.advisor` (`roles.assistant`), `on` (`when`), `lifeline` (`after`), the `on_advice` hook (`on_assistant`) and the `pure_ai` mode (`max`). Using one is an error.
- `--color`. Colors are used in a terminal and never in a pipe; `NO_COLOR` turns them off.
