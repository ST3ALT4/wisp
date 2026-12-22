# Changelog

## 0.2.0 - unreleased

First public release. Linux only; macOS is untested.

### Added
- `wisp config prompt` prints a prompt with your hardware and models, so your own cloud AI can write `init.lua`. wisp sends nothing itself.
- `wisp config check [FILE]` validates an `init.lua` without installing it.
- `wisp -t` opens a full-screen terminal UI for chatting with the agent.
- The setup wizard offers the cloud-AI route first.

### Fixed
- The generated starter config was rejected by wisp and silently replaced with defaults.
- A README example with an `assistant` role was missing the required `when`.
- A local model without `preload` now starts at its first request, as documented. Before, `ask` and `run` failed to connect. The same goes for a local `assistant` without `after`.
- `wisp doctor` says that such a model starts on first use instead of calling it unreachable.
- Errors in `init.lua` name the script and line, without positions from wisp's own Lua files.
- wisp builds with Rust 1.89 again; a dependency had come to need 1.95.

### Changed
- `ask`, `run`, `chat` and `server` stop on a broken `init.lua` instead of running with defaults. `doctor` still reports, then exits with an error.
- With no model set up, errors name the command to run next.
- Cancelling the first-run wizard ends the command.
