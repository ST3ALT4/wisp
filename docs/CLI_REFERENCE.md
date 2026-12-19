# CLI Reference

Each command prints a short human view; `--json` prints every field. Behaviour (roles, assistant, reasoning, routing) lives in `init.lua`, not in flags, and extra output such as the run footer comes from Lua ([Lua guide](LUA_GUIDE.md#cli-output)).

```
wisp ask       One-shot question (pipe context in on stdin)
wisp run       Run the coding agent on a task
wisp chat      Continuous conversation in the terminal
wisp undo      Revert the files a run changed
wisp warm      Prefill main's prompt cache so the first reply starts fast
wisp status    Daemon state and loaded models
wisp doctor    Check hardware, backend and models
wisp config    Create, show or locate the config
wisp sessions  List or show past sessions
wisp server    Manage a wisp-run llama-server
wisp trust     Allow a project's .wisp/*.lua file to run
wisp daemon    Start, stop or reload the background daemon
```

Bare `wisp` in a terminal with no config starts first-run setup. The daemon starts automatically when a command needs it.

**Global:** `--json` (streaming commands emit one `AgentEvent` per line), `-h`, `-V`. Colors are automatic: on for terminals, off for pipes, `--json`, `TERM=dumb` or `NO_COLOR`.

**Streams:** during `ask` and `run`, stdout carries only the answer, so it is safe to pipe. Tool lines and `wisp.notify` output go to stderr.

---

## `wisp ask [PROMPT...]`

Single-turn answer. Piped stdin (up to 256 KiB) is added as context.

| Flag | |
| :--- | :--- |
| `--model <MODEL>` | Use this model as main for this run |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Run in-process |

```bash
cargo test 2>&1 | wisp ask "Explain the failing assertion"
```

## `wisp run [PROMPT...]`

Multi-step agent with tools and verification. Takes the `ask` flags plus:

| Flag | |
| :--- | :--- |
| `--auto-approve` | Apply every edit and run every command without asking. Commands are **not** filtered; use only in a version-controlled workspace. |
| `--plan` | Read and explain only: edit tools are hidden and only `tools.allow_commands` may run |
| `--max-steps <1..24>` | Stop after this many steps |
| `--continue <SESSION_ID>` | Continue that session's chat |
| `--compact` | With `--continue`: fold the earlier chat into one summary first |
| `--role <ROLE=MODEL>` | Run `main` or `assistant` on another model ([details](CONFIGURATION.md#switching-models-for-one-run)); repeatable |
| `--assistant <thinker\|worker>` | How the assistant helps for this run |
| `--harness <NAME\|PATH>` | Run a Lua harness or a standalone `.lua` script |
| `--ide-socket <PATH>` | Connect to this editor socket |

Without `--ide-socket`, `run` uses `ide.socket` / `WISP_IDE_SOCKET`, else the editor open on a directory containing yours ([IDE protocol](IDE_PROTOCOL.md#finding-the-editor)). Ctrl-C stops the run; what happened so far is saved for `--continue`.

### `@path` mentions

`@src/lib.rs:42` or `@src/lib.rs:12-30` in a prompt attaches those lines. A bare `@src/lib.rs` attaches only its line count, so the model reads just the range it needs. Up to 8 mentions, 120 lines / 32 KiB each.

### Approvals

Without an editor and without `--auto-approve`, `run` asks in the terminal before each write or command:

```text
→ apply edit? edit_file src/lib.rs (1 hunks)
  @@ -12,1 +12,1 @@
  -    let x = parse(input).unwrap();
  +    let x = parse(input)?;
  [y]es  [n]o  [a]lways allow edits this run >
```

`y` applies it, anything else refuses it, `a` allows every later action of the same kind this run. Answers come from `/dev/tty`, so piped prompts still work. With `--json` or no terminal, edits are skipped and commands refused.

Rules skip the question:

```lua
wisp.setup({
  tools = {
    allow_commands = { "cargo test*", "git status*" },  -- run without asking
    deny_commands  = { "git push*", "rm -rf *" },        -- never run, even with --auto-approve
  },
})
```

`*` matches anything; deny wins. Allow rules apply only to simple commands: anything with `;`, `&`, `|`, a backtick, `$(`, `>`, `<` or a newline still asks. Deny rules are best effort; approval is the real guard. Shell commands never see secret-looking variables (`*_KEY`, `*_TOKEN`, `*SECRET*`, …) unless listed in `tools.keep_env`. For logic, use an `on_approval` hook ([Lua guide](LUA_GUIDE.md#hooks)).

Other clients can opt in with `interactive_approval: true` in the `run` request, then answer each `approval_requested` event on the same connection:

```json
{"id":"r1","version":1,"method":"approval_reply","params":{"approval_id":"a1","decision":"allow"}}
```

`decision` is `allow`, `allow_always` or `deny`.

## `wisp chat`

Each message is a `wisp run` continuing the previous one, so approvals, `undo`, mentions and session logs work the same. Flags: `--auto-approve`, `--plan`, `--max-steps`, `--continue <ID>`, `--no-daemon`.

| Command | |
| :--- | :--- |
| `/model <model>` · `/model <role>=<model>` | Switch a role's model from the next message (the chat is summarized first) |
| `/assistant thinker\|worker` | How the assistant helps |
| `/plan [on\|off]` | Toggle plan mode (prompt shows `plan>`) |
| `/undo` | Revert the last reply's edits |
| `/new` · `/session` · `/exit` | Fresh chat · show session id · quit (also Ctrl-D) |

End a line with `\` to continue it. Ctrl-C stops the running reply; at an empty prompt it quits.

## `wisp undo [SESSION_ID] [--dry-run] [--force]`

Reverts every file a run wrote, newest first; without an id, the newest run here with edits left. Created files are deleted, edited files restored. A file you changed after wisp wrote it is left alone and reported (`--force` reverts it anyway). Each `--continue` run is its own session. Contents over 8 MiB or not UTF-8 are not kept.

## `wisp warm [--status] [--plan] [--role main=MODEL]`

Prefills main's prompt prefix for this directory in the background so the first reply skips it. `wisp chat` and wisp.nvim do this on their own. `--status` reports cold / warming / warm and why it was last cold.

## `wisp status [--release [CHILD_ID]]`

Daemon pid, RSS and uptime, plus one line per loaded model. Never starts the daemon. `--release` unloads all child models, or one (`role:fast`).

## `wisp doctor [--no-daemon]`

Host, backend and model in three lines; `--json` adds CPU sets, SIMD, every discovered model and the computed profile.

## `wisp config <init | show | path>`

```bash
wisp config init             # interactive in a terminal
wisp config init --defaults  # no prompts; --force overwrites existing files
wisp config show             # resolved machine, models and roles
wisp config path             # config, trust, session and socket paths
```

`init` writes `init.lua`, `plugin/profiles.lua`, `plugin/ui.lua`, and editor completion files (`.luarc.json`, `lua/wisp_meta.lua`, kept current by wisp). Without a terminal nothing is written; wisp runs on defaults.

## `wisp sessions [--search Q] [--limit N] | show ID`

Lists recent sessions or prints one transcript (a unique id prefix is enough).

## `wisp server <cmd | start | stop | bench> [MODEL]`

For models wisp runs itself. `MODEL` defaults to `roles.main`.

```bash
wisp server cmd [--raw]   # the exact pinned launch command
wisp server start small
wisp server stop small
wisp server bench [--quick]
```

`bench` measures prefill and decode tok/s for each thread layout and speculation type, then prints a line to paste into `models.<key>` ([method](BENCHMARKS.md#tuning-wisp-server-bench)).

## `wisp trust <PATH>`

Records the SHA-256 of a project `.wisp/*.lua` file so it may run. Changing the file requires trusting it again.

## `wisp daemon <start [--detach] | stop | reload>`

`reload` re-reads all Lua config and plugins and rebuilds backends whose URL changed.

---

## Built-in tools

`read_file`, `edit_file`, `write_file`, `grep_search` and `run_command` are always offered; the rest fill up to `tools.max_tools`. File tools stay inside the workspace unless `tools.allow_outside_workspace = true`.

| Tool | |
| :--- | :--- |
| `read_file` | Up to 120 lines as `N\|text`. Longer files need a range; without one it returns the line count. |
| `edit_file` | `SEARCH/REPLACE` blocks, reviewed in the editor when one is attached |
| `write_file` | Create or atomically overwrite a file |
| `grep_search` | Bounded regex search (ripgrep, else `grep -E`) |
| `find_files` | Sorted file list by glob or substring, skipping `tools.find_ignore` |
| `lsp_query` | `diagnostics`, `definition`, `references`, `hover`, `symbols` through the editor's LSP |
| `git_status`, `git_diff` | Compact git views |
| `run_command` | Shell command pinned to harness CPUs; process group killed on timeout; output cut head+tail to 8 KiB |
