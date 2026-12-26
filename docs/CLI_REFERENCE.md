# CLI Reference

Each command prints a short human view; `--json` prints every field. Behaviour (roles, assistant, reasoning, routing) lives in `init.lua`, not in flags, and extra output such as the run footer comes from Lua ([Lua guide](LUA_GUIDE.md#cli-output)).

```
wisp -t        Open the full-screen terminal UI
wisp ask       One-shot question (pipe context in on stdin)
wisp run       Run the coding agent on a task
wisp chat      Continuous conversation in the terminal
wisp undo      Revert the files a run changed
wisp warm      Prefill main's prompt cache so the first reply starts fast
wisp status    Daemon state and loaded models
wisp doctor    Check hardware, backend and models
wisp config    Create, check, show or locate the config
wisp sessions  List or show past sessions
wisp server    Manage a wisp-run llama-server
wisp trust     Allow a project's .wisp/*.lua file to run
wisp daemon    Start, stop or reload the background daemon
```

Bare `wisp` in a terminal with no config starts first-run setup. The daemon starts automatically when a command needs it.

| Exit status | |
| :--- | :--- |
| 0 | Done |
| 1 | Error; also a `wisp undo` that had to leave some files as they are |
| 2 | `wisp run` stopped before the model was done, for example at the step limit or because its answer was cut off. Bad arguments also exit 2, with a usage message on stderr |
| 130 | Stopped with Ctrl-C |

If `init.lua` is broken, `ask`, `run`, `chat`, `server` and `wisp -t` stop with the error; `doctor` prints its report first, then fails. `wisp config check` tests a fix.

**Global:** `--json` (streaming commands emit one `AgentEvent` per line), `-h`, `-V`. Colors are automatic: on for terminals, off for pipes, `--json`, `TERM=dumb` or `NO_COLOR`.

**Streams:** during `ask` and `run`, stdout carries only the answer, so it is safe to pipe. Tool lines and `wisp.notify` output go to stderr.

---

## `wisp ask [PROMPT...]`

Single-turn answer. Piped stdin (up to 256 KiB) is added as context: wisp reads it to the end, and says so on stderr when that takes more than 2 seconds.

| Flag | |
| :--- | :--- |
| `--model <KEY>` | Use this `models` key (or a model name main's backend serves) as main for this run. An unknown name is an error that lists what exists |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Run in-process |

```bash
cargo test 2>&1 | wisp ask "Explain the failing assertion"
```

## `wisp run [PROMPT...]`

Multi-step agent with tools and verification. Takes the `ask` flags plus:

| Flag | |
| :--- | :--- |
| `--plan` | Read and explain only: edit tools are hidden and only `tools.allow_commands` may run |
| `--max-steps <N>` | Stop after this many steps (default: `agent.max_steps`, else no limit) |
| `--continue <SESSION_ID>` | Continue that session's chat |
| `--compact` | With `--continue`: fold the earlier chat into one summary first |
| `--role <ROLE=MODEL>` | Run `main` or `assistant` on another model ([details](CONFIGURATION.md#switching-models-for-one-run)); repeatable |
| `--assistant <thinker\|worker>` | How the assistant helps for this run |
| `--harness <NAME\|PATH>` | Run a Lua harness or a standalone `.lua` script |
| `--ide-socket <PATH>` | Connect to this editor socket |

Without `--ide-socket`, `run` uses `ide.socket` / `WISP_IDE_SOCKET`, else the editor open on a directory containing yours ([IDE protocol](IDE_PROTOCOL.md#finding-the-editor)). Ctrl-C stops the run; what happened so far is saved for `--continue`.

### `@path` mentions

`@src/lib.rs:42` or `@src/lib.rs:12-30` in a prompt attaches those lines. A bare `@src/lib.rs` attaches only its line count, so the model reads just the range it needs. Up to 8 mentions, 120 lines / 32 KiB each. Links that lead out of the working directory are not followed.

### Approvals

Without an editor, `run` asks in the terminal before each write or command:

```text
→ apply edit? edit_file src/lib.rs (1 hunks)
  @@ -12,1 +12,1 @@
  -    let x = parse(input).unwrap();
  +    let x = parse(input)?;
  [y]es  [n]o  [a]lways allow edits this run >
```

`y` applies it, anything else refuses it, `a` allows every later action of the same kind this run. Ctrl-C stops the run. Keys typed before the question are thrown away. Characters that could hide or reorder text are shown escaped (`\r`, `\x1b`, `\u{202e}`). Answers come from `/dev/tty`, so piped prompts still work. With `--json` or no terminal, edits are skipped and commands refused.

Edits inside `.git` are always asked about, because git runs what is in there (hooks, commands in its config) outside the sandbox.

Rules skip the question:

```lua
wisp.setup({
  tools = {
    allow_commands = { "cargo test*", "git status*" },  -- run without asking
    deny_commands  = { "git push*", "rm -rf *" },        -- never run
  },
})
```

`*` matches anything; deny wins. Allow rules apply only to simple commands: anything with `;`, `&`, `|`, a backtick, `$(`, `>`, `<` or a newline still asks. A deny rule also matches inside a chain (`git push*` stops `cd app && git push`), but is still best effort; approval and the [sandbox](CONFIGURATION.md#command-sandbox) are the real guards. Shell commands never see secret-looking variables (`*_KEY`, `*_TOKEN`, `*SECRET*`, …) unless listed in `tools.keep_env`. For logic, use an `on_approval` hook ([Lua guide](LUA_GUIDE.md#hooks)).

Other clients can opt in with `interactive_approval: true` in the `run` request, then answer each `approval_requested` event on the same connection:

```json
{"id":"r1","version":2,"method":"approval_reply","params":{"approval_id":"a1","decision":"allow"}}
```

`decision` is `allow`, `allow_always` or `deny`.

`agent.auto_approve = true` in Lua turns the questions off, for a version-controlled workspace with a working sandbox. The `on_approval` hook still runs then, and its denial blocks the action. The hook is skipped for commands in `tools.allow_commands`, and for tools that your own Lua tools and harnesses call.

## `wisp chat`

Each message is a `wisp run` continuing the previous one, so approvals, `undo`, mentions and session logs work the same. Flags: `--plan`, `--max-steps`, `--continue <ID>`, `--no-daemon`.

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

## `wisp -t` (terminal UI)

A full-screen version of `wisp chat`: transcript, input box, and a status line with the model, plan mode and step. It takes `--continue ID`, `--plan` and `--max-steps N` with the same meaning, and the same `/commands`.

| Key | What it does |
| :--- | :--- |
| `Enter` | Send. Pasted newlines don't send. |
| `Alt-Enter`, `Ctrl-J` | Add a line |
| `PgUp`, `PgDn` | Scroll the transcript |
| `y`, `n`, `a` | Answer an approval: yes, no, or always for this kind in this reply. `Esc` also refuses. Keys typed in the first half second are ignored, so stray typing can't approve anything. |
| `Ctrl-C` | Stop the reply; quit when idle |
| `Ctrl-D` | Quit when the input is empty |

It needs a terminal, has no `--json` mode, and always uses the daemon.

---

## `wisp status [--release [CHILD_ID]]`

Daemon pid, RSS and uptime, plus one line per loaded model. Never starts the daemon. `--release` unloads all child models, or one (`role:fast`).

## `wisp doctor [--no-daemon]`

Host, backend and model in three lines; `--json` adds CPU sets, SIMD, every discovered model and the computed profile.

## `wisp config <init | show | path | prompt | check>`

```bash
wisp config init             # interactive in a terminal
wisp config init --defaults  # no prompts; --force overwrites existing files
wisp config prompt           # a prompt that lets your cloud AI write init.lua
wisp config check            # validate this project's .wisp/init.lua and the installed init.lua
wisp config check reply.lua  # validate a file without installing it (- = stdin)
wisp config show             # resolved machine, models and roles
wisp config path             # config, trust, session and socket paths
```

`init` writes `init.lua`, `plugin/profiles.lua`, `plugin/performance.lua`, `plugin/ui.lua`, and editor completion files (`.luarc.json`, `lua/wisp_meta.lua`, kept current by wisp). Without a terminal nothing is written; wisp runs on defaults.

`prompt` prints the text and contacts no AI service ([AI_SETUP.md](AI_SETUP.md)); on a fresh machine it also writes the default `plugin/` files, which define the machine modes. `check` without a file covers what a run here would load: `.wisp/init.lua` in the current directory, then the installed `init.lua`. A project file is not run until you `wisp trust` it. With a file, only that file is checked. `check` exits non-zero on an error, prints `Warning` for things that will not work yet (an unset API key variable), and `Review` for settings to agree to first (a remote server, `auto_approve`, commands allowed without asking, a sandbox that is off or loosened, access outside the project, secrets passed to commands).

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

`start` fails if the server is already running or stops right away, and then quotes its log. It does not wait for the model to load. `stop` waits until the server is gone, and only ever stops the one that `start` launched.

`bench` measures prefill and decode tok/s for each thread layout and speculation type, then prints a line to paste into `models.<key>` ([method](BENCHMARKS.md#tuning-wisp-server-bench)).

## `wisp trust <PATH>`

Records the SHA-256 of a project `.wisp/*.lua` file so it may run. Changing the file requires trusting it again.

## `wisp daemon <start [--detach] | stop | reload>`

`reload` re-reads all Lua config and plugins and rebuilds backends whose URL changed. Changed models restart in the background; while a run uses the old ones, that waits until the run is done.

`stop` ends running sessions, stops the model servers and returns when they are gone. It works on a daemon of any wisp version.

A run that needs another model waits for the runs that use the loaded ones. If one of them is waiting for an approval, the new run fails at once and names it.

A daemon that wisp starts by itself logs to `daemon.log` in the state directory, or to `<socket>.log` when it uses another socket. The log is replaced at each start. If the daemon cannot start, the error quotes it.

After an upgrade, the next command that needs the daemon replaces the old one, if it is idle and wisp started it in the background. A busy one goes on serving, and so does one that you or a service manager started with `wisp daemon start`; wisp says so on stderr. A daemon too old to say whether it is busy has to be stopped with `wisp daemon stop`. `status`, `daemon stop` and `daemon reload` never replace it.

---

## Built-in tools

`read_file`, `edit_file`, `write_file`, `grep_search` and `run_command` are always offered; the rest fill up to `tools.max_tools`. File tools stay inside the workspace unless `tools.allow_outside_workspace = true`.

| Tool | |
| :--- | :--- |
| `read_file` | A file, or a line range of it, as `N\|text`. One call returns up to an eighth of the context window (`tools.output`), in whole lines, and says where to continue. |
| `edit_file` | `SEARCH/REPLACE` blocks, reviewed in the editor when one is attached |
| `write_file` | Create or atomically overwrite a file |
| `grep_search` | Regex search (ripgrep, else `grep -E`). Shows 40 matches (`max_matches`, up to 100) and says how many are left out and in which files |
| `find_files` | Sorted file list by glob or substring, skipping `tools.find_ignore` |
| `lsp_query` | `diagnostics`, `definition`, `references`, `hover`, `symbols` through the editor's LSP |
| `git_status`, `git_diff` | Compact git views |
| `run_command` | Shell command pinned to harness CPUs; process group killed on timeout, with the output so far returned; output cut head+tail to 8 KiB |
