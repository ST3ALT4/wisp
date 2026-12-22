# `wisp` CLI Reference

The CLI is deliberately small. Each command prints a short human view; `--json` prints every field. Anything beyond that, such as telemetry footers, routing notes, or child-model chatter, is rendered by your Lua config (see [LUA_GUIDE.md](LUA_GUIDE.md#cli-output-is-yours-lua-ui)). Behaviour such as roles, the assistant, reasoning effort, and how long child models stay loaded is set in `init.lua`.

```
wisp -t        Open the full-screen terminal UI
wisp ask       Ask a one-shot question (pipe context in on stdin)
wisp run       Run the coding agent on a task
wisp chat      Chat with the agent, line by line
wisp status    Show whether the daemon is up and which child models are loaded
wisp doctor    Check hardware, backend, and models
wisp config    Create, show, or locate the config
wisp sessions  List or show past sessions
wisp server    Manage a local llama-server
wisp trust     Allow a project's .wisp/*.lua script to run
wisp undo      Revert the files a run changed
wisp daemon    Start, stop, or reload the background daemon
```

The daemon (`wispd`) starts automatically on the first `ask`, `run`, `chat`, `doctor`, or `wisp -t`.

If `init.lua` is broken, `ask`, `run`, `chat`, `server` and `wisp -t` stop with the error; `doctor` prints its report first, then fails. `wisp config check` tests a fix.

---

## Global Options

- `--json`: print JSON instead of the human view. Streaming commands (`ask`, `run`) emit one `AgentEvent` per line.
- `--color <auto|always|never>`: control colors (`auto` honors `NO_COLOR`).
- `-h, --help` / `-V, --version`.

**Streams:** during `ask` and `run`, stdout carries only the answer, so it is safe to pipe. Tool and edit lines, plus anything your Lua prints with `wisp.notify`, go to stderr.

---

## `wisp ask [PROMPT...]`

Single-turn answer. Piped stdin (up to 256 KiB) is added as context.

| Flag | Description |
| :--- | :--- |
| `--model <KEY>` | Use this `models` key (or a model name main's backend serves) as main for this run. An unknown name is an error that lists what exists |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Run in-process without the daemon |

```bash
git diff | wisp ask "Draft a concise commit message"
cargo test 2>&1 | wisp ask "Explain the failing assertion"
```

---

## `wisp run [PROMPT...]`

Multi-step coding agent with tools, KV prefix caching, and verification.

| Flag | Description |
| :--- | :--- |
| `--model <KEY>` | Use this `models` key (or a model name main's backend serves) as main for this run. An unknown name is an error that lists what exists |
| `--harness <NAME\|PATH>` | Run a Lua harness (`wisp.register_harness`) or a standalone `.lua` script (allow a script once with `wisp trust <path>`) |
| `--ide-socket <PATH>` | Connect to an editor bridge ([IDE_PROTOCOL.md](IDE_PROTOCOL.md)) |
| `--auto-approve` | Apply every edit and run every shell command without asking. `tools.deny_commands` and a denial from `on_approval` still refuse. Other commands are **not** filtered, so use it only in a disposable or version-controlled workspace |
| `--max-steps <1..24>` | Stop after this many agent steps |
| `--plan` | Plan mode: read and explain only. Edit tools are hidden and refused; only `tools.allow_commands` may run |
| `--no-stdin` | Ignore piped stdin |
| `--no-daemon` | Run in-process without the daemon |

```bash
wisp run "Fix the clippy warning in src/lib.rs"
wisp run --auto-approve --max-steps 6 "Add unit tests for parse_config"
wisp run --harness quick_ask "Summarize README.md"
```

Models, roles (`main`, `assistant`, custom roles), routing and reasoning are configured in `init.lua`.

---

### `@path:L-R` mentions (`ask` and `run`)

`@src/lib.rs:42` or `@src/lib.rs:12-30` in a prompt attaches exactly those lines (relative to the current directory) as a fenced snippet. A bare `@src/lib.rs` stays plain text: whole files are never attached automatically. Up to 8 mentions, 120 lines / 32 KiB each; unknown paths stay plain text. `:WispSend` in Neovim types these for you.

### Editor attachment

`wisp run` connects to an editor automatically: `--ide-socket`, else `WISP_IDE_SOCKET`, else the editor whose lockfile names a directory containing yours ([IDE_PROTOCOL.md](IDE_PROTOCOL.md#finding-the-editor)).

### Approving edits and commands in the terminal

Without an editor to review changes, and without `--auto-approve`, `wisp run` asks in the terminal before each file write or shell command:

```text
→ apply edit? edit_file src/lib.rs (1 hunks)
  --- src/lib.rs
  +++ src/lib.rs
  @@ -12,1 +12,1 @@
  -    let x = parse(input).unwrap();
  +    let x = parse(input)?;
  [y]es  [n]o  [a]lways allow edits this run >
```

- `y` applies this one, `n` (or Enter, or anything else) refuses it, and the model is told so.
- `a` allows this and every later action **of the same kind** (edits, or commands) for the rest of the run.
- Answers are read from `/dev/tty`, so prompting works even when the prompt itself was piped in on stdin.
- There is no prompt with `--json` (scripts can't answer), or when no terminal is attached. Edits are then skipped and commands refused, as before.
- Ctrl-C during a run stops it. What happened so far is saved, so `--continue <id>` picks it up.

Rules in `init.lua` skip the question for commands you always or never want:

```lua
wisp.setup({
  tools = {
    allow_commands = { "cargo test*", "cargo check*", "git status*", "git diff*" },  -- run without asking
    deny_commands  = { "git push*", "rm -rf *" },                                   -- never run, even with --auto-approve
  },
})
```

- `*` matches anything. Deny is checked first.
- An allow rule only applies to a **simple** command. Anything with `;`, `&`, `|`, a backtick, `$(`, `>`, `<` or a newline still asks, so `cargo test; rm -rf ~` can't ride on `cargo test*`.
- A deny rule also matches a command inside a chain: `git push*` stops `cd app && git push`. Deny rules are still best effort (a command can be rephrased); approvals remain the real guard.
- Shell commands never see secret-looking environment variables (`*_KEY`, `*_TOKEN`, `*SECRET*`, `*_PASSWORD`, ...) from wisp's environment. List any your commands need in `tools.keep_env`.

For decisions that need logic, a Lua `on_approval` hook is asked before you are, for both edits and commands:

```lua
wisp.on("on_approval", function(ev)  -- ev = { kind = "edit"|"shell", summary, detail }
  if ev.kind == "edit" and ev.summary:match("%.md ") then return "allow" end      -- docs edits: no prompt
  if ev.kind == "shell" and ev.detail:match("sudo") then
    return { action = "deny", reason = "no sudo" }
  end
  -- return nil to ask as usual
end)
```

With `--auto-approve` the hook still runs: a denial blocks the action, and anything else goes ahead without asking you. It is skipped for commands in `tools.allow_commands`, and for tools that your own Lua tools and harnesses call.

Clients other than the CLI can opt in too: set `interactive_approval: true` in the `run` request, answer each `approval_requested` event (`{ approval_id, kind, summary, detail }`) with `{"id":…,"version":…,"method":"approval_reply","params":{"approval_id":…,"decision":"allow"|"allow_always"|"deny"}}` on the same connection.

---

## `wisp chat [--auto-approve] [--max-steps N] [--continue ID] [--no-daemon]`

A continuous conversation in the terminal. Every message is a normal `wisp run` that continues the previous one, so terminal approvals, `wisp undo`, `AGENTS.md`, `@path:L-R` mentions and the session log all work the same.

```text
wisp chat · /help for commands · Ctrl-D to quit
wisp> why does parse() panic on empty input?
...
wisp> /model qwen-14b
main → qwen-14b (from the next message)
wisp> fix it then
```

| Command | What it does |
| :--- | :--- |
| `/model <model>` or `/model <role>=<model>` | Switch a role's model from the next message. The old model is unloaded, the new one loaded, and the chat so far is folded into a summary first. |
| `/assistant thinker\|worker` | How the assistant helps `main` |
| `/plan` (or `/plan on|off`) | Toggle plan mode: no edits, only allow-listed commands. The prompt shows `plan>` while it is on (`wisp chat --plan` starts in it) |
| `/undo` | Revert the files the last reply changed |
| `/new` | Start a fresh chat |
| `/session` | Show the current session id (use it with `wisp run --continue`) |
| `/exit` | Quit (also Ctrl-D) |

- End a line with `\` to continue the message on the next line.
- **Ctrl-C** while a reply is running stops just that reply; what was said so far is kept and the chat continues from it. At an empty prompt Ctrl-C quits. With `--no-daemon`, Ctrl-C always quits.
- `wisp chat` needs a terminal and has no `--json` mode; scripts use `wisp run`.

---

## `wisp -t` (terminal UI)

A full-screen version of `wisp chat`: transcript, input box, and a status line with the model, plan mode and step. It takes `--continue ID`, `--plan`, `--auto-approve` and `--max-steps N` with the same meaning, and the same `/commands`.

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

One line for the daemon (pid, RSS, uptime) plus one line per loaded child model. Never starts the daemon.

```bash
wisp status
wisp status --release              # unload all child models
wisp status --release role:fast    # stop one on-demand role server
```

---

## `wisp doctor [--no-daemon]`

Three lines: host (cores, free RAM, profile), backend (URL, reachable), and selected model. `wisp --json doctor` prints the full report (CPU sets, SIMD, every discovered model, the adaptive governor).

---

## `wisp config <init | show | path | prompt | check>`

```bash
wisp config init            # interactive setup in a terminal
wisp config init --defaults # write defaults without prompts (--force to overwrite)
wisp config show            # active profile, backend(s), init.lua path
wisp --json config show     # every resolved setting
wisp config prompt          # a prompt that lets your cloud AI write init.lua
wisp config check           # validate this project's .wisp/init.lua and the installed init.lua
wisp config check reply.lua # validate a file without installing it (- = stdin)
wisp config path            # config, Lua, trust, sessions, and socket paths
```

`init` writes `init.lua`, `lua/profiles.lua`, `lua/ui.lua`, `lua/wisp_meta.lua`, and `.luarc.json` under `$XDG_CONFIG_HOME/wisp/`.

`prompt` only prints; wisp contacts no AI service ([AI_SETUP.md](AI_SETUP.md)). `check` without a file covers what a run here would load: `.wisp/init.lua` in the current directory, then the installed `init.lua`. A project file is not run until you `wisp trust` it. With a file, only that file is checked. `check` exits non-zero on an error, prints `Warning` for things that will not work yet (an unset API key variable), and `Review` for settings to agree to first (a remote server, `auto_approve`).

---

## `wisp sessions [list [--search Q] [--limit N] | show ID]`

```bash
wisp sessions --search refactor --limit 10
wisp sessions show <SESSION_ID>
```

---

## `wisp server <cmd | start | stop | bench> [MODEL]`

Manage the `llama-server` for a model wisp loads itself (`models.<key>.file`). `MODEL` is a `models` key; the default is `roles.main`. Each model gets its own socket and pid file.

```bash
wisp server cmd               # exact taskset-pinned launch line
wisp server cmd tiny --raw    # just the shell line, for another managed model
wisp server start small
wisp server stop small
wisp server bench             # thread sweep (llama-bench) + speculative A/B (llama-server)
wisp server bench --quick     # fewer repetitions
wisp --json server bench      # every measurement
```

`bench` prints prefill and decode tok/s for each thread layout (P-cores, P-1, P+E) and each `--spec-type`, then a line to paste into `models.<key>`, for example `threads = 6, threads_batch = 14, speculative = { type = "ngram-mod" }`. Speculation is only suggested if it beats `none` by at least 5%.

---

## `wisp trust <PATH>`

Record the SHA-256 of a project `.wisp/*.lua` file so it is allowed to run.

---

## `wisp undo [SESSION_ID] [--dry-run] [--force]`

Revert every file a run wrote, newest first. Without an id it picks the newest run in the current directory that still has edits to undo.

```bash
wisp undo --dry-run      # show what would be restored or removed
wisp undo                # undo the last run here
wisp undo 3f2a… --force  # a specific session, even over later changes
```

- Every write (auto-approved, approved in the terminal, or applied by your editor) is journaled in `<session>.undo.jsonl` next to the session log, with the file's previous contents.
- Files the run **created** are deleted; edited files get their previous contents back.
- A file you changed after wisp wrote it is left alone and listed as *changed since*. Older writes to that file are kept too, so your edits are never overwritten by an intermediate state. `--force` reverts it anyway.
- After a complete undo the journal is retired (`.undone.jsonl`), so the same undo cannot run twice. A partial one keeps it, so `--force` can finish later.
- Each `--continue` run is its own session; undo them one at a time, newest first.
- Previous contents larger than 8 MiB or not UTF-8 are not kept and are reported as *not kept*.

---

## `wisp daemon <start [--detach] | stop | reload>`

```bash
wisp daemon start --detach  # usually unnecessary: ask/run/doctor auto-start it
wisp daemon reload          # re-read init.lua + lua/*.lua, rebuild backends if URLs changed
wisp daemon stop
```

---

## Built-In Agent Tools

`wisp run` always offers the five core tools (`read_file`, `edit_file`, `write_file`, `grep_search`, `run_command`) and adds optional ones up to `profile.max_tools_exposed` (filter them with `wisp.setup({ tools = ... })`). File tools are confined to the workspace unless `tools.allow_outside_workspace = true`:

- **`read_file`**: up to 120 lines per call (`path`, optional `start_line`, `end_line`); says where to continue when the file is longer.
- **`edit_file`**: targeted `SEARCH/REPLACE` blocks, via the connected IDE's diff review when available.
- **`write_file`**: create or atomically overwrite a file.
- **`grep_search`**: bounded workspace regex search (ripgrep; without it `grep -E`, skipping `tools.find_ignore` dirs; a literal substring walk as the last resort).
- **`find_files`**: list workspace files in sorted order (reporting how many were cut), filtered by a glob (`*.rs`, `src/**/mod.rs`; `*` stays in one directory, `**` crosses them) or a plain substring, skipping the `tools.find_ignore` dirs (none unless set, e.g. `.git`, `target`, `node_modules`).
- **`lsp_query`**: `diagnostics`, `definition`, `references`, `hover`, `symbols` through the IDE's LSP.
- **`git_status`** / **`git_diff`**: compact, bounded git views.
- **`run_command`**: shell commands pinned to harness CPUs (timeout up to 300 s; on timeout the whole process group is killed), output truncated head+tail to 8 KiB.
