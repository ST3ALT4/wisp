# Universal IDE Bridge Protocol (`wisp-ide` / `--ide-socket`)

`wisp` decouples editor UI, buffer state, diff review, and IDE LSP queries from core agent loops via `wisp-ide::SocketIdeBridge`. Any editor (Neovim, VS Code, Zed, Helix, Emacs) can take part: it listens on a Unix Domain Socket, and `wisp` connects to it.

## Finding the Editor

`wisp run` / `wisp ask` pick the socket in this order:

1. `--ide-socket <path>`
2. `ide.socket` in `init.lua`, or `WISP_IDE_SOCKET` (editors export it to their embedded terminals)
3. **Lockfile discovery:** every `$XDG_RUNTIME_DIR/wisp/ide/*.json` (fallback `$TMPDIR/wisp-ide-$USER/`) of the form
   ```json
   {"socket": "/run/user/1000/wisp-nvim-4242.sock", "cwd": "/home/me/proj", "pid": 4242, "ide_name": "nvim"}
   ```
   Entries whose `pid` is gone or whose socket is missing are skipped. The editor whose `cwd` is the deepest ancestor of the run's cwd wins; ties go to the newest file. So a plain `wisp run` in any tmux pane under the project attaches to the editor open on it.

Editors should write the lockfile when the socket is ready, rewrite it on directory change, and delete it on exit. `ide.adapter = "none"` disables all of this.

## Wire Transport

- **Transport:** Unix Domain Socket (`AF_UNIX`, `SOCK_STREAM`)
- **Framing:** Newline-delimited JSON (NDJSON), max 1 MiB per line
- **Request:** `{"id": <u64>, "method": "<name>", "params": { ... }}\n`
- **Response:** `{"id": <u64>, "ok": true, "result": <value>}\n` or `{"id": <u64>, "ok": false, "error": "<message>"}\n`

## RPC Methods

1. **`handshake`**
   - Params: `{}`
   - Result:
     ```json
     {
       "ide_name": "nvim",
       "capabilities": {
         "diff_review": true,
         "approval_prompt": true,
         "diagnostics": true,
         "buffer_reload": true,
         "events": true
       }
     }
     ```
2. **`fetch_snapshot`**
   - Params: `{}`
   - Result: `wisp_proto::EditorSnapshot` (`ide_name`, `cwd`, `active_file`, `language_id`, `cursor_line`, `cursor_col`, `selection`, `selected_text`, `diagnostics`).
3. **`propose_diff`**
   - Params: `{"file": "<path>", "hunks": [DiffHunk...], "auto_approve": <bool>}`
   - Result: `{"applied": <bool>, "edited": <bool>}`. `edited` = the user changed the proposal before accepting; the editor writes the file itself.
   - wisp waits up to 10 minutes (a human is reviewing).
4. **`request_approval`**
   - Params: `{"kind": "<str>", "summary": "<str>", "detail": "<str>"}`
   - Result: `{"approved": <bool>}` (wait: up to 10 minutes)
5. **`reload_buffers`**
   - Params: `{"files": ["<path>", ...]}`
   - Result: `{"ok": true}`
6. **`lsp_query`**
   - Params: `{"action": "diagnostics"|"definition"|"references"|"hover"|"symbols", "path": "<opt>", "line": <opt u32>, "col": <opt u32>, "max_results": <usize>}`
   - Result: `{"output": "<compact formatted text>"}`

7. **`event`** (only when the handshake declared `"events": true`)
   - Params: one coarse progress event. Token deltas, tool arguments and advice text are never sent.
     - `{"type": "run_started", "session_id", "prompt"}` (prompt cut to 80 chars)
     - `{"type": "tool", "name"}`
     - `{"type": "edit", "file", "applied"}`
     - `{"type": "assistant", "works_as": "thinker"|"worker", "trigger": "ask"|"stuck"|"delegate", "model", "done"}`
     - `{"type": "inference", "model", "tok_s"}`
     - `{"type": "error", "message"}`
     - `{"type": "run_finished", "ok", "steps"?, "error"?}`
   - Result: `{}` (wisp waits at most 1 s and drops events rather than slowing the agent).

## Neovim Client

[`wisp.nvim`](https://github.com/ST3ALT4/wisp.nvim) implements all of the above: lockfile, native diff tabs for `propose_diff`, `vim.ui.select` approvals, LSP queries through attached clients, and `event` → statusline.
