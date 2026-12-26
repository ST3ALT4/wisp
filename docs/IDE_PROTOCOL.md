# IDE Protocol

An editor takes part in wisp runs by listening on a Unix socket that `wisp` connects to (`wisp-ide::SocketIdeBridge`). Through it the editor reviews diffs, answers approvals, serves LSP queries and receives progress events.

## Finding the Editor

`wisp run`, `wisp chat` and `wisp -t` pick the socket in this order (`wisp ask` does not use the editor):

1. `--ide-socket <path>`
2. `ide.socket` in `init.lua`, or `WISP_IDE_SOCKET` (editors export it to their embedded terminals)
3. **Lockfile discovery:** every `$XDG_RUNTIME_DIR/wisp/ide/*.json` (fallback `$TMPDIR/wisp-ide-$USER/`) of the form
   ```json
   {"socket": "/run/user/1000/wisp-nvim-4242.sock", "cwd": "/home/me/proj", "pid": 4242, "ide_name": "nvim"}
   ```
   Entries whose `pid` is gone or whose socket is missing are skipped. The folder, the lockfile and the process listening on the socket must belong to your user. The editor whose `cwd` is the deepest ancestor of the run's cwd wins; ties go to the newest file. So a plain `wisp run` in any tmux pane under the project attaches to the editor open on it.

Editors should write the lockfile when the socket is ready, rewrite it on directory change, and delete it on exit. `ide.enabled = false` disables all of this.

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
   - `start_line` counts from 1 in the saved file, for every hunk. Check `old_lines` against your buffer, which may have unsaved changes. If they differ, change nothing and answer `ok: false` with the reason; the model gets it. That is final, also with `auto_approve`: wisp does not write the file. Only when the connection is lost or the answer cannot be read does wisp go on without the editor.
   - wisp waits up to 10 minutes (a human is reviewing).
4. **`request_approval`**
   - Params: `{"kind": "<str>", "summary": "<str>", "detail": "<str>"}`
   - Result: `{"approved": <bool>}` (wait: up to 10 minutes)
5. **`reload_buffers`**
   - Params: `{"files": ["<path>", ...]}`
   - Result: `{"ok": true}`
6. **`lsp_query`**
   - Params: `{"action": "diagnostics"|"definition"|"references"|"hover"|"symbols", "path": "<opt>", "line": <opt u32>, "col": <opt u32>, "max_results": <usize>}`. `line` and `col` count from 1.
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

[`wisp.nvim`](https://github.com/ST3ALT4/wisp.nvim) implements all of the above; see its README for usage.
