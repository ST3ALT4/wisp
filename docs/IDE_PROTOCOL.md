# Universal IDE Bridge Protocol (`wisp-ide` / `--ide-socket`)

`wisp` decouples editor UI, buffer state, diff review, and IDE LSP queries from core agent loops via `wisp-ide::SocketIdeBridge`. Any editor (Neovim, VS Code, Zed, Helix, Emacs) can connect by listening on a Unix Domain Socket and passing `--ide-socket <path>` (or `ide.socket` in `init.lua`).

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
         "buffer_reload": true
       }
     }
     ```
2. **`fetch_snapshot`**
   - Params: `{}`
   - Result: `wisp_proto::EditorSnapshot` (`ide_name`, `cwd`, `active_file`, `language_id`, `cursor_line`, `cursor_col`, `selection`, `selected_text`, `diagnostics`).
3. **`propose_diff`**
   - Params: `{"file": "<path>", "hunks": [DiffHunk...], "auto_approve": <bool>}`
   - Result: `{"applied": <bool>}`
4. **`request_approval`**
   - Params: `{"kind": "<str>", "summary": "<str>", "detail": "<str>"}`
   - Result: `{"approved": <bool>}`
5. **`reload_buffers`**
   - Params: `{"files": ["<path>", ...]}`
   - Result: `{"ok": true}`
6. **`lsp_query`**
   - Params: `{"action": "diagnostics"|"definition"|"references"|"hover"|"symbols", "path": "<opt>", "line": <opt u32>, "col": <opt u32>, "max_results": <usize>}`
   - Result: `{"output": "<compact formatted text>"}`

## Starter Neovim Client

A starter Neovim plugin implementing this protocol lives in the separate `wisp.nvim` repository (e.g., `/home/ani/projects/wisp.nvim`).
