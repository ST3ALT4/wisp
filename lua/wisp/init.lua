-- wisp.nvim: Neovim client helpers, interactive diff/command approval, and streaming output panel.

local M = {}

M.config = {
  bin = "wisp",
  auto_approve = false,
  split_cmd = "botright vnew",
}

--- Configure the Neovim plugin integration.
---@param opts table|nil
function M.setup(opts)
  M.config = vim.tbl_deep_extend("force", M.config, opts or {})
end

--- Interactive approval callback invoked by `wisp-nvim` before destructive actions.
---@param kind string
---@param summary string
---@param detail string
---@return boolean
function M.on_approval(kind, summary, detail)
  if M.config.auto_approve then
    return true
  end
  local msg = string.format("[wisp %s] %s\n%s", kind or "action", summary or "", detail or "")
  local choice = vim.fn.confirm(msg, "&Approve\n&Deny", 2)
  return choice == 1
end

--- Interactive diff proposal callback invoked by `wisp-nvim` for `edit_file` / `write_file`.
---@param file string
---@param hunks table[]
---@param auto_approve boolean
---@return boolean
function M.on_diff_proposal(file, hunks, auto_approve)
  if not auto_approve and not M.config.auto_approve then
    local msg = string.format("Apply wisp edit to %s (%d hunk(s))?", file, #hunks)
    if vim.fn.confirm(msg, "&Apply\n&Reject", 1) ~= 1 then
      return false
    end
  end

  local target_buf = nil
  for _, b in ipairs(vim.api.nvim_list_bufs()) do
    if vim.api.nvim_buf_is_loaded(b) and vim.api.nvim_buf_get_name(b) == file then
      target_buf = b
      break
    end
  end

  if target_buf == nil then
    target_buf = vim.fn.bufadd(file)
    vim.fn.bufload(target_buf)
  end

  if target_buf == nil or not vim.api.nvim_buf_is_valid(target_buf) then
    return false
  end

  for i = #hunks, 1, -1 do
    local h = hunks[i]
    local start_idx = math.max(0, (h.start_line or 1) - 1)
    local end_idx = start_idx + #(h.old_lines or {})
    vim.api.nvim_buf_set_lines(target_buf, start_idx, end_idx, false, h.new_lines or {})
  end

  vim.api.nvim_buf_call(target_buf, function()
    vim.cmd("silent! write")
  end)
  return true
end

local function open_output_buffer()
  vim.cmd(M.config.split_cmd)
  local buf = vim.api.nvim_get_current_buf()
  vim.bo[buf].buftype = "nofile"
  vim.bo[buf].bufhidden = "wipe"
  vim.bo[buf].swapfile = false
  vim.bo[buf].filetype = "markdown"
  vim.api.nvim_buf_set_name(buf, string.format("wisp://output-%d", buf))
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, {})
  return buf
end

local function append_lines(buf, lines)
  if not vim.api.nvim_buf_is_valid(buf) or #lines == 0 then
    return
  end
  local count = vim.api.nvim_buf_line_count(buf)
  if count == 1 then
    local first = vim.api.nvim_buf_get_lines(buf, 0, 1, false)[1]
    if first == "" then
      vim.api.nvim_buf_set_lines(buf, 0, 1, false, lines)
      return
    end
  end
  vim.api.nvim_buf_set_lines(buf, count, count, false, lines)
end

local function append_stream_text(buf, text)
  if not vim.api.nvim_buf_is_valid(buf) or text == nil or text == "" then
    return
  end
  local parts = vim.split(text, "\n", { plain = true })
  local count = vim.api.nvim_buf_line_count(buf)
  local last_line = vim.api.nvim_buf_get_lines(buf, count - 1, count, false)[1] or ""
  parts[1] = last_line .. parts[1]
  vim.api.nvim_buf_set_lines(buf, count - 1, count, false, parts)
end

local function render_event(buf, ev)
  local kind = ev.type
  if kind == "reasoning_delta" or kind == "token_delta" then
    append_stream_text(buf, ev.text)
  elseif kind == "delegated" then
    append_lines(buf, {
      string.format(
        "[route: %s -> %s (reasoning=%s): %s]",
        ev.role or "?",
        ev.model or "?",
        ev.reasoning or "?",
        ev.reason or ""
      ),
    })
  elseif kind == "tool_call_observed" then
    append_lines(buf, { string.format("[tool] %s", ev.name or "?") })
  elseif kind == "edit_proposed" then
    append_lines(buf, {
      string.format(
        "[edit] %s (%d hunks, applied=%s): %s",
        ev.file or "?",
        ev.hunks or 0,
        tostring(ev.applied),
        ev.summary or ""
      ),
    })
  elseif kind == "tool_result" then
    append_lines(buf, { string.format("[result] %s: %s", ev.name or "?", ev.summary or "") })
  elseif kind == "child_spawned" then
    append_lines(buf, {
      string.format("[child+] %s (%s -> %s)", ev.child_id or "?", ev.role or "?", ev.model or "?"),
    })
  elseif kind == "child_waiting" then
    append_lines(buf, {
      string.format("[child~] %s (%s) waiting (%s)", ev.child_id or "?", ev.model or "?", ev.lifeline or "?"),
    })
  elseif kind == "child_released" then
    append_lines(buf, {
      string.format("[child-] %s (%s) released: %s", ev.child_id or "?", ev.model or "?", ev.reason or ""),
    })
  elseif kind == "memory_pressure" then
    append_lines(buf, {
      string.format(
        "[mem!] %s MiB < %s MiB -> %s",
        tostring(ev.available_ram_mib or "?"),
        tostring(ev.threshold_mib or "?"),
        ev.action_taken or ""
      ),
    })
  elseif kind == "inference_completed" and type(ev.stats) == "table" then
    append_lines(buf, {
      string.format(
        "[stats] prompt=%s gen=%s gen_tps=%.1f",
        tostring(ev.stats.prompt_tokens or 0),
        tostring(ev.stats.predicted_tokens or 0),
        tonumber(ev.stats.gen_tok_per_sec or 0)
      ),
    })
  elseif kind == "session_finished" then
    append_lines(buf, { "[done]" })
  end
end

--- Stream a `wisp run` invocation (and optional Lua harness) into a scratch Neovim split.
---@param prompt string
---@param opts table|nil
function M.run(prompt, opts)
  opts = opts or {}
  local args = { M.config.bin, "--json", "run" }

  local nvim_sock = vim.v.servername
  if nvim_sock and nvim_sock ~= "" then
    table.insert(args, "--nvim-socket")
    table.insert(args, nvim_sock)
  end
  if opts.harness and opts.harness ~= "" then
    table.insert(args, "--harness")
    table.insert(args, opts.harness)
  end
  if opts.mode and opts.mode ~= "" then
    table.insert(args, "--mode")
    table.insert(args, opts.mode)
  end
  if opts.child_lifeline and opts.child_lifeline ~= "" then
    table.insert(args, "--child-lifeline")
    table.insert(args, opts.child_lifeline)
  end
  if opts.auto_approve or M.config.auto_approve then
    table.insert(args, "--auto-approve")
  end
  table.insert(args, prompt)

  local buf = open_output_buffer()
  append_lines(buf, { "# wisp run", "> " .. prompt, "" })

  local partial = ""
  local function process_line(line)
    if line == "" then
      return
    end
    local ok, ev = pcall(vim.json.decode, line)
    if ok and type(ev) == "table" and ev.type ~= nil then
      render_event(buf, ev)
    else
      append_lines(buf, { line })
    end
  end

  vim.fn.jobstart(args, {
    stdout_buffered = false,
    stderr_buffered = true,
    on_stdout = function(_, data)
      if not data or #data == 0 then
        return
      end
      data[1] = partial .. data[1]
      local complete = {}
      for i = 1, #data - 1 do
        table.insert(complete, data[i])
      end
      partial = data[#data]
      if #complete > 0 then
        vim.schedule(function()
          for _, line in ipairs(complete) do
            process_line(line)
          end
        end)
      end
    end,
    on_stderr = function(_, data)
      if not data or #data == 0 then
        return
      end
      vim.schedule(function()
        local non_empty = {}
        for _, line in ipairs(data) do
          if line ~= "" then
            table.insert(non_empty, line)
          end
        end
        append_lines(buf, non_empty)
      end)
    end,
    on_exit = function(_, code)
      local trailing = partial
      partial = ""
      vim.schedule(function()
        if trailing ~= "" then
          process_line(trailing)
        end
        append_lines(buf, { string.format("[wisp exited with %d]", code) })
      end)
    end,
  })
end

--- Reload `wisp.conf` and Lua hooks/harnesses inside the running daemon.
function M.reload()
  local out = vim.fn.system({ M.config.bin, "reload" })
  vim.notify(vim.trim(out), vim.log.levels.INFO)
end

--- Show active/waiting orchestrator child models in the daemon.
function M.child_status()
  local out = vim.fn.system({ M.config.bin, "child", "status" })
  vim.notify(vim.trim(out), vim.log.levels.INFO)
end

--- Release one (`child_id`) or all warm/waiting child models back to the OS.
---@param child_id string|nil
function M.child_release(child_id)
  local cmd = { M.config.bin, "child", "release" }
  if child_id and child_id ~= "" then
    table.insert(cmd, child_id)
  end
  local out = vim.fn.system(cmd)
  vim.notify(vim.trim(out), vim.log.levels.INFO)
end

return M
