-- docs/examples/text_tools.lua
--
-- Tool calling for models that can't do it natively (no `tools` support in their chat
-- template, or `capabilities = { supports_tools = false }` on the backend). The model is told
-- to write calls as text:
--
--   <tool_call>{"name": "read_file", "arguments": {"path": "src/lib.rs"}}</tool_call>
--
-- and the `on_response` hook turns those blocks into real tool calls. Everything after that is
-- wisp's normal loop: workspace confinement, approvals, undo journal, verify, compaction.
-- Results go back to the model as one user message of
-- `<tool_response name="...">...</tool_response>` blocks, and its own turns stay plain text,
-- so the chat template never sees `tool` roles it doesn't understand.
--
-- Use it from `~/.config/wisp/init.lua`:
--
--   require("text_tools")        -- after copying this file to ~/.config/wisp/lua/text_tools.lua
--
-- It sets `prompt.append`; if you also set `prompt.append` yourself, merge the two texts.
-- Models with native tool calls are left alone: their calls arrive as real tool calls and the
-- hook returns nothing.

local M = {}

M.instructions = [[
You can use tools. To call one, write exactly one block per call:
<tool_call>{"name": "TOOL", "arguments": {...}}</tool_call>
Then stop and wait: results come back as <tool_response name="TOOL">...</tool_response>.
When the task is done, answer without any <tool_call> block.
Tools:
- read_file {"path", "start_line"?, "end_line"?}: read up to 120 numbered lines.
- edit_file {"path", "blocks": [{"search", "replace"}]}: replace exact, unique text.
- write_file {"path", "content"}: create or overwrite a whole file.
- grep_search {"pattern", "path"?}: search file contents.
- find_files {"pattern"?, "path"?}: list files; pattern is a glob like "*.rs" or text.
- run_command {"command"}: run a shell command in the workspace.
- git_status {}, git_diff {}: show working tree changes.]]

-- Decode one call body; returns nil when it is not a usable call.
local function decode_call(body)
  local ok, call = pcall(wisp.json.decode, body)
  if not ok or type(call) ~= "table" or type(call.name) ~= "string" then
    return nil
  end
  local args = call.arguments or call.parameters or {}
  return { name = call.name, arguments = args }
end

-- Every <tool_call>...</tool_call> block in `text`, in order.
function M.parse(text)
  local calls = {}
  for body in text:gmatch("<tool_call>%s*(.-)%s*</tool_call>") do
    local call = decode_call(body)
    if call then
      calls[#calls + 1] = call
    end
  end
  return calls
end

wisp.setup({ prompt = { append = M.instructions } })

wisp.on("on_response", function(turn)
  if turn.native_tool_calls or type(turn.text) ~= "string" then
    return nil
  end
  local calls = M.parse(turn.text)
  if #calls == 0 then
    return nil
  end
  -- Keep the text as written so the model sees its own calls in history.
  return { tool_calls = calls }
end)

return M
