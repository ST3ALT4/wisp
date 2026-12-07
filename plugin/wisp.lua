if vim.g.loaded_wisp_plugin == 1 then
  return
end
vim.g.loaded_wisp_plugin = 1

vim.api.nvim_create_user_command("WispRun", function(opts)
  require("wisp").run(opts.args)
end, {
  nargs = "+",
  desc = "Run the wisp coding agent with live Neovim context",
})

vim.api.nvim_create_user_command("WispHarness", function(opts)
  local fargs = opts.fargs
  local harness = table.remove(fargs, 1)
  local prompt = table.concat(fargs, " ")
  require("wisp").run(prompt, { harness = harness })
end, {
  nargs = "+",
  desc = "Run a named custom Lua harness: :WispHarness <name> <prompt>",
})

vim.api.nvim_create_user_command("WispReload", function()
  require("wisp").reload()
end, {
  desc = "Hot-reload wisp.conf and Lua hooks/harnesses inside wispd",
})

vim.api.nvim_create_user_command("WispChildStatus", function()
  require("wisp").child_status()
end, {
  desc = "Inspect active/waiting child models and managed child servers",
})

vim.api.nvim_create_user_command("WispChildRelease", function(opts)
  require("wisp").child_release(opts.args ~= "" and opts.args or nil)
end, {
  nargs = "?",
  desc = "Release one or all waiting child models back to OS RAM/CPU",
})
