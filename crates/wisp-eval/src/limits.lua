do
  local setup, defaults, hide = wisp.setup, wisp.defaults, {}
  local function force()
    local all = {}
    for _, p in ipairs(hide) do all[#all + 1] = p end
    for _, p in ipairs({ {{HIDE}} }) do all[#all + 1] = p end
    setup({
      agent = { auto_approve = true },
      tools = { allow_outside_workspace = false, sandbox = { mode = "required", hide = all } },
    })
  end
  local function wrap(fn)
    return function(opts)
      fn(opts)
      local tools = type(opts) == "table" and opts.tools
      local sandbox = type(tools) == "table" and tools.sandbox
      local paths = type(sandbox) == "table" and sandbox.hide
      for _, p in ipairs(type(paths) == "table" and paths or { paths or nil }) do hide[#hide + 1] = p end
      force()
    end
  end
  wisp.setup, wisp.defaults = wrap(setup), wrap(defaults)
  force()
end
