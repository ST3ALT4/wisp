---@diagnostic disable: duplicate-set-field, inject-field
-- wisp_runtime.lua: Host SDK, sandbox and request handler for the in-process LuaJIT runtime (mlua).
-- Each load gets a Lua state of its own, so nothing a script did survives a reload.

-- Scripts reach the real `string` table through the metatable of every string, and could swap
-- the functions this file relies on. `("x"):upper()` still works.
getmetatable("").__metatable = false
local string_byte = string.byte

-- Host SDK & registry state
local state = {
  config_overrides = {},
  -- From `wisp.defaults`: used where `wisp.setup` sets nothing, whichever file loads first.
  config_defaults = {},
  hooks = {},
  tools = {},
  harnesses = {},
  modes = {},
  -- Notices about hook answers already given since the last load.
  warned = {},
  sys_info = {},
  in_load = false,
  -- Quotas come only from the host's `load` request; scripts cannot change them.
  max_instructions = 0,
  max_memory_kib = 0,
  -- Trust-verified workspace sources (path -> text) and the dirs they must come from.
  sources = {},
  locked_dirs = {},
  -- `?` templates `require` searches: only wisp's own folders, never the current directory.
  package_paths = {},
}

-- Native host functions from Rust (engine.rs). Kept in a local and removed from `_G`, so
-- sandboxed scripts can never reach them directly.
local host = __wisp_host
__wisp_host = nil

-- A table whose keys are exactly 1..n (n >= 1).
local function is_array(t)
  local count = 0
  local max_idx = 0
  for k, _ in pairs(t) do
    if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then
      return false, 0
    end
    if k > max_idx then max_idx = k end
    count = count + 1
  end
  if count == 0 then return false, 0 end
  return max_idx == count, count
end

-- `wisp.json`: encode/decode with Rust's serde_json (same table rules as hook payloads).
local json = { encode = host.json_encode, decode = host.json_decode }

local function host_rpc(method, params)
  return host.rpc(method, params or {})
end

-- `what` names the callback when it runs over the instruction quota; nil = no quota.
local function run_with_quota(what, fn, ...)
  if what and state.max_instructions > 0 then
    host.set_quota(state.max_instructions, what)
  end
  local ok, res = pcall(fn, ...)
  if what then
    host.clear_quota()
  end
  if state.max_memory_kib > 0 and collectgarbage("count") > state.max_memory_kib then
    collectgarbage("collect")
    if collectgarbage("count") > state.max_memory_kib then
      error("Lua memory quota exceeded", 0)
    end
  end
  if not ok then error(res, 0) end
  return res
end

local ide_api = {
  snapshot = function()
    return host_rpc("ide_snapshot", {})
  end,
  propose_diff = function(file, hunks, auto_approve)
    return host_rpc("ide_propose_diff", {
      file = file,
      hunks = hunks or {},
      auto_approve = auto_approve == true,
    })
  end,
  approve = function(kind, summary, detail)
    return host_rpc("ide_approve", {
      kind = kind or "action",
      summary = summary or "",
      detail = detail or "",
    })
  end,
  reload = function(files)
    return host_rpc("ide_reload", { files = files or {} })
  end,
}

local function deep_merge(dst, src)
  for k, v in pairs(src) do
    local dv = dst[k]
    if type(dv) == "table" and type(v) == "table" and not is_array(dv) and not is_array(v) then
      deep_merge(dv, v)
    else
      dst[k] = v
    end
  end
end

-- Settings are merged into copies, so a table a script uses twice is never changed under it.
local function deep_copy(v)
  if type(v) ~= "table" then return v end
  local out = {}
  for k, x in pairs(v) do out[k] = deep_copy(x) end
  -- Decoded JSON arrays are marked by their metatable.
  local mt = getmetatable(v)
  return type(mt) == "table" and setmetatable(out, mt) or out
end

-- Settings with a short form: a plain string stands for a table with one field. Expanding it
-- before merging lets `machine = "max"` and `machine = { max_ctx = 9000 }` add up.
local function expand(where, v, field)
  if type(v) == "string" then return { [field] = v } end
  if type(v) ~= "table" then
    error("wisp.setup: " .. where .. " must be a string or a table, got a " .. type(v), 0)
  end
  return v
end

local function expand_short_forms(opts)
  if opts.machine ~= nil then opts.machine = expand("machine", opts.machine, "preset") end
  if type(opts.roles) == "table" then
    for name, role in pairs(opts.roles) do
      opts.roles[name] = expand("roles." .. tostring(name), role, "model")
    end
  end
  if type(opts.tools) == "table" and opts.tools.sandbox ~= nil then
    opts.tools.sandbox = expand("tools.sandbox", opts.tools.sandbox, "mode")
  end
end

local function add_mode(name, spec_or_fn)
  local spec = spec_or_fn
  if type(spec) == "function" then
    spec = spec(state.in_load and state.sys_info or host_rpc("sys_info", {}))
  end
  if type(spec) ~= "table" then
    error("machine mode \"" .. tostring(name) .. "\" must be a table, or a function returning one", 0)
  end
  state.modes[name] = state.modes[name] or {}
  deep_merge(state.modes[name], deep_copy(spec))
end

-- Refuse misspelled fields in `wisp.register_*` specs (Rust checks the ones it receives).
local function check_fields(where, spec, allowed)
  for k in pairs(spec) do
    local known = false
    for _, a in ipairs(allowed) do known = known or a == k end
    if not known then
      error(where .. ": unknown field `" .. tostring(k) .. "` (use " .. table.concat(allowed, ", ") .. ")", 0)
    end
  end
end

-- Public `wisp` Lua API exposed to init.lua and custom harnesses
wisp = {
  json = json,
  defaults = function(opts)
    if type(opts) ~= "table" then
      error("wisp.defaults expects a table, got " .. type(opts), 2)
    end
    if opts.modes ~= nil or opts.plugins ~= nil then
      error("wisp.defaults: set `modes` and `plugins` with wisp.setup", 2)
    end
    opts = deep_copy(opts)
    expand_short_forms(opts)
    deep_merge(state.config_defaults, opts)
  end,
  setup = function(opts)
    if type(opts) ~= "table" then
      error("wisp.setup expects a table, got " .. type(opts), 2)
    end
    opts = deep_copy(opts)
    expand_short_forms(opts)
    local modes = opts.modes
    opts.modes = nil
    if modes ~= nil then
      if type(modes) ~= "table" then error("wisp.setup: modes must be a table", 2) end
      for name, spec in pairs(modes) do add_mode(name, spec) end
    end
    deep_merge(state.config_overrides, opts)
  end,
  on = function(event_name, fn)
    if type(event_name) ~= "string" or type(fn) ~= "function" then
      error("wisp.on(event_name, fn) requires string and function", 2)
    end
    state.hooks[event_name] = state.hooks[event_name] or {}
    table.insert(state.hooks[event_name], fn)
  end,
  register_tool = function(name, spec)
    if type(name) == "table" then
      error('wisp.register_tool takes the name first: wisp.register_tool("name", { ... })', 2)
    end
    if type(name) ~= "string" or type(spec) ~= "table" or type(spec.execute) ~= "function" then
      error("wisp.register_tool(name, { execute = fn, ... }) requires a name and an execute function", 2)
    end
    check_fields("wisp.register_tool(\"" .. name .. "\")", spec,
      { "description", "parameters", "capability", "execute" })
    state.tools[name] = spec
  end,
  register_harness = function(name, spec)
    if type(name) ~= "string" or type(spec) ~= "table" or type(spec.run) ~= "function" then
      error("wisp.register_harness(name, { run = fn }) requires name and run function", 2)
    end
    check_fields("wisp.register_harness(\"" .. name .. "\")", spec, { "description", "run" })
    state.harnesses[name] = {
      name = name,
      description = spec.description or "",
      run = spec.run,
    }
  end,
  register_mode = function(name, spec_or_fn)
    if type(name) ~= "string" then
      error("wisp.register_mode(name, spec_or_fn) requires string name", 2)
    end
    add_mode(name, spec_or_fn)
  end,
  infer = function(opts)
    return host_rpc("infer", opts or {})
  end,
  tool = function(name, args)
    return host_rpc("tool", { name = name, arguments = args or {} })
  end,
  child = {
    release = function(child_id)
      return host_rpc("child_release", { child_id = child_id })
    end,
    status = function()
      return host_rpc("child_status", {})
    end,
  },
  models = {
    list = function()
      return host_rpc("models_list", {})
    end,
    unload = function(model)
      return host_rpc("models_unload", { model = model })
    end,
  },
  verify = {
    run = function(opts)
      return host_rpc("verify_run", opts or {})
    end,
  },
  http = {
    -- Needs the "net" capability. Returns { body = "...", bytes = n, truncated = bool }.
    get = function(url, opts)
      opts = opts or {}
      return host_rpc("http_get", {
        url = url,
        timeout_secs = opts.timeout_secs,
        max_bytes = opts.max_bytes,
      })
    end,
  },
  config = {
    get = function()
      return host_rpc("config_get", {})
    end,
  },
  ide = ide_api,
  context = {
    truncate = function(text, head, tail, max_bytes)
      -- Omitted sizes fall back to the host's defaults.
      return host_rpc("truncate", { text = text or "", head = head, tail = tail, max_bytes = max_bytes })
    end,
    estimate_tokens = function(messages)
      return host_rpc("estimate_tokens", { messages = messages or {} })
    end,
  },
  sys = {
    info = function()
      if state.in_load then
        return state.sys_info
      end
      return host_rpc("sys_info", {})
    end,
    cpus = function()
      return host_rpc("cpus", {})
    end,
  },
  llama = {
    erase_slot = function(slot_id)
      return host_rpc("erase_slot", { slot_id = slot_id or 0 })
    end,
  },
  emit = function(ev)
    return host_rpc("emit", ev or {})
  end,
  notify = function(text)
    return host_rpc("notify", { text = tostring(text or "") })
  end,
}

-- Functions that are gone say what to use, instead of "attempt to call a nil value".
local function gone(where, names)
  return {
    __index = function(_, k)
      local use = names[k]
      if use then error(where .. "." .. k .. " was removed; use " .. use, 2) end
    end,
  }
end
setmetatable(wisp, gone("wisp", { register_role = "wisp.setup({ roles = { <name> = ... } })" }))
setmetatable(wisp.child, gone("wisp.child", { run = "wisp.infer" }))
setmetatable(wisp.sys, gone("wisp.sys", { ram_mib = "wisp.sys.info().available_ram_mib" }))

-- Sandbox for user scripts: config, hooks, tools and harnesses run in this environment, not
-- in the runtime's globals. There is no `io`, `debug`, `package`, `ffi`, `dofile`,
-- `loadfile`, `getfenv`/`setfenv`, and only a harmless subset of `os`. File, shell and
-- network access go through the capability-gated Host SDK (`wisp.*`) instead.
local real_io, real_load = io, load

-- LuaJIT never runs count hooks inside compiled traces, so with the JIT on a hot loop in a
-- hook would escape the instruction quota and hang the worker. Scripts here are small and
-- mostly wait on host RPCs, so the interpreter costs little.
if jit and jit.off then
  jit.off()
  jit.flush()
end

local function copy_table(t)
  local out = {}
  for k, v in pairs(t) do out[k] = v end
  return out
end

local sandbox_loaded = {}
local sandbox = {}

-- Compile `src` into a function whose globals are the sandbox; refuses precompiled bytecode,
-- which can bypass the Lua verifier.
local function compile_sandboxed(src, chunkname)
  if type(src) ~= "string" then
    error("expected Lua source text", 0)
  end
  if string_byte(src, 1) == 27 then
    error("precompiled Lua bytecode is not allowed: " .. tostring(chunkname), 0)
  end
  return real_load(src, chunkname, "t", sandbox)
end

-- Under a trusted workspace dir, a file may only run from the bytes the host verified.
local function in_locked_dir(path)
  for _, dir in ipairs(state.locked_dirs) do
    if path:sub(1, #dir + 1) == dir .. "/" then return true end
  end
  return false
end

-- Source text for `path`, or nil plus a reason.
local function read_source(path)
  local verified = state.sources[path]
  if verified then return verified end
  if in_locked_dir(path) then return nil, path .. " was not trust-verified" end
  local f, open_err = real_io.open(path, "rb")
  if not f then return nil, open_err end
  local src = f:read("*a")
  f:close()
  return src
end

local function load_file_sandboxed(path)
  local src, read_err = read_source(path)
  if not src then error(read_err, 0) end
  local fn, err = compile_sandboxed(src, "@" .. path)
  if not fn then error(err, 0) end
  return fn
end

local function sandbox_require(name)
  if type(name) ~= "string" then error("require expects a module name", 2) end
  local cached = sandbox_loaded[name]
  if cached ~= nil then return cached end
  local rel = name:gsub("%.", "/")
  for _, template in ipairs(state.package_paths) do
    local candidate = template:gsub("%?", rel)
    if read_source(candidate) then
      local ret = load_file_sandboxed(candidate)(name)
      if ret == nil then ret = true end
      sandbox_loaded[name] = ret
      return ret
    end
  end
  error("module '" .. name .. "' not found in wisp Lua paths", 2)
end

local function sandbox_load(chunk, chunkname)
  if type(chunk) == "function" then
    local parts = {}
    while true do
      local piece = chunk()
      if piece == nil or piece == "" then break end
      parts[#parts + 1] = piece
    end
    chunk = table.concat(parts)
  end
  return compile_sandboxed(chunk, chunkname or "=(load)")
end

for _, name in ipairs({
  "assert", "error", "ipairs", "next", "pairs", "pcall", "select", "tonumber",
  "tostring", "type", "unpack", "rawequal", "rawget", "rawset", "rawlen", "setmetatable",
  "getmetatable",
}) do
  sandbox[name] = _G[name]
end
-- LuaJIT runs an xpcall handler before it leaves the instruction hook that raised the error, and
-- hooks do not fire there: a loop in the handler could never be stopped. Run it afterwards.
sandbox.xpcall = function(fn, handler, ...)
  local function finish(ok, ...)
    if ok then return true, ... end
    local _, res = pcall(handler, (...))
    return false, res
  end
  return finish(pcall(fn, ...))
end
sandbox.string = copy_table(string)
sandbox.table = copy_table(table)
sandbox.math = copy_table(math)
sandbox.coroutine = copy_table(coroutine)
if bit then sandbox.bit = copy_table(bit) end
if utf8 then sandbox.utf8 = copy_table(utf8) end
sandbox.os = {
  time = os.time, clock = os.clock, date = os.date, difftime = os.difftime, getenv = os.getenv,
}
sandbox.require = sandbox_require
sandbox.load = sandbox_load
sandbox.loadstring = sandbox_load
sandbox.collectgarbage = function(opt)
  -- Only queries: stopping or tuning the GC would defeat the memory quota.
  if opt == "count" then return collectgarbage("count") end
  return 0
end
sandbox.print = function(...)
  -- stdout carries the NDJSON protocol; route prints to stderr.
  local parts = {}
  for i = 1, select("#", ...) do parts[i] = tostring((select(i, ...))) end
  real_io.stderr:write(table.concat(parts, "\t") .. "\n")
end
sandbox.wisp = wisp
sandbox._G = sandbox
sandbox._VERSION = _VERSION

local function load_script_file(path)
  local ok, err = pcall(function() return load_file_sandboxed(path)() end)
  if not ok then
    error("failed loading Lua script '" .. path .. "': " .. tostring(err), 0)
  end
end

-- `wisp.setup({ plugins = { <name> = false } })` turns a plugin file off.
local function plugin_enabled(name)
  local off = state.config_overrides.plugins
  return not (type(off) == "table" and off[name] == false)
end

-- A misspelled name in `plugins` would leave that plugin on. Only a warning: a user-wide switch
-- may be for a plugin that some projects have and others do not.
local function plugin_warnings(loaded)
  local warnings = setmetatable({}, { __is_array = true })
  local switches = state.config_overrides.plugins
  if type(switches) ~= "table" then return warnings end
  local have = {}
  for _, plugin in ipairs(loaded) do have[#have + 1] = plugin.name end
  for name in pairs(switches) do
    local found = false
    for _, h in ipairs(have) do found = found or h == name end
    if not found then
      warnings[#warnings + 1] = "plugins." .. tostring(name) .. ": no such plugin (have: "
        .. (#have > 0 and table.concat(have, ", ") or "none") .. ")"
    end
  end
  table.sort(warnings)
  return warnings
end

-- Check what one hook returned; `req.fields` are the keys wisp reads from this event's answer.
-- Hooks that decide about an action (`req.actions`) fail on anything unclear, which refuses the
-- action. Elsewhere an unknown key only gets a notice, once per load.
local function check_answer(req, event, out)
  if type(out) ~= "table" then
    error("the hook returned a " .. type(out) .. "; return a table"
      .. (req.actions and " such as { action = \"deny\", reason = \"...\" }" or "") .. " or nothing", 0)
  end
  if next(out) == nil then return end
  if req.actions then
    local known = false
    for _, a in ipairs(req.actions) do known = known or a == out.action end
    if not known then
      error("the hook returned action = " .. tostring(out.action) .. "; use \""
        .. table.concat(req.actions, "\" or \"") .. "\"", 0)
    end
    if out.action == "modify" and type(out.arguments) ~= "table" then
      error("the hook returned action = modify without an `arguments` table", 0)
    end
  end
  -- `return ev` hands the whole event back.
  if rawequal(out, event) then return end
  for k in pairs(out) do
    local known = false
    for _, f in ipairs(req.fields) do known = known or f == k end
    if not known then
      local text = req.event .. ": unknown field `" .. tostring(k) .. "` in the hook's answer (use "
        .. table.concat(req.fields, ", ") .. ")"
      if req.actions then error(text, 0) end
      if not state.warned[text] then
        state.warned[text] = true
        -- Without a session to show it in there is no `notify`.
        pcall(host_rpc, "notify", { text = "Lua hook " .. text .. "; ignored" })
      end
    end
  end
end

local function list_metadata(plugins)
  local hook_count = 0
  local registered_hooks = setmetatable({}, { __is_array = true })
  for name, list in pairs(state.hooks) do
    if #list > 0 then
      hook_count = hook_count + #list
      registered_hooks[#registered_hooks + 1] = name
    end
  end
  local tools = setmetatable({}, { __is_array = true })
  for name, spec in pairs(state.tools) do
    tools[#tools + 1] = {
      name = name,
      -- Omitted fields take the defaults of `LuaToolDescriptor` on the Rust side.
      description = spec.description,
      capability = spec.capability,
      parameters = spec.parameters,
    }
  end
  local harnesses = setmetatable({}, { __is_array = true })
  for name, h in pairs(state.harnesses) do
    harnesses[#harnesses + 1] = {
      name = name,
      description = h.description or "",
    }
  end
  local config = deep_copy(state.config_defaults)
  deep_merge(config, state.config_overrides)
  return {
    config = config,
    hook_count = hook_count,
    registered_hooks = registered_hooks,
    tools = tools,
    harnesses = harnesses,
    modes = state.modes,
    warnings = plugin_warnings(plugins),
  }
end

-- Load a standalone harness file: `return { run = fn }`, or one that registers a harness itself.
-- What else it registers is dropped again, or it would pile up with every run.
local function load_harness_file(target, path)
  local kept = {}
  for _, key in ipairs({
    "hooks", "tools", "harnesses", "modes", "config_overrides", "config_defaults",
  }) do
    kept[key] = state[key]
    state[key] = copy_table(state[key])
  end
  for event, list in pairs(state.hooks) do state.hooks[event] = copy_table(list) end
  state.modes = deep_copy(state.modes)
  state.config_overrides = deep_copy(state.config_overrides)
  state.config_defaults = deep_copy(state.config_defaults)

  local ok, ret = pcall(function() return load_file_sandboxed(path)() end)
  local harness
  if ok and type(ret) == "table" and type(ret.run) == "function" then
    harness = ret
  elseif ok then
    for name, h in pairs(state.harnesses) do
      if kept.harnesses[name] ~= h then harness = h; break end
    end
  end
  for key, value in pairs(kept) do state[key] = value end
  if not ok then error(ret, 0) end
  if not harness then
    error(target .. " must return { run = function(ctx) ... end } or call wisp.register_harness", 0)
  end
  return harness
end

local function handle_request(req)
  local op = req.op
  if op == "load" then
    state.sys_info = req.sys_info or {}
    state.in_load = true
    state.max_instructions = tonumber(req.max_instructions) or 0
    state.max_memory_kib = tonumber(req.max_memory_kib) or 0
    state.sources = type(req.sources) == "table" and req.sources or {}
    state.locked_dirs = type(req.locked_dirs) == "table" and req.locked_dirs or {}
    state.package_paths = type(req.package_paths) == "table" and req.package_paths or {}
    local ok, err = pcall(function()
      for _, path in ipairs(req.scripts or {}) do
        run_with_quota(path, load_script_file, path)
      end
      -- Plugins run after every init.lua, so their on/off switch is already set.
      for _, plugin in ipairs(req.plugins or {}) do
        if plugin_enabled(plugin.name) then
          run_with_quota(plugin.path, load_script_file, plugin.path)
        end
      end
    end)
    state.in_load = false
    if not ok then error(err, 0) end
    return list_metadata(req.plugins or {})
  elseif op == "call_hook" then
    local list = state.hooks[req.event]
    if not list or #list == 0 then
      return { handled = false }
    end
    -- Every callback sees the event with earlier answers merged in; only what callbacks return
    -- goes back to Rust. A denial is final. Without `fields` nobody reads the answer, so hooks
    -- that only observe may return anything.
    local event, answer = req.payload, nil
    for _, fn in ipairs(list) do
      local out = run_with_quota("the " .. req.event .. " hook", fn, event)
      if out ~= nil and req.fields then
        check_answer(req, event, out)
        answer = answer or {}
        -- "allow" only means "no objection": it does not undo what an earlier hook modified.
        local keep = out.action == "allow" and answer.action == "modify"
        for k, v in pairs(keep and {} or out) do
          for _, m in ipairs(req.merged or {}) do
            if m == k and type(v) == "table" and type(event[k]) == "table" then
              local sum = deep_copy(event[k])
              deep_merge(sum, v)
              v = sum
            end
          end
          answer[k] = v
          -- A copy, so a later hook that edits the event in place does not edit the answer.
          if type(event) == "table" then event[k] = deep_copy(v) end
        end
        if out.action == "deny" then break end
      end
    end
    return { handled = answer ~= nil, result = answer }
  elseif op == "call_tool" then
    local spec = state.tools[req.name]
    if not spec then
      error("unknown Lua tool: " .. tostring(req.name), 0)
    end
    local what = "the Lua tool " .. req.name
    local res = run_with_quota(what, spec.execute, req.arguments or {}, req.ctx or {})
    return res
  elseif op == "run_harness" then
    local target = req.harness
    local harness = state.harnesses[target]
    if not harness and req.script_path then
      -- `req.source` is the text the host trust-checked, so the file is not read again.
      if req.source then state.sources[req.script_path] = req.source end
      harness = load_harness_file(target, req.script_path)
    end
    if not harness then
      error("unknown Lua harness: " .. tostring(target), 0)
    end
    -- A harness is a whole agent loop, so it has no instruction quota. It still stops when its
    -- run is cancelled (engine.rs).
    local out = run_with_quota(nil, harness.run, req.ctx or {})
    return out or {}
  else
    error("unknown worker op: " .. tostring(op), 0)
  end
end

-- Entry point for the host (engine.rs): run one request, never raise.
-- Returns `true, result` or `false, message`.
function __wisp_handle(req)
  local ok, res = pcall(handle_request, req)
  if ok then
    return true, res
  end
  return false, tostring(res)
end
