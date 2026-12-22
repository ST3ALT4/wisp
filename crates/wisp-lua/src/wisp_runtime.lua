---@diagnostic disable: duplicate-set-field, inject-field
-- wisp_runtime.lua: lightweight NDJSON worker & Host SDK for wisp-lua (LuaJIT / Lua 5.1+)
local json = {}

local function escape_str(s)
  local map = { ['"'] = '\\"', ['\\'] = '\\\\', ['\b'] = '\\b', ['\f'] = '\\f', ['\n'] = '\\n', ['\r'] = '\\r', ['\t'] = '\\t' }
  return '"' .. s:gsub('[\\"%c]', function(c)
    return map[c] or string.format('\\u%04x', string.byte(c))
  end) .. '"'
end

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

function json.encode(val)
  local tv = type(val)
  if val == nil then return "null" end
  if tv == "boolean" then return val and "true" or "false" end
  if tv == "number" then
    if val ~= val or val == math.huge or val == -math.huge then return "null" end
    return tostring(val)
  end
  if tv == "string" then return escape_str(val) end
  if tv == "table" then
    local mt = getmetatable(val)
    if mt and mt.__is_array then
      local parts = {}
      for i = 1, #val do parts[i] = json.encode(val[i]) end
      return "[" .. table.concat(parts, ",") .. "]"
    end
    local arr, n = is_array(val)
    if arr then
      local parts = {}
      for i = 1, n do parts[i] = json.encode(val[i]) end
      return "[" .. table.concat(parts, ",") .. "]"
    else
      local parts = {}
      for k, v in pairs(val) do
        if type(k) == "string" or type(k) == "number" then
          parts[#parts + 1] = escape_str(tostring(k)) .. ":" .. json.encode(v)
        end
      end
      return "{" .. table.concat(parts, ",") .. "}"
    end
  end
  return "null"
end

-- UTF-8 bytes for a code point (a lone surrogate becomes U+FFFD).
local function utf8_char(code)
  if code >= 0xD800 and code <= 0xDFFF then code = 0xFFFD end
  if code < 0x80 then return string.char(code) end
  if code < 0x800 then
    return string.char(0xC0 + math.floor(code / 0x40), 0x80 + code % 0x40)
  end
  if code < 0x10000 then
    return string.char(0xE0 + math.floor(code / 0x1000), 0x80 + math.floor(code / 0x40) % 0x40,
      0x80 + code % 0x40)
  end
  return string.char(0xF0 + math.floor(code / 0x40000), 0x80 + math.floor(code / 0x1000) % 0x40,
    0x80 + math.floor(code / 0x40) % 0x40, 0x80 + code % 0x40)
end

do
  local pos, str, len
  local function skip_ws()
    while pos <= len do
      local b = str:byte(pos)
      if b == 32 or b == 9 or b == 10 or b == 13 then pos = pos + 1 else break end
    end
  end

  local parse_val

  local function parse_str()
    pos = pos + 1
    local out = {}
    while pos <= len do
      local hit = str:find('["\\]', pos)
      if not hit then error("unterminated JSON string", 0) end
      if hit > pos then
        out[#out + 1] = str:sub(pos, hit - 1)
      end
      local c = str:sub(hit, hit)
      if c == '"' then
        pos = hit + 1
        return table.concat(out)
      end
      -- Backslash escape
      local esc_pos = hit + 1
      if esc_pos > len then error("unterminated JSON escape", 0) end
      local esc = str:sub(esc_pos, esc_pos)
      if esc == '"' then out[#out + 1] = '"'
      elseif esc == '\\' then out[#out + 1] = '\\'
      elseif esc == '/' then out[#out + 1] = '/'
      elseif esc == 'b' then out[#out + 1] = '\b'
      elseif esc == 'f' then out[#out + 1] = '\f'
      elseif esc == 'n' then out[#out + 1] = '\n'
      elseif esc == 'r' then out[#out + 1] = '\r'
      elseif esc == 't' then out[#out + 1] = '\t'
      elseif esc == 'u' then
        local code = tonumber(str:sub(esc_pos + 1, esc_pos + 4), 16)
        if not code then error("invalid \\u escape at " .. esc_pos, 0) end
        esc_pos = esc_pos + 4
        -- A high surrogate followed by a low one encodes a code point above U+FFFF.
        if code >= 0xD800 and code <= 0xDBFF and str:sub(esc_pos + 1, esc_pos + 2) == "\\u" then
          local low = tonumber(str:sub(esc_pos + 3, esc_pos + 6), 16)
          if low and low >= 0xDC00 and low <= 0xDFFF then
            code = 0x10000 + (code - 0xD800) * 0x400 + (low - 0xDC00)
            esc_pos = esc_pos + 6
          end
        end
        out[#out + 1] = utf8_char(code)
      else
        out[#out + 1] = esc
      end
      pos = esc_pos + 1
    end
    error("unterminated JSON string", 0)
  end

  local function parse_num()
    local s, e = str:find("^-?%d+%.?%d*[eE]?[+-]?%d*", pos)
    if not s then error("invalid number at " .. pos, 0) end
    local num = tonumber(str:sub(s, e))
    pos = e + 1
    return num
  end

  local function parse_arr()
    pos = pos + 1
    local out = setmetatable({}, { __is_array = true })
    skip_ws()
    if str:sub(pos, pos) == ']' then pos = pos + 1; return out end
    while true do
      out[#out + 1] = parse_val()
      skip_ws()
      local ch = str:sub(pos, pos)
      if ch == ']' then pos = pos + 1; return out end
      if ch ~= ',' then error("expected ',' or ']' at " .. pos, 0) end
      pos = pos + 1
    end
  end

  local function parse_obj()
    pos = pos + 1
    local out = {}
    skip_ws()
    if str:sub(pos, pos) == '}' then pos = pos + 1; return out end
    while true do
      skip_ws()
      if str:sub(pos, pos) ~= '"' then error("expected object key at " .. pos, 0) end
      local k = parse_str()
      skip_ws()
      if str:sub(pos, pos) ~= ':' then error("expected ':' at " .. pos, 0) end
      pos = pos + 1
      out[k] = parse_val()
      skip_ws()
      local ch = str:sub(pos, pos)
      if ch == '}' then pos = pos + 1; return out end
      if ch ~= ',' then error("expected ',' or '}' at " .. pos, 0) end
      pos = pos + 1
    end
  end

  parse_val = function()
    skip_ws()
    local ch = str:sub(pos, pos)
    if ch == '"' then return parse_str()
    elseif ch == '{' then return parse_obj()
    elseif ch == '[' then return parse_arr()
    elseif ch == 't' and str:sub(pos, pos + 3) == 'true' then pos = pos + 4; return true
    elseif ch == 'f' and str:sub(pos, pos + 4) == 'false' then pos = pos + 5; return false
    elseif ch == 'n' and str:sub(pos, pos + 3) == 'null' then pos = pos + 4; return nil
    else return parse_num() end
  end

  function json.decode(raw)
    str = raw
    len = #raw
    pos = 1
    return parse_val()
  end
end

-- Host SDK & registry state
local base_package_path = package.path
local base_loaded = {}
for k, _ in pairs(package.loaded) do
  base_loaded[k] = true
end

local state = {
  config_overrides = {},
  hooks = {},
  tools = {},
  harnesses = {},
  roles = {},
  modes = {},
  sys_info = {},
  in_load = false,
  next_rpc_id = 1,
  -- Quotas come only from the host's `load` request; scripts cannot change them.
  max_instructions = 0,
  max_memory_kib = 0,
  -- Trust-verified workspace sources (path -> text) and the dirs they must come from.
  sources = {},
  locked_dirs = {},
}

local function send_msg(tbl)
  io.stdout:write(json.encode(tbl) .. "\n")
  io.stdout:flush()
end

local function host_rpc(method, params)
  local id = state.next_rpc_id
  state.next_rpc_id = id + 1
  send_msg({ sdk_rpc = id, method = method, params = params or {} })
  local line = io.stdin:read("*l")
  if not line then
    error("host closed Lua worker pipe during SDK call: " .. method, 0)
  end
  local reply = json.decode(line)
  if not reply or not reply.ok then
    error(reply and reply.error or ("SDK call failed: " .. method), 0)
  end
  return reply.result
end

local function run_with_quota(use_quota, fn, ...)
  if use_quota and state.max_instructions > 0 then
    debug.sethook(function()
      error("Lua instruction quota exceeded", 0)
    end, "", state.max_instructions)
  end
  local ok, res = pcall(fn, ...)
  if use_quota then
    debug.sethook()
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

-- Public `wisp` Lua API exposed to init.lua and custom harnesses
wisp = {
  json = json,
  setup = function(opts)
    if type(opts) ~= "table" then return end
    for k, v in pairs(opts) do
      if k == "modes" and type(v) == "table" then
        local sys = state.in_load and state.sys_info or host_rpc("sys_info", {})
        for mname, mspec in pairs(v) do
          local resolved = type(mspec) == "function" and mspec(sys) or mspec
          if type(resolved) == "table" then
            if type(state.modes[mname]) == "table" then
              deep_merge(state.modes[mname], resolved)
            else
              state.modes[mname] = resolved
            end
          end
        end
      elseif type(state.config_overrides[k]) == "table" and type(v) == "table" and not is_array(state.config_overrides[k]) and not is_array(v) then
        deep_merge(state.config_overrides[k], v)
      else
        state.config_overrides[k] = v
      end
    end
  end,
  on = function(event_name, fn)
    if type(event_name) ~= "string" or type(fn) ~= "function" then
      error("wisp.on(event_name, fn) requires string and function", 2)
    end
    state.hooks[event_name] = state.hooks[event_name] or {}
    table.insert(state.hooks[event_name], fn)
  end,
  register_tool = function(spec)
    if type(spec) ~= "table" or type(spec.name) ~= "string" or type(spec.execute) ~= "function" then
      error("wisp.register_tool requires { name, execute, ... }", 2)
    end
    state.tools[spec.name] = spec
  end,
  register_harness = function(name, spec)
    if type(name) ~= "string" or type(spec) ~= "table" or type(spec.run) ~= "function" then
      error("wisp.register_harness(name, { run = fn }) requires name and run function", 2)
    end
    state.harnesses[name] = {
      name = name,
      description = spec.description or "",
      run = spec.run,
    }
  end,
  register_role = function(name, spec)
    if type(name) ~= "string" or type(spec) ~= "table" then
      error("wisp.register_role(name, spec) requires name string and table", 2)
    end
    state.roles[name] = spec
  end,
  register_mode = function(name, spec_or_fn)
    if type(name) ~= "string" then
      error("wisp.register_mode(name, spec_or_fn) requires string name", 2)
    end
    local resolved = spec_or_fn
    if type(spec_or_fn) == "function" then
      local sys = state.in_load and state.sys_info or host_rpc("sys_info", {})
      resolved = spec_or_fn(sys)
    end
    if type(resolved) ~= "table" then
      error("wisp.register_mode(name, spec_or_fn) must resolve to a table", 2)
    end
    if type(state.modes[name]) == "table" then
      deep_merge(state.modes[name], resolved)
    else
      state.modes[name] = resolved
    end
  end,
  infer = function(opts)
    return host_rpc("infer", opts or {})
  end,
  tool = function(name, args)
    return host_rpc("tool", { name = name, arguments = args or {} })
  end,
  child = {
    run = function(opts)
      return host_rpc("child_run", opts or {})
    end,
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
    ram_mib = function()
      return host_rpc("ram_mib", {})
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

-- Sandbox for user scripts: config, hooks, tools and harnesses run in this environment, not
-- in the runtime's globals. There is no `io`, `debug`, `package`, `ffi`, `dofile`,
-- `loadfile`, `getfenv`/`setfenv`, and only a harmless subset of `os`. File, shell and
-- network access go through the capability-gated Host SDK (`wisp.*`) instead.
local real_io, real_setfenv, real_loadstring, real_load = io, setfenv, loadstring, load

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
  if src:byte(1) == 27 then
    error("precompiled Lua bytecode is not allowed: " .. tostring(chunkname), 0)
  end
  local fn, err
  if real_setfenv then
    fn, err = real_loadstring(src, chunkname)
    if fn then real_setfenv(fn, sandbox) end
  else
    fn, err = real_load(src, chunkname, "t", sandbox)
  end
  return fn, err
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
  for template in package.path:gmatch("[^;]+") do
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
  "assert", "error", "ipairs", "next", "pairs", "pcall", "xpcall", "select", "tonumber",
  "tostring", "type", "unpack", "rawequal", "rawget", "rawset", "rawlen", "setmetatable",
  "getmetatable",
}) do
  sandbox[name] = _G[name]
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

local function list_metadata()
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
  return {
    config = state.config_overrides,
    hook_count = hook_count,
    registered_hooks = registered_hooks,
    tools = tools,
    harnesses = harnesses,
    roles = state.roles,
    modes = state.modes,
  }
end

local function handle_request(req)
  local op = req.op
  if op == "load" then
    state.config_overrides = {}
    state.hooks = {}
    state.tools = {}
    state.harnesses = {}
    state.roles = {}
    state.modes = {}
    state.sys_info = req.sys_info or {}
    state.in_load = true
    state.max_instructions = tonumber(req.max_instructions) or 0
    state.max_memory_kib = tonumber(req.max_memory_kib) or 0
    for k, _ in pairs(package.loaded) do
      if not base_loaded[k] then
        package.loaded[k] = nil
      end
    end
    for k, _ in pairs(sandbox_loaded) do
      sandbox_loaded[k] = nil
    end
    state.sources = type(req.sources) == "table" and req.sources or {}
    state.locked_dirs = type(req.locked_dirs) == "table" and req.locked_dirs or {}
    if type(req.package_paths) == "table" and #req.package_paths > 0 then
      package.path = table.concat(req.package_paths, ";") .. ";" .. base_package_path
    else
      package.path = base_package_path
    end
    local ok, err = pcall(function()
      for _, path in ipairs(req.scripts or {}) do
        run_with_quota(true, load_script_file, path)
      end
    end)
    state.in_load = false
    if not ok then error(err, 0) end
    return list_metadata()
  elseif op == "call_hook" then
    local list = state.hooks[req.event]
    if not list or #list == 0 then
      return { handled = false }
    end
    -- Every callback sees the event with earlier answers merged in; only what callbacks return
    -- goes back to Rust. A non-table answer ("allow", false) or a denial is final.
    local event, answer = req.payload, nil
    for _, fn in ipairs(list) do
      local out = run_with_quota(true, fn, event)
      if type(out) == "table" then
        answer = answer or {}
        for k, v in pairs(out) do
          answer[k] = v
          if type(event) == "table" then event[k] = v end
        end
        if out.action == "deny" then break end
      elseif out ~= nil then
        answer = out
        break
      end
    end
    return { handled = answer ~= nil, result = answer }
  elseif op == "call_tool" then
    local spec = state.tools[req.name]
    if not spec then
      error("unknown Lua tool: " .. tostring(req.name), 0)
    end
    local res = run_with_quota(true, spec.execute, req.arguments or {}, req.ctx or {})
    return res
  elseif op == "run_harness" then
    local target = req.harness
    local harness = state.harnesses[target]
    if not harness and req.script_path then
      -- Standalone script file returning { run = fn } or registering one harness itself.
      -- `req.source` is the text the host trust-checked, so the file is not read again.
      if req.source then state.sources[req.script_path] = req.source end
      local before = copy_table(state.harnesses)
      local ret = load_file_sandboxed(req.script_path)()
      if type(ret) == "table" and type(ret.run) == "function" then
        harness = ret
      else
        for name, h in pairs(state.harnesses) do
          if before[name] ~= h then harness = h; break end
        end
      end
      state.harnesses = before
      if not harness then
        error(target .. " must return { run = function(ctx) ... end } or call wisp.register_harness", 0)
      end
    end
    if not harness then
      error("unknown Lua harness: " .. tostring(target), 0)
    end
    -- Custom harnesses invoke long-lived SDK calls, so skip instruction sethook here.
    local out = run_with_quota(false, harness.run, req.ctx or {})
    return out or {}
  else
    error("unknown worker op: " .. tostring(op), 0)
  end
end

-- Main NDJSON worker loop
while true do
  local line = io.stdin:read("*l")
  if not line then break end
  if line ~= "" then
    local ok_dec, req = pcall(json.decode, line)
    if not ok_dec then
      send_msg({ done = true, ok = false, error = "invalid JSON request: " .. tostring(req) })
    else
      local ok_run, res = pcall(handle_request, req)
      if ok_run then
        send_msg({ done = true, ok = true, result = res })
      else
        send_msg({ done = true, ok = false, error = tostring(res) })
      end
    end
  end
end
