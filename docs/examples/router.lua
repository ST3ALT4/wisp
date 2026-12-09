-- docs/examples/router.lua
--
-- Routing and compaction policy written in Lua. wisp's Rust core only provides the
-- mechanisms (roles, providers, on-demand servers, lifelines); everything below is policy
-- you can copy into `~/.config/wisp/init.lua` (or `require` it from there) and change.
--
-- It needs two roles. `fast` is an ordinary custom role: any `models` key on any backend.
--
--   wisp.setup({
--     models = {
--       small = { file = "~/models/qwen2.5-coder-3b-q4_k_m.gguf" },
--       tiny  = { file = "~/models/qwen2.5-coder-0.5b-q4_k_m.gguf", preload = false, placement = "side" },
--     },
--     roles = {
--       main = "small",
--       fast = { model = "tiny", reasoning_effort = "off", lifeline = "idle_ttl", idle_ttl_secs = 120 },
--     },
--   })
--
-- Because `tiny` is managed and not preloaded, wisp starts its llama-server on the first
-- turn routed to `fast` (on the reserved "side" core) and stops it after 120 s idle.

local M = {}

-- 1. Keyword heuristics: cheap leaf tasks go to `fast`, hard ones get more reasoning.
local LEAF = { "commit message", "summarize", "summarise", "rename", "docstring", "typo" }
local HARD = { "debug", "race", "deadlock", "refactor", "why does", "architecture" }

local function any_match(text, words)
  local lower = text:lower()
  for _, w in ipairs(words) do
    if lower:find(w, 1, true) then
      return true
    end
  end
  return false
end

local function has_role(ev, name)
  for _, r in ipairs(ev.roles or {}) do
    if r == name then
      return true
    end
  end
  return false
end

-- 2. Optional model triage: ask `fast` to classify the prompt, constrained by a GBNF grammar
--    (llama_cpp backends). Costs one tiny inference; set to false to use keywords only.
M.triage = true
local TRIAGE_GRAMMAR = [[root ::= "leaf" | "code" | "hard"]]

local function triage(prompt)
  local ok, res = pcall(wisp.infer, {
    role = "fast",
    reasoning_effort = "off",
    grammar = TRIAGE_GRAMMAR,
    sampling = { temperature = 0, max_tokens = 2 },
    messages = {
      { role = "system", content = "Classify the coding request as leaf, code or hard. Answer with one word." },
      { role = "user", content = prompt },
    },
  })
  if ok and res and res.text then
    return res.text:match("%a+")
  end
  return nil
end

wisp.on("on_route", function(ev)
  -- Only route the first step; repairs stay on main and escalate effort.
  if ev.step > 1 then
    if (ev.repair_attempt or 0) >= 2 then
      return { reasoning_effort = "high" }
    end
    return nil
  end

  local class
  if any_match(ev.prompt, LEAF) then
    class = "leaf"
  elseif any_match(ev.prompt, HARD) then
    class = "hard"
  elseif M.triage and has_role(ev, "fast") then
    class = triage(ev.prompt)
  end

  if class == "leaf" and has_role(ev, "fast") then
    return { role = "fast", reasoning_effort = "off" }
  elseif class == "hard" then
    return { reasoning_effort = "high" }
  end
  return nil -- default: main, low effort
end)

-- 3. Compaction: replace the deterministic digest with a summary written by `fast`.
wisp.on("on_compact", function(ev)
  local parts = {}
  for _, m in ipairs(ev.messages) do
    parts[#parts + 1] = m.role .. ": " .. m.content:sub(1, 600)
  end
  local ok, res = pcall(wisp.infer, {
    role = "fast",
    reasoning_effort = "off",
    sampling = { max_tokens = 256 },
    messages = {
      { role = "system", content = "Summarize this agent transcript: files touched, decisions, open problems. Be terse." },
      { role = "user", content = table.concat(parts, "\n") },
    },
  })
  if ok and res and res.text and res.text ~= "" then
    return { summary = res.text }
  end
  return nil -- keep wisp's deterministic digest
end)

return M
