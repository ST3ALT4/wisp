-- docs/examples/router.lua
--
-- Routing and compaction policy written in Lua. wisp's Rust core only provides the
-- mechanisms (roles, providers, on-demand servers, `after` policies); everything below is policy
-- you can copy into `~/.config/wisp/init.lua` (or `require` it from there) and change.
--
-- It needs two roles. `fast` is an ordinary custom role: any `models` key on any backend.
--
--   wisp.setup({
--     backends = { laptop = { dirs = { "~/models" } } },  -- holds a 3b and a 0.5b GGUF
--     models = {
--       ["0.5b"] = { placement = "side" },               -- tune by any unique part of the file name
--     },
--     roles = {
--       main = "coder-3b",
--       fast = { model = "0.5b", reasoning_effort = "off", after = "keep_warm", keep_warm_secs = 120 },
--     },
--   })
--
-- The 0.5b model is not used by `main`, so it is not loaded at start: wisp starts its
-- llama-server on the first turn routed to `fast` (on the reserved "side" core) and, per
-- `after = "keep_warm"`, stops it after 120 s idle.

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

-- 3. Compaction: keep wisp's deterministic digest (files, commands, problems) and let `fast`
--    add notes on top. `agent = { compaction_summarizer = "fast" }` does the same without a
--    hook; this shows how to customize the prompt.
wisp.on("on_compact", function(ev)
  local parts = {}
  for _, m in ipairs(ev.messages) do
    if m.role == "assistant" and m.content ~= "" then
      parts[#parts + 1] = "- " .. m.content:sub(1, 400)
    end
  end
  local ok, res = pcall(wisp.infer, {
    role = "fast",
    reasoning_effort = "off",
    sampling = { max_tokens = 256 },
    messages = {
      { role = "system", content = "Given an agent's recorded facts and recent messages, write at most 5 terse bullets: decisions, current plan, what is left. Do not repeat files or commands." },
      { role = "user", content = ev.digest .. "\n\nRecent agent messages:\n" .. table.concat(parts, "\n") },
    },
  })
  if ok and res and res.text and res.text ~= "" then
    return { summary = ev.digest .. "\nNotes:\n" .. res.text }
  end
  return nil -- keep wisp's deterministic digest
end)

return M
