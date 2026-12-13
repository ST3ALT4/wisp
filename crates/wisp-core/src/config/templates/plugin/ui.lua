-- builtin:ui — what `wisp run` prints beyond the answer itself. Built into wisp and loaded by
-- default; turn it off with `wisp.setup({ extensions = { ui = false } })`, or replace it with
-- your own `~/.config/wisp/lua/ui.lua` (a file of the same name wins over the built-in).
--
-- The CLI keeps its own output minimal: answer tokens on stdout, tool/edit lines on stderr.
-- Everything else (telemetry, routing, child workers, compaction) is yours to show or hide here.
-- `wisp.notify(text)` prints one line on stderr; it never mixes into piped stdout.

-- Compact footer after each `wisp run`: model · steps · time to first token · decode speed.
wisp.on("on_session_end", function(ev)
  local st = ev.stats
  if not st then
    return
  end
  wisp.notify(string.format(
    "%s · %d step%s · ttft %dms · %.1f tok/s",
    st.model, ev.steps, ev.steps == 1 and "" or "s", st.ttft_ms, st.decode_tok_s
  ))
end)

-- More detail? Uncomment any of these, or write your own (hover `wisp.on` in your editor for payloads).
--
-- wisp.on("on_session_end", function(ev)
--   if ev.stats then
--     wisp.notify(string.format("prompt %d tok (%dms, cache %s) · %d threads · ctx %d",
--       ev.stats.prompt_tokens, ev.stats.prompt_eval_ms, tostring(ev.stats.cache_hit_tokens),
--       ev.profile.threads, ev.profile.ctx))
--   end
-- end)
--
-- wisp.on("on_child_done", function(ev)
--   wisp.notify("child " .. tostring(ev.child_id) .. " done")
-- end)
--
-- wisp.on("on_advice", function(ev)
--   wisp.notify("advisor (" .. ev.trigger .. "): " .. ev.advice:gsub("\n.*", "") .. " …")
--   -- return { advice = ev.advice .. "\nKeep the diff minimal." }  -- rewrite before main sees it
-- end)
