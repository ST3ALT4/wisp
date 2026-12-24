-- ~/.config/wisp/plugin/performance.lua — how wisp trades speed, KV cache and context.
-- Written by `wisp config init`; it is yours to edit. Delete it and wisp uses the same numbers
-- built in, but without the speculative decoding below.
--
-- `wisp.defaults` takes the same fields as `wisp.setup`; whatever init.lua sets wins over it.

wisp.defaults({
  agent = {
    -- What `--continue` sends back: "answers" (small context, files are read again) or "full"
    -- (tool results and thinking too).
    continue_with = "answers",
    compaction = {
      -- Fold older history once it fills this share of the context window. Lower leaves more
      -- room for replies, but main reads its history again more often.
      trigger_pct = 75,
      -- Newest messages kept word for word when older history is folded.
      keep_recent = 4,
      -- A summarizer on main's server would replace main's KV cache.
      summarizer_on_main = false,
    },
  },
  tools = {
    -- How much one tool result may add to the context; longer ones are cut in the middle.
    output = {
      max_pct = 12.5, -- of the context window
      max_kib = 8, -- however big the window is
      read_max_kib = 48, -- the same for read_file, so big models read files in fewer calls
    },
  },
})

-- Flags for each llama-server wisp starts, once it is known where the model runs.
-- What `models.<key>` sets in init.lua wins over the answer.
wisp.on("on_server_start", function(ev)
  local start = {
    llama = {
      flash_attn = true,
      cache_type_k = "q8_0", -- half the memory of f16
      cache_type_v = "q8_0",
      batch_size = 512,
      ubatch_size = 256,
      cache_reuse = 256, -- keep cached chunks behind an edit in the history
    },
  }
  -- Guess the next tokens from text already in the context: up to 4x faster on edits, about 3%
  -- slower on new prose (RTX 3050). There was no clear gain on CPUs.
  if ev.runs_on == "gpu" and ev.dedicated then
    start.speculative = { type = "ngram-mod" }
  end
  return start
end)

-- What to give up when memory runs short. Levels: "stall" (programs wait for memory),
-- "low" (less free than `keep_free_ram_mib`), "critical" (far less).
wisp.on("on_memory_pressure", function(ev)
  local low = ev.level == "low" or ev.level == "critical"
  return {
    unload_idle = true,
    -- Both make main read a shorter history again.
    max_ctx = low and ev.ctx and math.max(2048, math.floor(ev.ctx / 2)) or false,
    compact = low,
    -- Main reads its whole prompt again after this.
    erase_slot = ev.level == "critical",
  }
end)
