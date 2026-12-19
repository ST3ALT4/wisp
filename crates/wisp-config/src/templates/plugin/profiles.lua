-- ~/.config/wisp/plugin/profiles.lua — the machine modes `wisp.setup({ machine = "<name>" })`
-- can pick. Written by `wisp config init`; it is yours to edit.
--
-- Only modes registered here (or anywhere else in your Lua) exist. Delete a
-- `wisp.register_mode` block to remove that mode; delete this file and wisp runs on one built-in
-- fallback (the same numbers as `daily_driver`). Add your own with
-- `wisp.register_mode("<name>", function(sys) ... end)`; `sys` is the live host (cores, RAM).
-- `wisp config show` prints the mode wisp resolved.

local function clamp(val, lo, hi)
  if val < lo then return lo end
  if val > hi then return hi end
  return val
end

wisp.register_mode("daily_driver", function(sys)
  local preferred = (sys.preferred_cores and sys.preferred_cores > 0)
    and sys.preferred_cores
    or (sys.physical_cores or 1)
  local total_ram = sys.total_ram_mib or 0
  local avail_ram = sys.available_ram_mib or 0
  local phys_cores = sys.physical_cores or 1
  local reserve_ram = total_ram > 0
    and clamp(math.floor(total_ram / 12), 1536, 4096)
    or 2048
  local gate = (avail_ram <= 8192 or phys_cores <= 4)
    and "mutual_exclusion"
    or "throttled_concurrent"

  return {
    description = "Balanced workstation/laptop default: reserves 1 physical core (+SMT) on >=6-core hosts for OS/editor/LSP, keeps >=1536-4096 MiB RAM free, caps model RAM at 65%, runs tools at nice 10, uses 1 daemon worker, and throttles concurrent builds.",
    os_reserved_cores = preferred >= 6 and 1 or 0,
    min_avail_ram_mib = reserve_ram,
    max_ram_pct = 65,
    max_threads = preferred >= 10 and math.max(1, preferred - 2) or 16,
    -- Prompt cap (tokens): every prompt token is prefill time on a CPU. Raise it on a GPU host.
    max_prompt_tokens = 3072,
    nice_level = 10,
    daemon_worker_threads = 1,
    concurrency_gate = gate,
  }
end)

wisp.register_mode("max", function(sys)
  local avail_ram = sys.available_ram_mib or 0
  local phys_cores = sys.physical_cores or 1
  local gate
  if avail_ram <= 8192 or phys_cores <= 4 then
    gate = "mutual_exclusion"
  elseif avail_ram <= 20480 or phys_cores < 16 then
    gate = "throttled_concurrent"
  else
    gate = "parallel_budgeted"
  end

  return {
    description = "Dedicated inference host: allocates all preferred physical cores (0 OS reserved), keeps a minimal 1024 MiB RAM reserve, allows up to 80% available RAM for models, boosts context >=16384 on >10 GiB RAM hosts, runs tools at normal priority (nice 0), and uses 2 daemon workers.",
    os_reserved_cores = 0,
    min_avail_ram_mib = 1024,
    max_ram_pct = 80,
    max_threads = 16,
    -- Context floor on hosts with more than 10 GiB free (medium/large models; never above trained ctx).
    min_ctx = avail_ram > 10240 and 16384 or nil,
    -- A big window holds history and tool output; the prompt itself stays short to prefill
    -- (every token is prefill time on a CPU). Raise it on a GPU host.
    max_prompt_tokens = 3072,
    -- Prefill (prompt processing) also uses efficiency cores on hybrid CPUs.
    prefill_e_cores = true,
    nice_level = 0,
    daemon_worker_threads = 2,
    concurrency_gate = gate,
  }
end)

wisp.register_mode("eco", function(sys)
  local preferred = (sys.preferred_cores and sys.preferred_cores > 0)
    and sys.preferred_cores
    or (sys.physical_cores or 1)
  local total_ram = sys.total_ram_mib or 0
  local reserve_cores = preferred >= 6 and 2 or (preferred >= 4 and 1 or 0)
  local reserve_ram = total_ram > 0
    and clamp(math.floor(total_ram / 8), 2048, 6144)
    or 3072

  return {
    description = "Battery & cool-and-quiet mode: reserves up to 2 physical cores (>=6c) or 1 core (>=4c), keeps >=2048-6144 MiB RAM free, caps model RAM at 55% and context at 4096 tokens, runs tools at nice 10, and forces mutual exclusion between builds and inference.",
    os_reserved_cores = reserve_cores,
    min_avail_ram_mib = reserve_ram,
    max_ram_pct = 55,
    max_threads = 16,
    max_ctx_cap = 4096,
    nice_level = 10,
    daemon_worker_threads = 1,
    concurrency_gate = "mutual_exclusion",
  }
end)
