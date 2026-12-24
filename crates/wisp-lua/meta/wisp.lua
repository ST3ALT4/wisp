---@meta wisp
-- Canonical LuaLS type definitions and explicit configuration documentation for `wisp`.
-- Installed alongside `~/.config/wisp/.luarc.json` by `wisp config init`.

---@alias WispProfileName
--- Only modes registered in Lua exist: these three come from `~/.config/wisp/plugin/profiles.lua`
--- (written by `wisp config init`); delete one there to remove it. With no `machine` set and no
--- mode registered, wisp uses one built-in fallback (the `daily_driver` numbers).
---| "daily_driver" # Balanced desktop/laptop default: reserves 1 physical core (+SMT) on >=6-core hosts, keeps >=1536-4096 MiB RAM free, caps model RAM at 65%, runs tools at nice 10, uses 1 daemon worker, and throttles concurrent builds.
---| "max" # Dedicated inference host, uses everything: reserves 0 OS cores, keeps a minimal 1024 MiB RAM reserve, allows up to 80% available RAM for models, runs tools at nice 0, uses 2 daemon workers, and lets prefill use efficiency cores.
---| "eco" # Battery & cool-and-quiet mode: reserves up to 2 OS cores (>=6c) or 1 core (>=4c), keeps >=2048-6144 MiB RAM free, caps model RAM at 55% and context at 4096 tokens, runs tools at nice 10, and forces mutual exclusion between builds and inference.
---| string # Your own mode, registered via `wisp.register_mode(name, spec_or_fn)` or `wisp.setup({ modes = ... })`.

---@alias WispBackendKind
---| "llama_cpp" # Local or remote `llama-server` (supports KV slot pinning, `unix://`, `http://`, `https://`, managed `llama`, and `/props`).
---| "ollama" # Local or remote Ollama API (`/api/chat`, `/api/tags`, `/api/show` over `http://`, `https://`, or `unix://`).
---| "openai" # Any OpenAI-compatible HTTP/HTTPS/UDS server (vLLM, LM Studio, llamafile, SGLang, OpenRouter, LiteLLM, OpenAI, Gemini OpenAI endpoint).
---| "mock" # Deterministic offline in-memory mock backend for tests and dry-runs.

---@alias WispAfter
---| "unload" # Stop the model's server as soon as the role finishes, freeing its RAM (default).
---| "keep_warm" # Keep it loaded for `keep_warm_secs` (default 30) so a quick follow-up is instant, then unload.
---| "keep" # Keep it loaded until `wisp status --release role:<name>` or RAM pressure.

---@alias WispAssistantWhen
---| "ask" # Main gets a tool and decides itself when to use it: `ask_assistant` (thinker) or `delegate` (worker).
---| "stuck" # Thinker only: called automatically after repeated failed fixes (verification keeps failing).

---@alias WispWorksAs
---| "thinker" # Main asks it for advice; it answers in text and never edits. Use a bigger model than main.
---| "worker" # Main hands it tasks (`delegate`); it does them with the same tools and approvals and reports back. Use a smaller, faster model.

---@alias WispModelRef string A `models` key, a GGUF file name from `dirs` (or a unique part of it, e.g. `"coder-3b"`), or `"<backend>/<model>"` (e.g. `"ollama/qwen2.5-coder:7b"`).

---@alias WispReasoningEffort
---| "off" # Disable chain-of-thought reasoning tokens.
---| "low" # Lightweight reasoning trace (default for coding turns).
---| "high" # Deep multi-step reasoning trace.

---@alias WispConcurrencyGate
---| "mutual_exclusion" # Pause heavy builds/checks while inference is active.
---| "throttled_concurrent" # Allow bounded concurrent verification builds alongside inference.
---| "parallel_budgeted" # Run parallel budgeted builds alongside inference on large hosts.

---@alias WispIdeAdapter
---| "auto" # Connect to `--ide-socket` or `ide.socket` when provided (default).
---| "socket" # Explicitly require socket IDE bridge (`wisp-ide`).
---| "none" # Disable IDE RPC integration.

---@alias WispCapability
---| "fs_read" # Allow reading workspace files via `wisp.tool`.
---| "fs_write" # Allow editing/writing workspace files via `wisp.tool`.
---| "shell" # Allow spawning bounded shell commands (`run_command`, `wisp.verify.run`).
---| "net" # Allow `wisp.http.get` (outbound HTTP/HTTPS). Not granted by default; list it in `lua.capabilities`.
---| "ide_rpc" # Allow `wisp.ide.*` RPC calls.
---| "infer" # Allow `wisp.infer`, `wisp.child`, `wisp.models`, and `wisp.llama.erase_slot`.

---@alias WispHookEvent
---| "on_session_start"
---| "on_session_end"
---| "on_prompt" # Before the first turn: `{ prompt, system }`; return `{ prompt = "..." }` to replace the prompt.
---| "on_context_pack" # When the context is gathered: `{ cwd, editor, diagnostics }`; return `{ diagnostics = "..." }` to replace the diagnostics text.
---| "on_route" # Before each turn: `{ prompt, step, repair_attempt, role, model, reasoning_effort, roles, ... }`; return `{ role?, model?, reasoning_effort?, sampling?, after?, keep_warm_secs? }` to re-route.
---| "on_child_start" # Before a role's on-demand server is used: `{ child_id, role, model, prompt, after, keep_warm_secs?, step }`; return `{ cancel = true }` (run on main) or `{ model?, after?, keep_warm_secs? }`.
---| "on_child_done" # After that turn: `{ child_id, model, duration_ms, after, keep_warm_secs?, output }`; return `{ after = WispAfter, keep_warm_secs? }` to change what happens to it.
---| "on_tool_call" # Before each tool call: `{ id, name, arguments }`; return `{ action = "deny", reason }`, `{ action = "modify", arguments = {...} }`, or `nil` / `{ action = "allow" }` to go on to the usual approval. Anything else refuses the call.
---| "on_edit" # After an applied edit: `{ file, hunks }`. Observes only.
---| "on_verify" # After the built-in checks: `{ cwd, edited_files, diagnostics }`; return `{ ok = false, message = "..." }` to report a failure.
---| "on_verify_fail" # After a failed verification: `{ diagnostics, failures, fail_streak }`; return `{ consult = true|false, question? }` to force or skip asking the thinker assistant (default: ask after 2 failures in a row when `roles.assistant.when` has `"stuck"`).
---| "on_approval" # Before an edit or command prompt: gets `{ kind = "edit"|"shell", summary, detail }`; return `{ action = "allow" }` or `{ action = "deny", reason }`; `nil` asks the user as usual, and anything else refuses the action. Runs with `agent.auto_approve` too: a denial counts, anything else goes ahead (edits inside `.git` still ask the user). SDK calls are unavailable here.
---| "on_compact" # When history is folded: `{ messages, digest, before_tokens, forced }`; return `{ summary? = "...", skip? = true, keep_recent? }`: replace the deterministic digest, leave the history alone this time, or keep another number of newest messages. When `forced` it cannot be skipped or keep more.
---| "on_assistant" # After a thinker assistant answers: `{ works_as, trigger, question, advice, model }`; return `{ advice = "..." }` to replace it.
---| "on_response" # After each model turn, before its tools run: `{ text, tool_calls, native_tool_calls, role, step }`; return `{ tool_calls?, text?, text_mode?, result_template? }` (see docs/examples/text_tools.lua).
---| "on_memory_pressure" # When memory runs short, once per episode: `{ level = "stall"|"low"|"critical", available_ram_mib, swap_used_mib, keep_free_ram_mib, session_id?, ctx? }` and wisp's plan `{ max_ctx?, compact, unload_idle, erase_slot }`; return the plan fields to change (`max_ctx = false` keeps the context). Without `session_id` it comes from the daemon between runs: only `unload_idle` and `erase_slot` count, and SDK calls are unavailable.
---| "on_server_start" # Before wisp starts a `llama-server`: `{ model, main, runs_on = "gpu"|"split"|"cpu", devices, dedicated, ctx? }`; return `{ speculative?, threads?, threads_batch?, llama? }` with the fields of `models.<key>`. What the model sets itself wins. Runs in a Lua state of its own (globals are not shared) from your files only, without SDK calls.
---| "on_prefix" # When the static start of the prompt is built, for each run, ask and warm-up: `{ kind = "run"|"ask", cwd, model, ctx, read_only, system, instructions, tools }`; return `{ system?, instructions?, tools? = { [name] = { description = "..." } } }`. `instructions` follows `system`; return `""` to leave it out. Answer the same for the same event, or the model reads its prompt again. SDK calls are unavailable.

---@class WispBackendPaths
---@field chat? string Chat completion path override (default `"/v1/chat/completions"` or `"/chat/completions"` when base URL has a path; `"/api/chat"` for Ollama).
---@field models? string Model discovery path override (default `"/v1/models"` or `"/models"`; `"/api/tags"` for Ollama).
---@field health? string Health probe path override (default `"/health"` for `llama_cpp`, `"/api/tags"` for `ollama`, `models` path for `openai`).

---@class WispBackendCapabilities
---@field supports_tools? boolean Whether the backend/model supports OpenAI tool calling (default `true`).
---@field send_llama_fields? boolean Send `llama.cpp`-specific fields (`id_slot`, `cache_prompt`, `min_p`, `repeat_penalty`, `grammar`, `chat_template_kwargs`). `nil` = auto (`true` for `llama_cpp`, `false` for `openai`/`ollama`).
---@field send_reasoning_effort? boolean Send `reasoning_effort` in OpenAI-compatible requests (`nil` = auto).

---@class WispLlamaConfig
---@field bin? string `llama-server` executable name or path (default `"llama-server"`).
---@field host? string Bind host or Unix socket path (Linux default: `$XDG_RUNTIME_DIR/wisp-<model key>.sock`).
---@field port? integer Bind TCP port when using a TCP host.
---@field parallel? integer Parallel KV slots `-np` (default `1`).
---@field flash_attn? boolean Flash Attention `-fa on` (default `true`).
---@field cache_type_k? string KV cache K quantization `-ctk` (default `"q8_0"`).
---@field cache_type_v? string KV cache V quantization `-ctv` (default `"q8_0"`).
---@field batch_size? integer Logical batch size `-b` (default `512`).
---@field ubatch_size? integer Physical ubatch size `-ub` (default `256`).
---@field lazy_mode? boolean `--lazy-mode on` (default `false`).
---@field cache_reuse? integer Reuse cached KV chunks of at least N tokens after edits/compaction (`--cache-reuse`, default 256, `0` = off).
---@field load_mode? string Weight loading `-lm` (`"auto"`, `"none"`, `"mmap"`, `"mlock"`, `"mmap+mlock"`). When unset and a load onto a GPU hangs, wisp tries `"none"` before it uses the CPU. `mlock` pins weights so they are never re-read from disk, but on a tight host it pushes other memory into swap.
---@field poll? integer Busy-poll level `0..100` while waiting for work (`--poll`).
---@field extra_args? string[] Extra flags appended to `llama-server` (e.g. `{ "--jinja" }`).

---@class WispBackendExecConfig
---@field cmd? string Executable command or path to spawn any local backend (e.g. `"vllm"`, `"ollama"`, `"llama-server"`).
---@field args? string[] CLI arguments passed to `cmd`.
---@field env? table<string, string> Extra environment variables passed to the spawned process.
---@field cwd? string Working directory for the spawned backend process.
---@field ready_timeout_secs? integer Readiness probe timeout in seconds (default `20`).
---@field auto_start? boolean Automatically spawn `cmd` on `wispd` startup when unreachable (default `false`).

---@class WispBackendSpec
---@field kind? WispBackendKind Protocol kind (default `"llama_cpp"`).
---@field url? string Endpoint URL (`unix:///...`, `http://...`, `https://...`). Omit for a wisp-managed `llama_cpp` backend (wisp starts one `llama-server` per model).
---@field api_key? string Literal Bearer token (prefer `api_key_env`).
---@field api_key_env? string Environment variable holding the Bearer token (e.g. `"OPENAI_API_KEY"`).
---@field headers? table<string, string> Custom HTTP headers sent on every request.
---@field paths? WispBackendPaths Endpoint path overrides.
---@field capabilities? WispBackendCapabilities Protocol capability overrides.
---@field exec? WispBackendExecConfig Generic local process launcher.
---@field dirs? string[] Folders scanned for `*.gguf` (plus one level of subfolders). Each file becomes a model named after its lowercased file name; wisp runs it. Only for backends wisp runs itself (no `url`).

---@class WispSpeculative
---@field type? string `--spec-type`: `"ngram-mod"`, `"ngram-simple"`, `"ngram-cache"` (no extra RAM) or `"draft-simple"`.
---@field draft? string Draft model GGUF path (implies `"draft-simple"`).
---@field max? integer Max drafted tokens per step (`--spec-draft-n-max`).
---@field min? integer Min drafted tokens per step (`--spec-draft-n-min`).
---@field p_min? number Min draft probability (`--spec-draft-p-min`).
---@field threads? integer Draft model threads (`-td`).
---@field device? "auto"|"cpu"|string Where the draft runs: `"auto"` (default: where its model runs), `"cpu"`, or a device id from `llama-server --list-devices` (e.g. `"Vulkan0"`).

---@class WispModelSpec
---@field backend? string Name of a `backends` entry (optional when only one backend exists).
---@field file? string GGUF path wisp loads into a managed `llama-server` (managed `llama_cpp` backends only).
---@field name? string Model name served by the backend (remote llama-server, Ollama, OpenAI).
---@field ctx? integer Context window. `nil`: the largest that fits the GPU or RAM, up to `max_ctx`; for a cloud model what its server reports, else 32768.
---@field device? "auto"|"cpu"|string Where a wisp-managed model runs: `"auto"` (default: the first that holds the whole model: a dedicated GPU, an integrated one, the CPU; `roles.main` picks first and may be split), `"cpu"`, or a device id from `llama-server --list-devices` (e.g. `"Vulkan0"`). Models on different devices can answer at the same time.
---@field gpu_layers? integer Layers to put on the GPU (`nil` = as many as fit in its memory; the rest run on the CPU).
---@field threads? integer Decode threads `-t` (`nil` = from profile and sysprobe).
---@field threads_batch? integer Prompt-processing threads `-tb` (`nil` = from topology).
---@field speculative? WispSpeculative Speculative decoding (managed models only; measure with `wisp server bench`).
---@field preload? boolean Start this model's managed server when `wispd` starts. Default: `false` for every model; set `preload = true` to have `wispd` start it at boot, otherwise it starts on demand when first used.
---@field supports_tools? boolean Model handles OpenAI tool calls (default `true`).
---@field llama? WispLlamaConfig Advanced `llama-server` flags.
---@field placement? "main"|"side" CPU cores for a managed model: `"main"` (default) shares the inference cores; `"side"` gets a reserved core so it can run next to main.

---A second model next to main: a thinker main asks, or a worker main hands tasks to.
---@class WispAssistantRole
---@field model WispModelRef The assistant's model (bigger for a thinker, smaller and faster for a worker).
---@field works_as? WispWorksAs `"thinker"` (default) or `"worker"`.
---@field when? WispAssistantWhen[] When it is called. Required, no default: `"ask"` and/or `"stuck"` (`"stuck"` is thinker-only).
---@field max_steps? integer Worker only: step cap for one delegated task (`nil` = the run's own limit).
---@field after? WispAfter What happens to its server after each consultation. Unset: starts at its first call (or with the daemon, with `preload = true`) and stays loaded.
---@field keep_warm_secs? integer Seconds to stay loaded when `after = "keep_warm"` (default `30`).
---@field on_error? "unload"|"keep" What happens to its server when a consultation or task fails (default `"unload"`; `"keep"` follows `after`).
---@field max_calls? integer Calls (advice or tasks) per run (default `3`).
---@field max_tokens? integer Advice length cap (default `512`).
---@field reasoning_effort? WispReasoningEffort Assistant reasoning effort (default `"high"`).
---@field context_tokens? integer Transcript budget sent per consultation (default `4096`).
---@field system_prompt? string Replaces the built-in brief: a thinker's whole system prompt, or what a worker is told after main's system prompt.

---@class WispRoleSpec
---@field model? WispModelRef The model this role uses (default: `roles.main`'s). Runs on that model's own backend; a wisp-run model that is not preloaded starts on demand.
---@field after? WispAfter What happens to its server after the role's turn (default `"unload"`).
---@field keep_warm_secs? integer Seconds to stay loaded when `after = "keep_warm"` (default `30`; setting it alone implies `"keep_warm"`).
---@field on_error? "unload"|"keep" What happens to its server when a turn fails (default `"unload"`: free it and its KV slot, so the next task starts on a clean server). `"keep"` follows `after` instead.
---@field system_prompt? string Extra system prompt text for this role, added after the shared one.
---@field system_prompt_at? "system"|"end" Where `system_prompt` goes. `"system"` (default): after the shared one, so a role on main's server reads the whole history again when it takes over. `"end"`: after the newest message, so the cached history is reused; some models follow it less strictly.
---@field reasoning_effort? WispReasoningEffort Reasoning effort (`"off"`, `"low"`, `"high"`).
---@field max_tokens? integer Maximum generated tokens.
---@field temperature? number Sampling temperature.
---@field keep_thinking? boolean Send this role's thinking back with later steps of the same run (default `true`); `false` saves context.

---Who does what by default. One model may fill several roles. To change who does what per
---task or stage, return `{ role = "<name>" }` from `wisp.on("on_route", fn)`.
---`roles.main` as a table.
---@class WispMainRole
---@field model WispModelRef The model that runs every agent step.
---@field reasoning_effort? WispReasoningEffort Default thinking for main's turns: `"off"`, `"low"` (default) or `"high"`. `on_route` can still override per turn.
---@field max_tokens? integer Cap on tokens generated per turn (thinking included).
---@field keep_thinking? boolean Send main's thinking back with later steps of the same run (default `true`); `false` keeps it out of history to save context.

---@class WispRoles
---@field main? WispModelRef|WispMainRole The model that runs every agent step (optional when exactly one model exists). Use the table form to set its thinking level and generation cap.
---@field assistant? WispModelRef|WispAssistantRole Optional second model: a thinker main asks, or a worker main delegates to. Must run on its own server, not main's. Switch it per run with `wisp run --role assistant=<model>` (or `:Wisp model assistant` in Neovim).
---@field [string] WispModelRef|WispRoleSpec Custom roles (e.g. `fast`, `reviewer`); pick them with `on_route` or `wisp.infer{ role = ... }`.

---What this machine is and how much of it wisp may use. Every field overrides the chosen mode.
---@class WispMachineSpec
---@field preset? WispProfileName Mode to start from (default `"daily_driver"`); must be registered in Lua.
---@field reserve_cores? integer Physical cores kept free for the OS, editor and LSP.
---@field keep_free_ram_mib? integer RAM (MiB, at least `256`) always left free for the OS and page cache.
---@field max_ram_pct? integer Largest share (`10..=95` %) of available RAM that models may use.
---@field max_swap_used_mib? integer Swap in use (MiB) that counts as memory pressure, only when PSI (`/proc/pressure/memory`) is unavailable and available RAM is under twice the floor (default `512`; `0` disables this fallback). Occupied swap alone never triggers anything.
---@field max_mem_stall_pct? integer Memory-stall share (PSI `some avg10`, percent) that counts as pressure (default `10`; `0` disables PSI).
---@field idle_unload_secs? integer Seconds without any run or ask after which wisp stops its model servers to free RAM (default `0` = never). The next request starts them again.
---@field max_threads? integer Upper bound on the inference threads wisp picks (a model's own `threads` wins).
---@field max_ctx? integer Largest context wisp picks for models on this machine (default 32768; a model's own `ctx` wins).
---@field harness_cpus? integer[] Logical CPUs `wispd` and its tools are pinned to (default: those inference does not use).

---@class WispAgentConfig
---@field max_steps? integer Stop a run after this many steps (`nil` = no limit). `--max-steps` overrides it.
---@field auto_approve? boolean Apply edits and run commands without asking (default `false`). Edits inside `.git` are always asked about.
---@field stop_repeats? boolean Stop an answer when the model only repeats itself, and a run when it makes the same tool call with the same result 8 times (default `true`).
---@field compaction? WispCompactionConfig When and how older history is folded into a digest.
---@field continue_with? "answers"|"full" What `--continue` sends back. `"answers"` (default): prompts and final answers, a small context, but files must be read again. `"full"`: tool results and thinking too, so the model still has what it read; uses more context.
---@field default_harness? string Default custom Lua harness name or standalone `.lua` script path.

---@class WispCompactionConfig
---@field trigger_tokens? integer History size in tokens that triggers it, at least `512` (`nil` = use `trigger_pct`).
---@field trigger_pct? integer The same as a share of the context window in percent (`10..=95`, default `75`). Lower leaves more room for replies but folds history, and makes main read it again, more often.
---@field summarizer? string Role (e.g. `"fast"`) whose model adds a few lines of notes (decisions, current plan, what remains) to the deterministic digest. `nil` (default) = digest only. Never used for emergency compaction under memory pressure.
---@field timeout_secs? integer Longest wait for `summarizer` before using the digest alone (`5..=900`, default `120`).
---@field keep_recent? integer Newest messages kept word for word (default `4`). Emergency compaction keeps 2.
---@field summarizer_on_main? boolean Let `summarizer` run on main's server (default `false`): better notes, but main may have to read its prompt again.
---@field system_prompt? string Replaces the built-in system prompt of `summarizer`.

---@class WispCommandSandbox
---@field mode? "auto"|"required"|"off" `"auto"` (default) runs without a sandbox where `bwrap` does not work; `"required"` refuses instead.
---@field network? boolean Let sandboxed commands use the network (default `false`).
---@field write? string[] Paths outside the workspace that sandboxed commands may write, e.g. `{ "~/.cache/go-build" }`.
---@field hide? string[] More paths that sandboxed commands cannot read; `~/.ssh`, `~/.aws` and similar always are.

---@class WispToolOutput
---@field max_pct? number Share of the context window one tool result may fill, in percent (`1..=50`, default `12.5`). Never less than 2 KiB.
---@field max_kib? integer Upper limit in KiB for a result, however big the window is (`2..=1024`, default `8`).
---@field read_max_kib? integer The same for `read_file` (`2..=1024`, default `48`).

---@class WispToolsConfig
---@field output? WispToolOutput Size limits of one tool result. Bigger ones need fewer calls but fill the context sooner.
---@field max_tools? integer Hard cap on built-in tools exposed to the model (`nil` = adaptive).
---@field enabled? string[] Optional explicit allowlist of built-in tool names.
---@field disabled? string[] Built-in tool names excluded from schemas and execution (default `{}`).
---@field command_timeout_secs? integer Default timeout in seconds for `run_command` (`1..=300`, default `30`).
---@field find_ignore? string[] Directory/file names skipped by `find_files` (default none; the starter `init.lua` sets `{ ".git", "target", "node_modules" }`).
---@field allow_outside_workspace? boolean Let file tools read/write outside the workspace via absolute paths, `..` or symlinks (default false).
---@field keep_env? string[] Secret-looking environment variables (`*_KEY`, `*_TOKEN`, `*SECRET*`, ...) that shell commands may still see; all others are removed (default `{}`).
---@field sandbox? "auto"|"required"|"off"|WispCommandSandbox Run shell commands in an OS sandbox (`bwrap`): the host is read-only except the workspace and a private `/tmp`, credentials are hidden, no network. A string is short for `{ mode = "..." }`.
---@field allow_commands? string[] Command globs that run without asking, e.g. `{ "cargo test*", "git status" }`. Only simple commands match: anything with `;`, `&`, `|`, a backtick, `$(`, `>`, `<` or a newline still asks.
---@field deny_commands? string[] Command globs that are always refused, even with `agent.auto_approve`, e.g. `{ "git push*", "rm -rf *" }`. Best effort: a determined command can be rephrased, so pair it with approvals.
---@field git_diff_context? integer Unified diff context lines returned by `git_diff` (default `3`, max `20`).

---@class WispVerifyConfig
---@field auto_verify? boolean Run post-edit verification automatically after edits (default `true`).
---@field lsp_diagnostics? boolean Query connected IDE LSP diagnostics during verification (default `true`).
---@field command? string Optional shell verification command (e.g. `"cargo check --quiet"`).
---@field timeout_secs? integer Verification command timeout in seconds (`1..=300`, default `30`).

---@class WispIdeConfig
---@field adapter? WispIdeAdapter IDE bridge adapter selection (default `"auto"`).
---@field socket? string Default IDE RPC Unix socket path (`--ide-socket` overrides).
---@field max_diagnostics? integer Max LSP diagnostics injected per turn (default `15`).
---@field interactive_approval? boolean Prompt connected IDE before edits/commands when `auto_approve == false` (default `true`).

---@class WispPromptConfig
---@field system? string Replacement static system prompt (`nil` = built-in `DEFAULT_AGENT_SYSTEM_PROMPT`).
---@field append? string Static addendum appended once to the system prompt.
---@field user_prefix? string Optional prefix prepended to each user prompt turn.
---@field user_suffix? string Optional suffix appended to each user prompt turn.
---@field chat_template_kwargs? table<string, any> Extra `chat_template_kwargs` forwarded when supported.
---@field stop? string[] Default stop sequences passed to inference backends.
---@field instruction_files? string[] Project instruction files tried in each directory from the git root down to cwd, first match wins (default: none; the starter `init.lua` sets `{ "AGENTS.md" }`). `~/.config/wisp/AGENTS.md` is always read first.
---@field instructions_max_bytes? integer Byte cap for project instructions in the system prompt (default 32768, and never more than a quarter of the context window).

---@class WispSamplingOverride
---@field temperature? number Sampling temperature.
---@field top_p? number Nucleus sampling probability cutoff.
---@field top_k? integer Top-K token candidate limit.
---@field min_p? number Optional `min_p` threshold.
---@field presence_penalty? number Presence penalty.
---@field repeat_penalty? number Optional repetition penalty.
---@field max_tokens? integer Maximum generated tokens per turn.

---@class WispSamplingProfiles
---@field off? WispSamplingOverride Overrides when `reasoning_effort == "off"` (defaults: temp `0.7`, top_p `0.80`, top_k `20`, presence_penalty `1.5`).
---@field low? WispSamplingOverride Overrides when `reasoning_effort == "low"` (defaults: temp `1.0`, top_p `0.95`, top_k `20`, presence_penalty `0.0`).
---@field high? WispSamplingOverride Overrides when `reasoning_effort == "high"` (defaults: temp `1.0`, top_p `0.95`, top_k `20`, presence_penalty `0.0`).

---@class WispLuaConfig What Lua scripts may do and use.
---@field capabilities? WispCapability[] Granted host permissions (default `{ "fs_read", "ide_rpc", "infer" }`).
---@field max_instructions_per_hook? integer Max Lua VM instructions per hook/tool call (default `250000`).
---@field max_memory_kib? integer Max Lua heap memory in KiB (default `16384`).

---@class WispModeSpec
---@field description? string Explicit human-readable explanation of what this mode configures and protects.
---@field reserve_cores? integer Physical cores reserved strictly for OS/desktop/editor.
---@field keep_free_ram_mib? integer Minimum available RAM floor (MiB) protecting OS and page cache.
---@field max_ram_pct? integer Maximum percentage (`10..=95`) of available RAM allocated to model budgets.
---@field max_threads? integer Maximum inference thread cap for this mode.
---@field max_ctx? integer Largest context (`num_ctx`) wisp picks in this mode for models on this machine (default 32768).
---@field min_ctx? integer Smallest context wisp picks in this mode, even if memory looks too small for it; never above `max_ctx` or the model's trained context.
---@field prefill_e_cores? boolean Let llama-server prompt processing (prefill) also use efficiency cores on hybrid CPUs (default `false`).
---@field nice_level? integer OS `nice` priority applied to tool/build child processes (`-20..=19`).
---@field daemon_worker_threads? integer Tokio daemon worker thread count (`1..=4`).
---@field concurrency_gate? WispConcurrencyGate Build-vs-inference concurrency gate for this mode.

---@alias WispModeFactory fun(sys: WispSysInfo): WispModeSpec

---@class WispSetupConfig
---@field machine? WispProfileName|WispMachineSpec What this machine is and how much of it wisp may use: a preset name, or `{ preset = ..., reserve_cores = ..., max_ram_pct = ... }`.
---@field backends? table<string, WispBackendSpec> 1. Where models live, by name: `dirs` of GGUFs wisp runs, or a server (`kind` + `url`). (`local` is a Lua keyword; use e.g. `laptop`.)
---@field models? table<WispModelRef, WispModelSpec> 2. How each model runs (ctx, threads, llama flags). Optional; list only the ones you tune.
---@field roles? WispRoles 3. Who does what by default: `main`, optional `assistant`, and custom roles.
---@field agent? WispAgentConfig Multi-turn agent loop defaults (`max_steps`, `auto_approve`, compaction, default harness).
---@field tools? WispToolsConfig Built-in tool exposure and timeout policy.
---@field verify? WispVerifyConfig Post-edit verification pipeline settings.
---@field ide? WispIdeConfig Universal IDE bridge (`wisp-ide`) settings.
---@field prompt? WispPromptConfig System/user prompt and backend template customization.
---@field sampling? WispSamplingProfiles Per-reasoning-effort sampling curves.
---@field lua? WispLuaConfig Capabilities and resource limits of Lua scripts.
---@field plugins? table<string, boolean> Turn plugins on or off by name. Every `*.lua` under `~/.config/wisp/plugin/` and trusted `.wisp/plugin/` (subfolders included, like nvim) is loaded and named after its file (`plugin/git/router.lua` is `router`). `{ ui = false }` turns off the stats footer from `plugin/ui.lua`.
---@field modes? table<string, WispModeSpec|WispModeFactory> Declarative or hardware-computed machine modes.

---@class WispSysInfo
---@field physical_cores integer Physical CPU cores.
---@field preferred_cores integer Preferred high-throughput compute cores (P-cores on hybrid CPUs).
---@field logical_cpus integer Logical CPU threads.
---@field total_ram_mib integer Total installed RAM in MiB.
---@field available_ram_mib integer Currently available RAM in MiB.
---@field swap_used_mib integer Currently used swap space in MiB.
---@field load_avg_1m number 1-minute OS load average.

---@class WispSessionEndStats
---@field model string Model that produced the final turn.
---@field ttft_ms integer Time to first token (ms).
---@field prompt_tokens integer Prompt tokens evaluated.
---@field prompt_eval_ms integer Prompt prefill time (ms).
---@field decode_tokens integer Generated tokens.
---@field decode_ms integer Decode time (ms).
---@field decode_tok_s number Decode speed (tokens/s).
---@field cache_hit_tokens? integer KV prefix cache hits, if reported.

---@class WispSessionEndEvent Payload of `wisp.on("on_session_end", fn)`.
---@field session_id string Session ID.
---@field steps integer Agent steps taken.
---@field stats? WispSessionEndStats Final turn telemetry (nil if the backend reported none).
---@field profile { threads: integer, ctx: integer } Inference threads and context size used.

---@class WispToolSpec
---@field description? string Concise tool description shown in JSON tool schemas.
---@field capability? WispCapability Capability required to run this tool (default `"fs_read"`).
---@field parameters? table JSON Schema object describing tool arguments.
---@field execute fun(args: table, ctx: table): { output: string }|table Tool implementation callback.

---@class WispHarnessContext
---@field session_id string Active session UUID.
---@field prompt string User prompt text.
---@field stdin_context? string Piped stdin context if supplied.
---@field cwd string Working directory.
---@field auto_approve boolean Effective auto-approve flag.
---@field max_steps? integer Effective step limit (`nil` = no limit).
---@field editor? WispIdeSnapshot Initial IDE snapshot if connected.

---@class WispHarnessSpec
---@field description? string Short description shown in diagnostics/help.
---@field run fun(ctx: WispHarnessContext): { text?: string }|table Custom harness entrypoint. The returned `text` is shown unless it is what was just streamed.

---@class WispChatMessage
---@field role "system"|"user"|"assistant"|"tool"
---@field content string
---@field tool_call_id? string

---@class WispInferOpts
---@field role? string Role name (default `"main"`).
---@field model? string Explicit model override.
---@field messages WispChatMessage[] Ordered chat messages.
---@field sampling? WispSamplingOverride Sampling overrides.
---@field id_slot? integer KV cache slot ID.
---@field cache_prompt? boolean Reuse KV prompt prefix (default `true`).
---@field reasoning_effort? WispReasoningEffort Reasoning effort (`"off"`, `"low"`, `"high"`).
---@field keep_thinking? boolean Keep earlier thinking in the messages sent to the model (default `true`).
---@field tools? table[] Tool schema definitions.
---@field grammar? string Optional GBNF grammar string (`llama_cpp`).
---@field response_format? table Optional OpenAI-compatible `response_format`.
---@field stop? string[] Stop sequences.
---@field max_tokens? integer Max tokens to generate.

---@class WispInferResult
---@field text string Generated answer text.
---@field reasoning string Generated reasoning trace.
---@field tool_calls table[] Parsed tool calls.
---@field stats? table Inference telemetry stats.
---@field stuck boolean The answer was stopped because the model kept repeating itself (`agent.stop_repeats`).
---@field cut_off boolean The answer hit the context or output token limit; it has no `tool_calls` then.

---@class WispChildRunOpts
---@field child_id? string Logical child identifier.
---@field role? string Role name.
---@field model? string Model identifier override.
---@field prompt? string User prompt for child task.
---@field system_prompt? string Optional system prompt.
---@field messages? WispChatMessage[] Full message list (overrides `prompt`/`system_prompt`).
---@field after? WispAfter What happens to its server afterwards (default: the role's).
---@field keep_warm_secs? integer Seconds to stay loaded when `after = "keep_warm"`.
---@field id_slot? integer KV cache slot ID.
---@field max_tokens? integer Max tokens to generate.
---@field grammar? string Optional GBNF grammar string (`llama_cpp`).
---@field response_format? table Optional OpenAI-compatible `response_format`.

---@class WispIdeSnapshot
---@field connected boolean Whether an IDE bridge is attached.
---@field ide_name? string Connected editor name (e.g. `"nvim"`).
---@field cwd? string Editor working directory.
---@field active_file? string Active file path.
---@field language_id? string Buffer language ID / filetype.
---@field filetype? string Alias for `language_id`.
---@field cursor_line? integer Current 1-based cursor line.
---@field diagnostics table[] Active LSP diagnostics list.
---@field diagnostics_text? string Formatted diagnostics summary.

---@class WispChildApi
---@field run fun(opts: WispChildRunOpts): WispInferResult Acquire and run a child worker turn.
---@field release fun(child_id?: string): { released: integer } Release one or all warm child workers immediately.
---@field status fun(): table[] List active or waiting child workers.

---@class WispModelsApi
---@field list fun(): table[] Discover available models from active backends.
---@field unload fun(model?: string): { unloaded: string } Unload a model from main's server. Raises an error when the server cannot (OpenAI-compatible, or a plain `llama-server`).

---@class WispVerifyApi
---@field run fun(opts?: { command?: string, timeout_secs?: integer }): { ok: boolean, exit_code: integer, output: string } Run bounded verification shell command.

---@class WispHttpApi
---@field get fun(url: string, opts?: { timeout_secs?: integer, max_bytes?: integer }): { body: string, bytes: integer, truncated: boolean } GET an http(s) URL (needs the `net` capability). Non-2xx answers raise an error; `max_bytes` defaults to 256 KiB (max 2 MiB), `timeout_secs` to 30 (max 120).

---@class WispIdeApi
---@field snapshot fun(): WispIdeSnapshot Fetch active IDE snapshot and LSP diagnostics.
---@field propose_diff fun(file: string, hunks: table[], auto_approve?: boolean): { applied: boolean } Propose file hunks via IDE diff UI.
---@field approve fun(kind: string, summary: string, detail?: string): { approved: boolean } Request interactive confirmation from IDE.
---@field reload fun(files: string[]): { ok: boolean } Trigger buffer reload in connected IDE.

---@class WispContextApi
---@field truncate fun(text: string, head?: integer, tail?: integer, max_bytes?: integer): { output: string, truncated: boolean } Head+tail truncate verbose output.
---@field estimate_tokens fun(messages: WispChatMessage[]): { tokens: integer } Fast token count estimate.

---@class WispSysApi
---@field info fun(): WispSysInfo Return numeric CPU/RAM/load snapshot.
---@field ram_mib fun(): integer Return live available RAM in MiB.
---@field cpus fun(): { harness_cpus: integer[] } Return pinned harness CPU IDs.

---@class WispJsonApi
---@field encode fun(val: any): string Encode Lua value to JSON string.
---@field decode fun(raw: string): any Decode JSON string to Lua value.

---@class WispApi
---@field defaults fun(opts: WispSetupConfig) Same fields as `setup` (except `modes` and `plugins`), used only where no `setup` call sets them, whichever file loads first. For plugins.
---@field setup fun(opts: WispSetupConfig) Deep-merge declarative configuration into `wisp`. A short form and its table form (`machine = "max"` and `{ preset = "max" }`) merge too.
---@field on fun(event: WispHookEvent, fn: fun(payload: table): any) Register a lifecycle hook callback. Several on one event run in order, each seeing the event with earlier answers merged in; a denial ends the chain. Return a table or nothing.
---@field register_tool fun(name: string, spec: WispToolSpec) Register a custom Lua tool exposed to the agent.
---@field register_harness fun(name: string, spec: WispHarnessSpec) Register a custom execution harness (`wisp run --harness`).
---@field register_role fun(name: string, spec: WispModelRef|WispRoleSpec) Register a custom role (same as `roles.<name>` in `wisp.setup`; `main`/`assistant` are reserved).
---@field register_mode fun(name: string, spec_or_fn: WispModeSpec|WispModeFactory) Register a machine mode (only registered modes can be chosen with `machine = "<name>"`).
---@field infer fun(opts: WispInferOpts): WispInferResult Execute a streaming inference turn via the Host SDK.
---@field tool fun(name: string, args?: table): { output: string, truncated: boolean, summary: string } Invoke a built-in Rust tool.
---@field child WispChildApi
---@field models WispModelsApi
---@field verify WispVerifyApi
---@field http WispHttpApi
---@field config { get: fun(): table } Read sanitized runtime configuration snapshot.
---@field ide WispIdeApi
---@field context WispContextApi
---@field sys WispSysApi
---@field llama { erase_slot: fun(slot_id?: integer): { erased: integer } }
---@field emit fun(ev: { text?: string }): { ok: boolean } Emit streaming progress/text event.
---@field notify fun(text: string): { ok: boolean } Print a user-facing notice line on the CLI's stderr (never mixed into stdout answer tokens).
---@field json WispJsonApi

---@type WispApi
wisp = {}
