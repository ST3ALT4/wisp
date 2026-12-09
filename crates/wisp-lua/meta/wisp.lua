---@meta wisp
-- Canonical LuaLS type definitions and explicit configuration documentation for `wisp`.
-- Installed alongside `~/.config/wisp/.luarc.json` by `wisp config init`.

---@alias WispProfileName
---| "daily_driver" # Balanced desktop/laptop default: reserves 1 physical core (+SMT) on >=6-core hosts, keeps >=1536-4096 MiB RAM free, caps model RAM at 65%, runs tools at nice 10, uses 1 daemon worker, and throttles concurrent builds.
---| "pure_ai" # Dedicated inference host: reserves 0 OS cores, keeps a minimal 1024 MiB RAM reserve, allows up to 80% available RAM for models, boosts context >=16384 on >10 GiB RAM hosts, runs tools at nice 0, and uses 2 daemon workers.
---| "eco" # Battery & cool-and-quiet mode: reserves up to 2 OS cores (>=6c) or 1 core (>=4c), keeps >=2048-6144 MiB RAM free, caps model RAM at 55% and context at 4096 tokens, runs tools at nice 10, and forces mutual exclusion between builds and inference.
---| string # Custom mode registered via `wisp.register_mode(name, spec_or_fn)` or `wisp.setup({ modes = ... })`.

---@alias WispBackendKind
---| "llama_cpp" # Local or remote `llama-server` (supports KV slot pinning, `unix://`, `http://`, `https://`, managed `llama`, and `/props`).
---| "ollama" # Local or remote Ollama API (`/api/chat`, `/api/tags`, `/api/show` over `http://`, `https://`, or `unix://`).
---| "openai" # Any OpenAI-compatible HTTP/HTTPS/UDS server (vLLM, LM Studio, llamafile, SGLang, OpenRouter, LiteLLM, OpenAI, Gemini OpenAI endpoint).
---| "mock" # Deterministic offline in-memory mock backend for tests and dry-runs.

---@alias WispTier
---| "think" # Primary reasoning/coding model tier (default).
---| "fast" # Low-latency sidecar tier for summaries, commit messages, and triage.

---@alias WispWarmupMode
---| "prefix" # Pre-warm primary Slot 0 with static system prompt and tool schemas on daemon start (default).
---| "ping" # Send a minimal 1-token warmup ping to fault hot weight pages into RAM.
---| "off" # Disable automatic startup warmup.

---@alias WispSubagentMode
---| "reserved_core" # Reserve 1 physical core (+SMT) for concurrent fast subagent turns when sidecar is active (default).
---| "serialized" # Give all compute cores to primary Think model and serialize fast subagent turns.

---@alias WispOrchestrationMode
---| "auto" # Automatically delegate leaf tasks and compaction to `fast_backend` when healthy and within RAM headroom (default).
---| "single_model" # Pin all turns to primary `backend` with zero child offloading.
---| "orchestrator" # Always enable coordinator delegation across `fast_backend` and custom `orchestrator.roles`.

---@alias WispChildLifeline
---| "free_immediately" # Unload/erase child resources right after each completed step (default).
---| "idle_ttl" # Keep child warm for `idle_ttl_secs` before reaping.
---| "wait_for_user" # Keep child warm until `wisp status --release` or RAM pressure.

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
---| "net" # Allow outbound network calls from Lua tools.
---| "ide_rpc" # Allow `wisp.ide.*` RPC calls.
---| "infer" # Allow `wisp.infer`, `wisp.child`, `wisp.models`, and `wisp.llama.erase_slot`.

---@alias WispHookEvent
---| "on_session_start"
---| "on_session_end"
---| "pre_prompt"
---| "on_context_pack"
---| "on_route"
---| "on_child_start"
---| "on_child_done"
---| "pre_tool_call"
---| "post_edit"
---| "on_verify"
---| "on_verify_fail"
---| "on_approval"
---| "on_compact"
---| "on_adaptive_profile"
---| "on_harness_run"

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
---@field model? string Local GGUF model file path for managed `llama-server`.
---@field host? string Bind host or Unix socket path (Linux default: `$XDG_RUNTIME_DIR/wisp-llama.sock`).
---@field port? integer Bind TCP port when using TCP host (default `8080` primary, `8081` fast).
---@field ctx_size? integer Context size `-c` (`nil` = `AdaptiveProfile.max_num_ctx`).
---@field threads? integer CPU inference thread count `-t` (`nil` = `sysprobe` compute threads).
---@field parallel? integer Parallel KV slots `-np` (default `1` to avoid duplicating KV buffers).
---@field flash_attn? boolean Enable Flash Attention `-fa on` (default `true`).
---@field cache_type_k? string KV cache K quantization `-ctk` (default `"q8_0"`).
---@field cache_type_v? string KV cache V quantization `-ctv` (default `"q8_0"`).
---@field batch_size? integer Logical batch size `-b` (default `512` primary, `256` fast).
---@field ubatch_size? integer Physical ubatch size `-ub` (default `256` primary, `128` fast).
---@field lazy_mode? boolean Enable `--lazy-mode on` for mmap'd tables (default `false`).
---@field extra_args? string[] Extra CLI flags appended to `llama-server` (e.g. `{ "--jinja" }`).
---@field auto_start? boolean Auto-launch `llama-server` on `wispd` startup when unreachable (default `false`).

---@class WispBackendExecConfig
---@field cmd? string Executable command or path to spawn any local backend (e.g. `"vllm"`, `"ollama"`, `"llama-server"`).
---@field args? string[] CLI arguments passed to `cmd`.
---@field env? table<string, string> Extra environment variables passed to the spawned process.
---@field cwd? string Working directory for the spawned backend process.
---@field ready_timeout_secs? integer Readiness probe timeout in seconds (default `20`).
---@field auto_start? boolean Automatically spawn `cmd` on `wispd` startup when unreachable (default `false`).

---@class WispBackendConfig
---@field kind? WispBackendKind Backend protocol kind (default `"llama_cpp"`).
---@field url? string Endpoint URL (`unix:///...`, `http://...`, `https://...`). `nil` = derived from `kind` (`llama` socket/host, `http://127.0.0.1:11434`, `http://127.0.0.1:8000`).
---@field model? string Default model identifier for this backend.
---@field api_key? string Literal Bearer token (prefer `api_key_env` so secrets stay out of Lua files).
---@field api_key_env? string Environment variable name holding the Bearer token (e.g. `"OPENAI_API_KEY"`).
---@field headers? table<string, string> Custom HTTP headers sent on every request.
---@field paths? WispBackendPaths Endpoint path overrides.
---@field capabilities? WispBackendCapabilities Protocol capability overrides.
---@field llama? WispLlamaConfig Managed `llama-server` options (used when `kind == "llama_cpp"`).
---@field exec? WispBackendExecConfig Generic local process launcher (overrides `llama` spawn when `cmd` is set).

---@class WispModelsConfig
---@field default_tier? WispTier Default model tier for `ask` / `run` (default `"think"`).
---@field think? string Explicit `Think` tier model override.
---@field fast? string Explicit `Fast` tier model override.
---@field threads? integer Override adaptive inference threads (`nil` = auto from `profile` + `sysprobe`).
---@field num_ctx? integer Override adaptive `num_ctx` (`nil` = auto from RAM + model class).
---@field warmup? WispWarmupMode Startup warmup mode (default `"prefix"`).
---@field primary_slot? integer Primary KV cache slot ID for `llama_cpp` (default `0`).

---@class WispResourcesConfig
---@field os_reserved_cores? integer Override physical cores reserved for OS/editor/LSP (`nil` = from active `profile`).
---@field min_avail_ram_mib? integer Override minimum available RAM reserve in MiB (`nil` = from active `profile`).
---@field max_ram_pct? integer Override maximum percentage (`10..=95`) of available RAM budgeted for models (`nil` = from active `profile`).
---@field max_swap_used_mib? integer Swap ceiling in MiB before triggering pressure compaction (default `512`; `0` = strict zero-swap).
---@field harness_cpus? integer[] Explicit logical CPU IDs pinned to `wispd` + tools (`nil` = auto non-inference CPUs).
---@field subagent_mode? WispSubagentMode Core allocation between primary and fast subagent (default `"reserved_core"`).

---@class WispAgentConfig
---@field max_steps? integer Default max steps per `wisp run` session (default `8`).
---@field auto_approve? boolean Auto-approve file edits and shell commands by default (default `false`).
---@field compaction_trigger_tokens? integer Rolling history compaction token trigger (`nil` = auto from context budget).
---@field default_harness? string Default custom Lua harness name or standalone `.lua` script path.

---@class WispRoleSpec
---@field model? string Target model identifier override for this role.
---@field tier? WispTier Base routing tier (`"fast"` or `"think"`).
---@field threads? integer CPU thread override.
---@field num_ctx? integer Context window override.
---@field lifeline? WispChildLifeline Retention policy after turn completion.
---@field idle_ttl_secs? integer Idle TTL seconds when `lifeline == "idle_ttl"`.
---@field system_prompt? string Optional role-specific system prompt.
---@field reasoning_effort? WispReasoningEffort Reasoning effort (`"off"`, `"low"`, `"high"`).
---@field max_tokens? integer Maximum generated tokens.
---@field temperature? number Sampling temperature.

---@class WispOrchestratorConfig
---@field mode? WispOrchestrationMode Orchestration topology (default `"auto"`).
---@field child_lifeline? WispChildLifeline Default child lifeline policy (default `"free_immediately"`).
---@field idle_ttl_secs? integer Default grace period in seconds when `child_lifeline == "idle_ttl"` (default `30`).
---@field child_slot? integer KV cache slot ID assigned to child turns (default `0`).
---@field spawn_child_server? boolean Auto-spawn `fast_backend` server on demand when unreachable (default `false`).
---@field roles? table<string, WispRoleSpec> Named custom child/subagent roles.

---@class WispToolsConfig
---@field max_tools? integer Hard cap on built-in tools exposed to the model (`nil` = adaptive).
---@field enabled? string[] Optional explicit allowlist of built-in tool names.
---@field disabled? string[] Built-in tool names excluded from schemas and execution (default `{}`).
---@field command_timeout_secs? integer Default timeout in seconds for `run_command` (default `30`).
---@field find_ignore? string[] Directory/file names skipped by `find_files` (default `{ ".git", "target", "node_modules" }`).
---@field git_diff_context? integer Unified diff context lines returned by `git_diff` (default `3`, max `20`).

---@class WispVerifyConfig
---@field auto_verify? boolean Run post-edit verification automatically after edits (default `true`).
---@field lsp_diagnostics? boolean Query connected IDE LSP diagnostics during verification (default `true`).
---@field command? string Optional shell verification command (e.g. `"cargo check --quiet"`).
---@field timeout_secs? integer Verification command timeout in seconds (default `30`).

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

---@class WispSandboxConfig
---@field capabilities? WispCapability[] Granted host permissions (default `{ "fs_read", "ide_rpc", "infer" }`).
---@field max_instructions_per_hook? integer Max Lua VM instructions per hook/tool call (default `250000`).
---@field max_memory_kib? integer Max Lua heap memory in KiB (default `16384`).

---@class WispModeSpec
---@field description? string Explicit human-readable explanation of what this mode configures and protects.
---@field os_reserved_cores? integer Physical cores reserved strictly for OS/desktop/editor.
---@field min_avail_ram_mib? integer Minimum available RAM floor (MiB) protecting OS and page cache.
---@field max_ram_pct? integer Maximum percentage (`10..=95`) of available RAM allocated to model budgets.
---@field max_threads? integer Maximum inference thread cap for this mode.
---@field max_ctx_cap? integer Maximum context window (`num_ctx`) cap for this mode.
---@field nice_level? integer OS `nice` priority applied to tool/build child processes (`-20..=19`).
---@field daemon_worker_threads? integer Tokio daemon worker thread count (`1..=4`).
---@field concurrency_gate? WispConcurrencyGate Build-vs-inference concurrency gate for this mode.

---@alias WispModeFactory fun(sys: WispSysInfo): WispModeSpec

---@class WispSetupConfig
---@field profile? WispProfileName Active hardware/OS profile preset or custom mode name (default `"daily_driver"`, defined explicitly in `lua/profiles.lua`).
---@field backend? WispBackendConfig Primary inference backend configuration (supports `llama_cpp`, `ollama`, `openai`, `mock` over `http://`, `https://`, `unix://`).
---@field fast_backend? WispBackendConfig Optional fast/sidecar backend configuration (same fields as `backend`; used for fast tier and orchestrator workers).
---@field models? WispModelsConfig Model selection, thread, context, slot, and warmup defaults.
---@field resources? WispResourcesConfig Hardware and OS resource guardrails overriding the active `profile`.
---@field agent? WispAgentConfig Multi-turn agent loop defaults (`max_steps`, `auto_approve`, compaction, default harness).
---@field orchestrator? WispOrchestratorConfig Orchestrator routing, child lifelines, and named roles.
---@field tools? WispToolsConfig Built-in tool exposure and timeout policy.
---@field verify? WispVerifyConfig Post-edit verification pipeline settings.
---@field ide? WispIdeConfig Universal IDE bridge (`wisp-ide`) settings.
---@field prompt? WispPromptConfig System/user prompt and backend template customization.
---@field sampling? WispSamplingProfiles Per-reasoning-effort sampling curves.
---@field sandbox? WispSandboxConfig LuaJIT sandbox capabilities and resource limits.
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
---@field name string Unique tool function name exposed to the model.
---@field description string Concise tool description shown in JSON tool schemas.
---@field capability? WispCapability Capability required to run this tool (default `"fs_read"`).
---@field parameters? table JSON Schema object describing tool arguments.
---@field execute fun(args: table, ctx: table): { output: string }|table Tool implementation callback.

---@class WispHarnessContext
---@field session_id string Active session UUID.
---@field prompt string User prompt text.
---@field stdin_context? string Piped stdin context if supplied.
---@field cwd string Working directory.
---@field auto_approve boolean Effective auto-approve flag.
---@field max_steps integer Effective step limit.
---@field editor? WispIdeSnapshot Initial IDE snapshot if connected.

---@class WispHarnessSpec
---@field description? string Short description shown in diagnostics/help.
---@field run fun(ctx: WispHarnessContext): { text?: string }|table Custom harness entrypoint.

---@class WispChatMessage
---@field role "system"|"user"|"assistant"|"tool"
---@field content string
---@field tool_call_id? string

---@class WispInferOpts
---@field role? string Target role (`"think"`, `"fast"`, or registered role name).
---@field model? string Explicit model override.
---@field messages WispChatMessage[] Ordered chat messages.
---@field sampling? WispSamplingOverride Sampling overrides.
---@field id_slot? integer KV cache slot ID.
---@field cache_prompt? boolean Reuse KV prompt prefix (default `true`).
---@field reasoning_effort? WispReasoningEffort Reasoning effort (`"off"`, `"low"`, `"high"`).
---@field preserve_thinking? boolean Preserve thinking trace in tool loops.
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

---@class WispChildRunOpts
---@field child_id? string Logical child identifier.
---@field role? string Role name.
---@field model? string Model identifier override.
---@field prompt? string User prompt for child task.
---@field system_prompt? string Optional system prompt.
---@field messages? WispChatMessage[] Full message list (overrides `prompt`/`system_prompt`).
---@field lifeline? WispChildLifeline Override retention policy.
---@field idle_ttl_secs? integer Idle TTL seconds when `lifeline == "idle_ttl"`.
---@field id_slot? integer KV cache slot ID.
---@field max_tokens? integer Max tokens to generate.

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
---@field unload fun(model?: string): { unloaded: string } Best-effort unload of an inactive model.

---@class WispVerifyApi
---@field run fun(opts?: { command?: string, timeout_secs?: integer }): { ok: boolean, exit_code: integer, output: string } Run bounded verification shell command.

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
---@field setup fun(opts: WispSetupConfig) Deep-merge declarative configuration into `wisp`.
---@field on fun(event: WispHookEvent, fn: fun(payload: table): table?) Register a lifecycle hook callback.
---@field register_tool fun(spec: WispToolSpec) Register a custom Lua tool exposed to the agent.
---@field register_harness fun(name: string, spec: WispHarnessSpec) Register a custom execution harness (`wisp run --harness`).
---@field register_role fun(name: string, spec: WispRoleSpec) Register a named orchestrator/child role.
---@field register_mode fun(name: string, spec_or_fn: WispModeSpec|WispModeFactory) Register or override a machine profile/mode.
---@field infer fun(opts: WispInferOpts): WispInferResult Execute a streaming inference turn via the Host SDK.
---@field tool fun(name: string, args?: table): { output: string, truncated: boolean, summary: string } Invoke a built-in Rust tool.
---@field child WispChildApi
---@field models WispModelsApi
---@field verify WispVerifyApi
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
