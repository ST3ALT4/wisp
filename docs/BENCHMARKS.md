# Benchmarks

wisp's job is to get as close as possible to the tok/s your hardware and model can reach. This page lists the targets for harness overhead, how to tune a model, and measured results. Only measured numbers are reported.

## Targets

| Metric | Target | Tool |
| :--- | :--- | :--- |
| CLI cold start (`wisp --version`) | `< 10 ms` | `hyperfine` |
| Client round-trip (`wisp status`, warm daemon) | `< 10 ms` | `hyperfine` |
| Daemon idle RSS | `< 25 MiB` | `/proc/<pid>/status` |

Every turn records `ttft_ms`, `prompt_tokens`, `prompt_eval_ms`, `decode_tokens`, `decode_ms` and cache hits in the session store, so `wisp --json ask` runs can be compared directly with raw backend timings.

## Tuning: `wisp server bench`

`wisp server bench [MODEL] [--quick]` measures one `models` entry (default `roles.main`):

1. **Thread sweep (`llama-bench -o jsonl`):** pp512 and tg128 for three layouts taken from the probed topology: all P-cores, P-cores minus one, and P+E. LP-E cores (below 60% of the top core's max frequency) are never used. Each layout is pinned with `-C <mask>`.
2. **Speculation A/B (`llama-server`):** one temporary server per `--spec-type` (`none`, `ngram-simple`, `ngram-mod`, `ngram-cache`, plus `draft-simple` if `speculative.draft` is set). Each gets a temperature-0 code-edit prompt where most of the output repeats the input. That is the common case for agent edits, and where speculation helps most. Decode tok/s and draft acceptance come from llama-server `timings`.
3. **Suggestion:** decode threads = fastest tg, prefill threads = fastest pp (if different), speculation = fastest type only if it beats `none` by ≥ 5%. Paste the printed line into `models.<key>`.

Why the default placement splits cores: decode is memory-bandwidth bound and waits for the slowest thread, so `-t` stays on P-cores. Prefill is compute bound, so with a mode that sets `prefill_e_cores = true` (`max` does) or an explicit `threads_batch`, `-tb`/`-Cb` add the E-cores.

## More tok/s on CPU

In rough order of impact:

- **Model size dominates decode speed.** Each decoded token streams every active weight from RAM. Use the smallest model that does the job as `roles.main` and keep a big one as `roles.assistant`. MoE models (e.g. ~3B active parameters) decode like small dense models but need RAM for all experts.
- **Quantization:** Q4_0 / IQ4_XS are usually fastest on x86 (Q4_0 gets online repacking for AVX2/VNNI). Q4_K_M is a good quality default. Avoid Q8 for decode-bound use unless quality demands it.
- **Speculation is free speed for edits:** `speculative = { type = "ngram-mod" }` uses no extra RAM. A same-family 0.5B draft (`draft = ...`) helps more on novel text.
- **Fewer tokens beats faster tokens:** short system prompts and tool schemas (less prefill), `reasoning_effort = "off"` for simple turns, tight `max_tokens`, tool-output truncation.
- **Keep the KV cache warm:** stable prompt prefixes (dynamic context last), `cache_prompt`, and `--cache-reuse 256` (wisp default) so compaction and mid-context edits don't force a full re-prefill.
- **OS:** performance power profile and AC power (laptops cap frequency hard on battery), transparent hugepages on, `load_mode = "mlock"` when RAM allows, and close memory-bandwidth-heavy apps (video in a browser).
- **Threads:** more is not better for decode. Past the memory-bandwidth limit, extra threads add sync overhead. Let `bench` decide.

---

## Measured results

Host: 12 threads, 31 GiB RAM (about 25 GiB already in use by the resident models), `machine = "max"`, llama-server with Q4_K_M GGUFs, `-fa on`, q8_0 KV cache, `--cache-reuse 256`. Date: 2026-12-13. The box was serving live traffic, so treat these as a lower bound, not a clean-room figure.

### Systems (SLO check)

| Metric | Target | Measured | Notes |
| :--- | :--- | :--- | :--- |
| `wisp --version` cold start | < 10 ms | **7.5 ms** median, 8.7 ms p95 (n=200) | Includes ~3 ms of bash fork/exec overhead (measured with `true`) |
| `wisp status` (warm daemon) | < 10 ms | **7.9 ms** median, 8.9 ms p95 (n=50) | Same harness overhead included |
| Daemon idle RSS | < 25 MiB | **6.2 MiB** (peak 8.2 MiB) | `/proc/<pid>/status`, after 2 h uptime |

The daemon under test was the installed 0.1.3 build, and the CLI was a fresh `--release` build. `wisp server bench` was not run here (it would have disturbed the live servers).

### Inference (via `wisp --json ask`, 3 runs per cell, `InferenceStats` from the store)

`ptok` counts only tokens that were not served from the KV cache. Decode tok/s = `decode_tokens / decode_ms`. Reasoning tokens are included in decode.

| Model | Scenario | TTFT | Prefill | Decode |
| :--- | :--- | :--- | :--- | :--- |
| Qwen3.5-35B-A3B (5 threads) | cold, 38-token prompt | 1.6 s | 24 tok/s | 6.4 tok/s |
| | cold, 978-token prompt | 30.7 s | 32 tok/s | 6.0 tok/s |
| | warm prefix (997 cached, 4 new) | **250-295 ms** | n/a | 6.0-6.4 tok/s |
| Qwen3.5-4B (2 threads) | cold, 15-token prompt | 2.0 s | n/a | 4.7 tok/s |
| | cold, 978-token prompt | 93.3 s (anomalous) | 10.5 tok/s | 4.2 tok/s |
| | warm prefix (997 cached, 4 new) | **580-710 ms** | n/a | 4.3-4.7 tok/s |

Takeaways:
- KV-prefix reuse is the dominant TTFT lever: the same 978-token prompt dropped from 30.7 s to about 0.29 s on the 35B once cached.
- The 35B MoE (about 3B active parameters, 5 threads) decodes faster than the dense 4B on 2 side-core threads, so thread budget matters more than parameter count here.
- The 93 s cold prefill on the 4B is much slower than its decode rate suggests. It ran while the box had under 7 GiB of available RAM, so memory pressure is the likely cause. It has not been re-run in isolation, so it is not a reliable figure.
- Decode speed is steady at about 6 tok/s (35B) and about 4.5 tok/s (4B), as expected for memory-bandwidth-bound decode.

### Tuned single-model run (2026-12-13, Qwen3.5-35B-A3B Q4_K_M, i7-10710U 6C/12T, nothing else loaded)

Run with only this model resident (daemon stopped), using `wisp server bench` followed by a `llama-bench` prefill sweep.

| Threads | Prefill pp128 (tok/s) | Decode (tok/s) |
| :--- | :--- | :--- |
| 5 | 22.0 | 6.2 (bench: 6.2) |
| 6 | 25.4 | n/a |
| 8 | **27.5** | n/a |
| 12 | 24.0 | n/a |
| 4 (P-1) | n/a | 6.0 |

- **Speculation:** `none`, `ngram-simple` and `ngram-mod` all decoded at 6.3 tok/s, and `ngram-cache` was slower at 5.7 (25% accepted). Nothing beat `none` by the 5% bar, so it stays off.
- **Chosen settings:** `threads = 5` (decode) and `threads_batch = 8` (prefill). The server runs under `taskset -c 0-4`, so `-tb 8` oversubscribes those 5 CPUs. The end-to-end run below still improved, but the gain is smaller than the 25% `llama-bench` shows. **Superseded:** the 2026-12-19 A/B below measured `-tb 8` about 25% slower than `-tb 5` on that pin, and wisp now caps `-tb` at the pinned prefill CPUs.
- **End to end through `wisp` (3 runs):** cold 978-token prompt TTFT 27.2 s, about 36 tok/s prefill (up from 30.7 s and 32 tok/s with the earlier settings). Warm-prefix TTFT is 296-313 ms. Decode is 6.1-6.3 tok/s. A cold 38-token prompt took 2.6 s, slower than the earlier 1.6 s; this is likely noise from a first request after loading.
- **Not measured:** a HumanEval/SWE-bench style pass@1 (not run). Reasoning tokens are included in decode counts, so these tok/s figures are decode speed, not answer length.

### Feature A/B through wisp (2026-12-19, same host and model, only the 35B loaded)

Branch daemon (release build), `wisp --json run --max-steps 1` with a one-word reply, stats from `inference_completed`. Each row is a daemon restart (cold llama-server, so its host prompt cache is empty too). The prefix is 1218 tokens (system + tools); the first turn adds 39 tokens, the `--continue` turn 63.

| Variant | Server argv | Cold prefix prefill (warm-up) | 1st turn TTFT | `--continue` TTFT | Decode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `threads_batch = 8`, before the cap | `-t 5 -tb 8` | 48.4-50.4 s (~24.5 tok/s) | 5.4-5.5 s | 6.2-6.7 s | 6.1-6.2 tok/s |
| `threads_batch = 5` | `-t 5` | 37.5 s (32.5 tok/s) | 3.15 s | 4.08 s | 6.2 tok/s |
| `threads_batch` unset (auto) | `-t 5` | 40.9 s (29.8 tok/s) | 3.14 s | 4.09 s | 6.1 tok/s |
| `threads_batch = 8`, with the cap | `-t 5` | 38.7 s (31.5 tok/s) | 3.29 s | 4.10 s | 6.1 tok/s |
| `cache_reuse = 0` (`-tb 8`) | `-t 5 -tb 8` | 49.0 s | 5.44 s | 6.50 s | 6.1 tok/s |
| warm-up off (`preload = false`) | `-t 5 -tb 8` | none at start | **52.2 s** (+~15 s load) | 6.53 s | 6.2 tok/s |

- **Prefill threads:** `-tb` above the pinned CPU count was the largest single loss: about 25% slower bulk prefill and +2.3 s on every short turn. `build_llama_server_argv` now caps `-tb` at `batch_cpus.len()`.
- **Prefix warm-up:** saves the whole cold prefill on the first turn (52 s → 3-5 s TTFT) as long as the user takes longer than the warm-up (~40 s) to send it. Warm-up runs only when main has `preload = true`.
- **Exact repeats** (same prefix and prompt) reuse 1240 tokens: TTFT 330-350 ms.
- **`--cache-reuse 256`:** no measurable effect (5.44 vs 5.49 s, 6.50 vs 6.73 s). Qwen3.5 is a hybrid recurrent model, and llama.cpp can only roll its state back to saved checkpoints, so chunk reuse doesn't apply. It should still help dense models.
- **Rollback cost (raw llama-server, `-tb 8`):** after a 1.9k-token system prompt, a new user message that diverges from the cached one prefilled ~41 tokens in 5.6-5.9 s. Appending after the cached prompt (small rollback) took 2.4 s for 38 tokens. `cache_prompt: false` re-prefilled 1920 tokens in 85.5 s. wisp's first-turn TTFT (5.55 s) matched the raw 5.8 s.
- **Continued chats:** history stores the user prompt without the `<context>` suffix that was sent, so a continued turn diverges at the previous user message. Raw replay: 70 tokens re-prefilled (7.0-7.2 s) vs 45 (6.2 s) if history kept the sent text.
- **Harness overhead:** wall clock minus (TTFT + decode) is 40-55 ms per run, including CLI process start, session setup, Lua and prefix build. wisp's `ttft_ms` is within 15 ms of llama-server's `prompt_ms`.
- **`load_mode = "mlock"`:** not in effect. `RLIMIT_MEMLOCK` is 8 MiB (shell and `wispd.service`) and `VmLck` is 0. At the time, llama-server's warning was lost because its stderr went to `/dev/null` (fixed: see below).

### After the fixes (2026-12-19, same host and method, real `init.lua` without `threads_batch`)

Server argv `-t 5 -c 16384` (was `-t 5 -tb 8 -c 4096`). Presets set `max_prompt_tokens = 3072`, so the token budget and the 1218-token prefix are unchanged.

| Metric | Before (`-tb 8`, 4096 ctx) | `-tb 5` only | Now |
| :--- | :--- | :--- | :--- |
| Cold prefix prefill (1218 tok) | 48.4-50.4 s | 37.5 s | 38.0 s |
| 1st turn TTFT | 5.4-5.5 s | 3.15 s | 3.14 s |
| `--continue` TTFT | 6.2-6.7 s | 4.08 s | **3.58-3.73 s** |
| `--continue` cached / new tokens | 1205 / 63 | 1205 / 63 | **1240-1280 / 44** |
| Context window (server and profile) | 4096 | 4096 | **16384** |
| llama-server RSS | 20.6 GB | 20.6 GB | 22.2 GB |
| Decode | 6.1-6.2 tok/s | 6.2 tok/s | 6.1 tok/s |
| Harness overhead (wall - TTFT - decode) | 40-55 ms | 49-50 ms | 18-22 ms |

- Continued turns now reuse the previous user message (it is stored as sent), so each follow-up prefills 19 fewer tokens and starts about 0.4-0.5 s sooner.
- The context window is 4x larger at the same prompt size: there is more room for history and tool output before compaction, at the cost of ~1.6 GB more KV memory.
- `load_mode = "mlock"` still cannot lock (RLIMIT_MEMLOCK 8 MiB). Now wisp says so at startup and in `wisp doctor`, and llama.cpp's own warning is in `~/.local/state/wisp/llama/<model>.log`.

### Lua runtime: `luajit` child process vs in-process `mlua` (2026-12-14, i7-10710U, release build)

Harness overhead only (no inference). Same `on_route` hook (`return { role = "main", step = ev.step }`) called 5000 times after 200 warm-up calls through `LuaWorker::call_hook`; three runs each, built from the commit before the switch and after it.

| | First load (start + `init.lua`) | One hook call |
| :--- | :--- | :--- |
| `luajit` child over NDJSON pipes | 1.51-1.56 ms | 28.4-30.8 µs |
| in-process `mlua` thread | 0.81-0.85 ms | 10.5-11.6 µs |

- About 2.6x less per hook call: no JSON text and no pipe round trip; values go straight between `serde_json::Value` and Lua tables.
- `wisp config show` (which evaluates `init.lua` in the CLI) did not change measurably: 3.3-5.7 ms per run either way, within noise. Starting `luajit` was never the expensive part of start-up.
- `luajit` is no longer needed at runtime; the LuaJIT VM is built into the binary (about 0.8 MB larger release binary).
