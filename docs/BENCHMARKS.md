# wisp Benchmarks & Evaluation Methodology

This document defines the target Service Level Objectives (SLOs), reproducible microbenchmarks, and agent reliability ablation suite for `wisp`.

> **Note:** Measured results will be appended here only after running the benchmark and evaluation scripts on real hardware. No synthetic or unmeasured figures are reported.

---

## 1. Systems & Latency Target SLOs

| Metric | Target SLO | Measurement Tool |
| :--- | :--- | :--- |
| CLI cold startup (`wisp --version`) | `< 10 ms` | `hyperfine` |
| UDS client round-trip (`wisp status` warm daemon) | `< 10 ms` | `hyperfine` + internal timer |
| Daemon idle RSS (no active inference) | `< 25 MiB` | `/proc/<pid>/statm` / `/usr/bin/time -v` |
| `tree-sitter` repo-map indexing throughput *(planned, not implemented)* | `> 1,000 files/s` | `criterion` |
| Deterministic event replay throughput *(Phase 5)* | `> 50,000 events/s` | `criterion` |

---

## 2. Inference Telemetry Captured Per Turn

Every streamed completion records exact backend timings in `InferenceStats` and persists them to the plain-text session store (`index.tsv` + `<session_id>.log`):
- `ttft_ms`: Time to first non-empty token delta (milliseconds).
- `prompt_tokens` & `prompt_eval_ms`: Prompt token count and prefill duration (measures AST context packer + KV-prefix savings).
- `decode_tokens` & `decode_ms`: Generated token count and decode duration (`decode_tok_s`).

---

## 3. Phase 5 Ablation Eval Plan

To quantify how much `wisp`'s systems pipeline improves local CPU coding agents over a naive harness:

1. **Baseline Mode:** Raw whole-file prompt stuffing + unconstrained JSON tool calls + no automated compile/LSP verify loop.
2. **Full `wisp` Mode:** `AdaptiveProfile` thread/KV governor + *(planned)* `tree-sitter` AST context packer + KV-prefix stabilization + constrained tool schema + fuzzy hunk patcher + automatic `verify.command` (e.g. `cargo check`) verify-repair loop.

Metrics evaluated across `Micro` (`<= 2B`), `Small` (`3B–6B`), and `Medium` (`7B–14B`) local models:
- **Pass@1 (%)** on curated Rust/Lua coding tasks
- **Valid Tool-Call Rate (%)**
- **Patch Apply Success Rate (%)**
- **Median Wall-Clock Time (s)** and **Peak Combined RSS (MiB)**

---

## 4. Tuning a Model on Your Machine (`wisp server bench`)

`wisp server bench [MODEL] [--quick]` measures one `models` entry (default `roles.main`):

1. **Thread sweep (`llama-bench -o jsonl`):** pp512 and tg128 for three layouts taken from the probed topology: all P-cores, P-cores minus one, and P+E. LP-E cores (below 60% of the top core's max frequency) are never used. Each layout is pinned with `-C <mask>`.
2. **Speculation A/B (`llama-server`):** one temporary server per `--spec-type` (`none`, `ngram-simple`, `ngram-mod`, `ngram-cache`, plus `draft-simple` if `speculative.draft` is set). Each gets a temperature-0 code-edit prompt where most of the output repeats the input. That is the common case for agent edits, and where speculation helps most. Decode tok/s and draft acceptance come from llama-server `timings`.
3. **Suggestion:** decode threads = fastest tg, prefill threads = fastest pp (if different), speculation = fastest type only if it beats `none` by ≥ 5%. Paste the printed line into `models.<key>`.

Why the default placement splits cores: decode is memory-bandwidth bound and waits for the slowest thread, so `-t` stays on P-cores. Prefill is compute bound, so with a mode that sets `prefill_e_cores = true` (`max` does) or an explicit `threads_batch`, `-tb`/`-Cb` add the E-cores.

## 5. More tok/s on CPU: What Matters Most

In rough order of impact:

- **Model size dominates decode speed.** Each decoded token streams every active weight from RAM. Use the smallest model that does the job as `roles.main` and keep a big one as `roles.assistant`. MoE models (e.g. ~3B active parameters) decode like small dense models but need RAM for all experts.
- **Quantization:** Q4_0 / IQ4_XS are usually fastest on x86 (Q4_0 gets online repacking for AVX2/VNNI). Q4_K_M is a good quality default. Avoid Q8 for decode-bound use unless quality demands it.
- **Speculation is free speed for edits:** `speculative = { type = "ngram-mod" }` uses no extra RAM. A same-family 0.5B draft (`draft = ...`) helps more on novel text.
- **Fewer tokens beats faster tokens:** short system prompts and tool schemas (less prefill), `reasoning = "off"` for executor turns, tight `max_tokens`, tool-output truncation.
- **Keep the KV cache warm:** stable prompt prefixes (dynamic context last), `cache_prompt`, and `--cache-reuse 256` (wisp default) so compaction and mid-context edits don't force a full re-prefill.
- **OS:** performance power profile and AC power (laptops cap frequency hard on battery), transparent hugepages on, `load_mode = "mlock"` when RAM allows, and close memory-bandwidth-heavy apps (video in a browser).
- **Threads:** more is not better for decode. Past the memory-bandwidth limit, extra threads add sync overhead. Let `bench` decide.

---

## 6. Measured Results

Host: 12 threads, 31 GiB RAM (about 25 GiB already in use by the resident models), `machine = "max"` (then named `pure_ai`), llama-server with Q4_K_M GGUFs, `-fa on`, q8_0 KV cache, `--cache-reuse 256`. Date: 2026-12-13. The box was serving live traffic, so treat these as a lower bound, not a clean-room figure.

### Systems (SLO check)

| Metric | Target | Measured | Notes |
| :--- | :--- | :--- | :--- |
| `wisp --version` cold start | < 10 ms | **7.5 ms** median, 8.7 ms p95 (n=200) | Includes ~3 ms of bash fork/exec overhead (measured with `true`) |
| `wisp status` (warm daemon) | < 10 ms | **7.9 ms** median, 8.9 ms p95 (n=50) | Same harness overhead included |
| Daemon idle RSS | < 25 MiB | **6.2 MiB** (peak 8.2 MiB) | `/proc/<pid>/status`, after 2 h uptime |

The daemon under test was the installed 0.1.3 build, and the CLI was a fresh `--release` build. Not measured: tree-sitter indexing and event replay (not implemented), and `wisp server bench` (it would have disturbed the live servers).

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
- **Chosen settings:** `threads = 5` (decode) and `threads_batch = 8` (prefill). The server runs under `taskset -c 0-4`, so `-tb 8` oversubscribes those 5 CPUs. The end-to-end run below still improved, but the gain is smaller than the 25% `llama-bench` shows.
- **End to end through `wisp` (3 runs):** cold 978-token prompt TTFT 27.2 s, about 36 tok/s prefill (up from 30.7 s and 32 tok/s with the earlier settings). Warm-prefix TTFT is 296-313 ms. Decode is 6.1-6.3 tok/s. A cold 38-token prompt took 2.6 s, slower than the earlier 1.6 s; this is likely noise from a first request after loading.
- **Not measured:** a HumanEval/SWE-bench style pass@1 (not run). Reasoning tokens are included in decode counts, so these tok/s figures are decode speed, not answer length.

### Lua runtime: `luajit` child process vs in-process `mlua` (2026-12-14, i7-10710U, release build)

Harness overhead only (no inference). Same `on_route` hook (`return { role = "main", step = ev.step }`) called 5000 times after 200 warm-up calls through `LuaWorker::call_hook`; three runs each, built from the commit before the switch and after it.

| | First load (start + `init.lua`) | One hook call |
| :--- | :--- | :--- |
| `luajit` child over NDJSON pipes | 1.51-1.56 ms | 28.4-30.8 µs |
| in-process `mlua` thread | 0.81-0.85 ms | 10.5-11.6 µs |

- About 2.6x less per hook call: no JSON text and no pipe round trip; values go straight between `serde_json::Value` and Lua tables.
- `wisp config show` (which evaluates `init.lua` in the CLI) did not change measurably: 3.3-5.7 ms per run either way, within noise. Starting `luajit` was never the expensive part of start-up.
- `luajit` is no longer needed at runtime; the LuaJIT VM is built into the binary (about 0.8 MB larger release binary).
