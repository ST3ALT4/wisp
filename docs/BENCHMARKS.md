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

Why the default placement splits cores: decode is memory-bandwidth bound and waits for the slowest thread, so `-t` stays on P-cores. Prefill is compute bound, so with `pure_ai` (or an explicit `threads_batch`) `-tb`/`-Cb` add the E-cores.

## 5. More tok/s on CPU: What Matters Most

In rough order of impact:

- **Model size dominates decode speed.** Each decoded token streams every active weight from RAM. Use the smallest model that does the job as `roles.main` and keep a big one as `roles.assistant`. MoE models (e.g. ~3B active parameters) decode like small dense models but need RAM for all experts.
- **Quantization:** Q4_0 / IQ4_XS are usually fastest on x86 (Q4_0 gets online repacking for AVX2/VNNI). Q4_K_M is a good quality default. Avoid Q8 for decode-bound use unless quality demands it.
- **Speculation is free speed for edits:** `speculative = { type = "ngram-mod" }` uses no extra RAM. A same-family 0.5B draft (`draft = ...`) helps more on novel text.
- **Fewer tokens beats faster tokens:** short system prompts and tool schemas (less prefill), `reasoning = "off"` for executor turns, tight `max_tokens`, tool-output truncation.
- **Keep the KV cache warm:** stable prompt prefixes (dynamic context last), `cache_prompt`, and `--cache-reuse 256` (wisp default) so compaction and mid-context edits don't force a full re-prefill.
- **OS:** performance power profile and AC power (laptops cap frequency hard on battery), transparent hugepages on, `load_mode = "mlock"` when RAM allows, and close memory-bandwidth-heavy apps (video in a browser).
- **Threads:** more is not better for decode. Past the memory-bandwidth limit, extra threads add sync overhead. Let `bench` decide.
