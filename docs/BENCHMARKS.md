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
| `tree-sitter` repo-map indexing throughput *(Phase 2)* | `> 1,000 files/s` | `criterion` |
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
2. **Full `wisp` Mode:** `AdaptiveProfile` thread/KV governor + `tree-sitter` AST context packer + KV-prefix stabilization + constrained tool schema + fuzzy hunk patcher + automatic `cargo check` / `tree-sitter` verify-repair loop.

Metrics evaluated across `Micro` (`<= 2B`), `Small` (`3B–6B`), and `Medium` (`7B–14B`) local models:
- **Pass@1 (%)** on curated Rust/Lua coding tasks
- **Valid Tool-Call Rate (%)**
- **Patch Apply Success Rate (%)**
- **Median Wall-Clock Time (s)** and **Peak Combined RSS (MiB)**
