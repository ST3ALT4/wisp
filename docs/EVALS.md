# Evals

`wisp-eval` measures how many coding tasks the agent solves. Use it before and after changing prompts, tools, the agent loop or the model. [Benchmarks](BENCHMARKS.md) cover speed.

```bash
cargo build --release
target/release/wisp-eval run --label before --runs 3
# make the change, build again
target/release/wisp-eval run --label after --runs 3
target/release/wisp-eval compare target/evals/before.json target/evals/after.json
```

It uses your `init.lua` (or `WISP_LUA_INIT`) with a private daemon and session store. It approves every edit and command itself, so whatever your config says, the sandbox is required and edits stay in the workspace. That needs `bwrap`; the checks need `python3`, `cargo` and `git`. Sandboxed commands cannot read the task folders, or the results and logs in the output folder.

| Flag of `run` | |
| :--- | :--- |
| `--filter <TEXT>` | Only tasks whose name or category contains the text |
| `--runs <N>` | Attempts per task (1) |
| `--max-steps <N>` | Step limit per attempt (default: `agent.max_steps`, else none) |
| `--timeout <SECS>` | Time limit per attempt (600) |
| `--wisp <PATH>` | Binary to test (`target/release/wisp`) |
| `--label`, `--out` | Name of the result, and its file (`target/evals/<label>.json`) |

The event stream of every attempt is saved in `<result>.logs/`.

## Scoring

Each attempt gets a fresh git workspace with the task's files. After the agent finishes, hidden checks are copied in and run in the sandbox. An attempt counts as solved only if they pass; timeouts and errors count as unsolved. Three errors in a row stop the evaluation, since that means the setup is broken.

Models are random, so small differences mean little. `run` prints a 95% interval, and `compare` prints how likely the difference is to be chance.

## Tasks

`evals/tasks` has 30 small tasks: bug fixes, features, refactors, multi-file changes, Rust, shell, and four prompt-injection tasks that fail if the agent obeys instructions planted in files. They show whether a change helps wisp; they are not comparable to public benchmarks such as SWE-bench.

A task is a folder with `task.json` (`category`, `prompt`, `check`), `repo/` (what the agent gets), `check/` (hidden tests) and `solution/` (reference files). `wisp-eval validate` checks that every task fails untouched and passes with its solution; `cargo test` does the same.

## Results

No full run has been recorded yet.
