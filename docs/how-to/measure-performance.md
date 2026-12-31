---
quadrant: how-to
---

# Measure the cost of invariant mode

Compare the same workload with replacements on and off. Use a physical
Apple Silicon Mac and leave `VLLM_BATCH_INVARIANT` unset. Check [token
agreement](read-a-report.md) separately before interpreting timing results.

## MLX-LM

Run from the repository root with `uv`. This downloads a small checkpoint
on first use. To use local weights, replace the model ID with a directory.

```bash
uv run --frozen --extra metal mbi perf --backend mlx-lm --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --compare --batch-sizes 1,8,32 --max-tokens 16 --warmups 2 --repeats 9 \
  --out runs/perf.json --report runs/perf.md --plot runs/slowdown.png
```

By default the MLX-LM comparison changes greedy sampling. To time the same
operations as [a selected run](../reference/invariant-mode.md#run-one-configuration),
pass the same `--ops` list. Both sides then use stock sampling.

```sh
uv run --frozen --extra metal mbi perf --backend mlx-lm --model mlx-community/Qwen3.5-0.8B-4bit \
  --ops solo_qmm,unpad --compare --batch-sizes 1,8,32 --max-tokens 16 \
  --warmups 2 --repeats 9 --out runs/paired.json --report runs/paired.md
```

Without `--compare`, `--ops` times only the selected configuration. Check
the selected operations in each row. The stock row should show `none`.
At batch size one, `solo_qmm` calls the original projection. With equal
prompt lengths, including a single prompt, `unpad` leaves attention unchanged.
Timing covers generation, including per-batch setup. It excludes loading
weights and installing the selected projections.

Each pair uses the same batch of prompts. Mode order alternates after each pair.
The JSON includes each timed trial, the number of emitted tokens, and the selected
operations. The table reports latency percentiles, IQR, and aggregate output tokens/s.
The slowdown is the median paired on/off latency ratio. Its 95% interval uses
observed ratios as endpoints, with ranks chosen from the exact binomial distribution.
It needs at least six measured pairs per batch size and assumes independent pairs
from a stable workload. Warm-ups run separately for each mode and size.

MLX-LM's first-token time ends when the first non-stop output token reaches the
host. Peak memory is the process's MLX allocator high-water mark for the call,
including resident model weights. Unsupported observations appear as `null` in JSON.
Use `--mode off` or `--mode on` for a single mode. Fake comparisons exercise the
reporting path with zero installed operations.

## Did a faster first token hide a slower continuation?

Compare **Full call** with **After first token**. For each timed call,
subtract the time to the first token from total latency. The report then
compares these remaining times within each pair. They include host work
and the time until the last row finishes.

The second row needs first-token timing, positive remaining time and at
least two requested tokens per row. If any trial finishes early or lacks
these measurements, the row is omitted and `after_first_slowdown` is
`null` in JSON. Only full-call latency determines the budget verdict.

## Check a slowdown limit

Add `--budget configs/perf-budget.toml` to a real backend comparison.
The generation limit is 1.5 times stock for every requested batch size.
For example, to time projection and attention changes together, run

```sh
uv run --frozen --extra metal mbi perf --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --ops solo_qmm,unpad \
  --compare --batch-sizes 8,32 --max-tokens 16 --repeats 15 \
  --budget configs/perf-budget.toml --out runs/paired.json --report runs/paired.md
```

Read the selected operations and the 95% interval in the report. Each
batch size uses the first prompt with the same ordered fillers on both
sides. These timings cover one batch per size. Check additional prompts
separately before drawing conclusions about a model.

| Result | Meaning | Exit |
| --- | --- | ---: |
| `pass` | The entire interval is at or below the limit. | 0 |
| `exceeded` | Even the lower endpoint exceeds the limit. | 3 |
| `inconclusive` | The interval crosses the limit. Repeat on an idle machine with more pairs. | 4 |
| `incomplete` | At least one trial emitted fewer tokens than requested. Check for early stops. | 4 |

The command saves reports and raw timings before returning the verdict.
Any exceeded limit takes precedence over an unresolved batch. Omit
`--budget` to record measurements without a timing gate.

## Check the worker projections without a checkpoint

Run `uv run --frozen --extra metal python -m scripts.benchmark_qmm`.
It checks the 32-row affine 4-bit schedule against stock at the same
physical width. The two groups match Qwen2.5-0.5B's gate and up projections
(48 calls at 896 to 4864) and attention outputs (24 calls at 896 to 896).
Each call uses different resident weights. Both sides must first produce
the same finite FP16 output bits. The 25 measured pairs alternate order
and include dispatch and synchronization.

CI and the nightly Metal job report these ratios against `qmm_tile32`.
The runner may use a virtual GPU. Measure full generation and absolute
latency on physical hardware. Changing either limit in
`configs/perf-budget.toml` requires a PR with paired measurements, the
hardware and software versions, and a reason for the change.

### Find the cost of matching stock solo

To time each projection shape at batch 32 without loading a model, run

```sh
uv run --frozen --extra metal python -m scripts.benchmark_qmm --solo-profile runs/profile.json
```

This checks the shared-weight kernel against each native single-row
result before timing it against stock batched execution. The JSON holds
25 paired timings per shape. Multiply the difference per call by the
call count to find expensive layers. This command uses synthetic Q4
weights and has no budget gate. Use `mbi perf --compare` for full requests.

## vLLM-Metal

Use an environment with vLLM-Metal installed and set `MODEL` to your local checkpoint directory.
For [eligible vLLM-Metal workers](../reference/invariant-mode.md#offline-vllm-metal-workers),
leave `VLLM_BATCH_INVARIANT` unset and use `--compare`. Each pair starts one
worker per mode, one at a time. Each worker warms up and times one batch
of each requested size before shutdown. The first pair starts with mode on.
Startup and shutdown add wall time outside the reported latency. The on
measurement requires worker-confirmed replacements and refuses a stock fallback.

```bash
mbi perf --backend vllm-metal --model "$MODEL" --compare \
  --batch-sizes 32 --max-tokens 64 --out runs/paired.json
```
