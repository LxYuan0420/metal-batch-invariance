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
