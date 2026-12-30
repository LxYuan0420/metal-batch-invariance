---
quadrant: explanation
---

# How to find a batch-dependent token on Metal

A [short arithmetic prompt](../../data/prompts.jsonl) asks for the number
only. Qwen2.5-0.5B-Instruct 4-bit starts explaining the calculation anyway.
Run alone, it writes “1. First, we perform the multiplication”. With other
requests in the batch, it writes “1. **Parentheses**”. Both runs use greedy
decoding. What changed before the wording split?

The [stock recordings](../../results/worker-ablation/short/stock.jsonl.gz)
for `p003` have the same first 53 generated token IDs. The score of the
second token already differs. A regression test that compares text can miss
a numerical change for most of the generation.

## Measure repeatability before changing the batch

Start with one fixed set of requests. Keep the order, sampler, checkpoint,
engine and cache policy fixed. Repeat the entire batch. If repeats disagree,
changing the neighbors adds another variable.

The [M2 Max control](../../results/baseline-2027-01/summary.md#fixed-batch-repeat-controls)
matched every row in 20 of 20 repeats at batch 32. That control used
128-token inputs. It gives a noise check for that workload. It cannot rule
out drift on a different corpus or after restarting the engine. In fact,
[separate stock runs](../../results/worker-ablation/README.md#recorded-runs)
matched on IDs but disagreed on scores for three short targets.

Now change one target's neighbors and placement. Compare each mixed run
with its own solo reference. Count complete sequences first, then count
how many also match every chosen-token log probability.

![Agreement by checkpoint, length and batch size on Apple M2 Max](../../results/baseline-2027-01/agreement.png)

In the [baseline sweep](../../results/baseline-2027-01/README.md), 9,079
of 9,180 comparisons matched on every token. Only 215 also matched on
every chosen score. Slots reuse prompts, so these counts describe placements.
They do not estimate a failure probability for new users.

## Stop at the first unequal token

Return to [the short corpus](../../results/worker-ablation/README.md#recorded-runs).
Keep `p003` in the first slot and submit `p004` through `p034` after it.
At output index 53, compare the logprob of token 5512 (` First`) minus
that of 3070 (` **`). A positive gap favors “First”. After this step,
the model can be answering two different continuations.

| Worker | Solo ID | Batch 32 ID | Solo gap | Batch 32 gap |
| --- | ---: | ---: | ---: | ---: |
| Stock | 5512 | 3070 | +0.015625 | -0.03125 |
| Paged decode | 3070 | 5512 | -0.015625 | +0.03125 |
| QMM | 5512 | 3070 | +0.0625 | 0 |
| Both | 3070 | 3070 | -0.015625 | -0.015625 |

QMM stands for quantized matrix multiplication. A zero gap means the two *reported* scores tie. It cannot tell us whether
the logits used to select the token tied. Run this from the repository
root with Python to inspect all four pairs.

```python
import gzip
import json
from pathlib import Path

runs = Path("results/worker-ablation/short")
for worker in ("stock", "paged_decode", "qmm", "paged_decode-qmm"):
    with gzip.open(runs / f"{worker}.jsonl.gz") as stream:
        rows = [r for r in map(json.loads, stream) if r.get("prompt_id") == "p003"]
    solo, mixed = sorted(rows, key=lambda r: r["batch_size"])
    assert solo["token_ids"][:53] == mixed["token_ids"][:53]
    for row in (solo, mixed):
        scores = {p["token_id"]: p["logprob"] for p in row["top_logprobs"][53]}
        print(worker, row["batch_size"], row["token_ids"][53], scores[5512] - scores[3070])
```

## Check the same prompt inside the model

Compare the last real prompt token after each block. The
[block and operation traces](../../results/bisect-p003-m2-max.json)
use the same submitted prompts as the short run. Both backends reported
the same digest for the target's 16 input IDs. Each first found a
difference at block 0 with zero tolerance.

The standalone MLX-LM trace gives a finer view of that block.

| Last real token in block 0 | Largest absolute FP16 difference |
| --- | ---: |
| Input normalization | 0 |
| Query, key and value projections | 0 |
| Attention output before output projection | 7.62939e-06 |
| Output projection | 1.52588e-05 |

This narrows the search to the inputs and computation between the taps.
Only the final prompt position was observed. Earlier keys or values can
still differ. Standalone MLX-LM padded the batch to width 117. The native
worker packed the prompts and exposed only block outputs. The two used
different MLX versions. Neither trace follows the later decode step that
changed the wording.

## Isolate one decision, then repeat the full request

A useful operator experiment holds the target's data fixed. For example,
in [Qwen sparse attention](../../results/qsa-m2-max.md), a longer neighbor
changed the partition count from 32 to 16 at the same batch size. Eight
FP16 values changed. Repeating the call with the solo partition count
restored every value. The usual accuracy check against FP64 passed in
both cases. This separate experiment shows how to test a partition
decision. The arithmetic example uses a different attention path.

One tempting shortcut is to keep only the change that improves the most
prompts. In the [worker comparison](../../results/worker-ablation/README.md),
fixed paged decode raised agreement from 82 to 87 out of 100, yet it
reversed the direction of the flip on `p003`. QMM alone matched 83.
Together they matched all 100 sequences and all recorded scores. The
combined worker also changed 11 solo sequences relative to stock.

Test both properties before adopting a change. Does a request stay stable
as the batch changes? How often does the new solo answer differ from the
old one? The first result cannot answer the second question.

## Repeat the trace on a Mac

Run `make check-results` to check the [archived tables](../../results/INDEX.md)
on CPU. For a fresh trace, use the [offline engine environment](../../results/baseline-2027-01/README.md#reproduce-the-measurement)
and set `MODEL` to a local snapshot of `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
at [revision a5339a4](../../results/baseline-2027-01/checkpoints.json).
The dedicated worker traces prefill with a one-token generation limit.
Its context and memory budgets differ from the full worker comparison.

```sh
export HF_HUB_OFFLINE=1 VLLM_BATCH_INVARIANT=0 VLLM_NO_USAGE_STATS=1
export VLLM_METAL_MULTIMODAL_MODE=text-only MBI_VLLM_TRACE_LAYERS=1
export MBI_VLLM_KV_CACHE_MEMORY_BYTES=2147483648 MBI_VLLM_MAX_MODEL_LEN=2112
export MBI_VLLM_MAX_NUM_BATCHED_TOKENS=8192
mkdir -p runs/p003
python -m mbi bisect --model "$MODEL" --backend vllm-metal --granularity block \
  --prompts data/prompts.jsonl --prompt-index 3 --batch-size 32 --slot 0 \
  --tol 0 --out runs/p003/engine.json
```

Switch to the standalone environment with MLX 0.32.5 and MLX-LM 0.32.2.
Keep the same working directory and model path.

```sh
for level in block op; do
  python -m mbi bisect --model "$MODEL" --backend mlx-lm --granularity "$level" \
    --prompts data/prompts.jsonl --prompt-index 3 --batch-size 32 --slot 0 \
    --tol 0 --out "runs/p003/$level.json"
done
```

Compare the prompt digests in the two block reports before interpreting
the first layer. Read `first_bitwise_op` in `op.json`. To test whether
a change affects generation, rerun the [worker subsets](../../results/worker-ablation/README.md#reproduce)
and compare each worker against its own solo output.
