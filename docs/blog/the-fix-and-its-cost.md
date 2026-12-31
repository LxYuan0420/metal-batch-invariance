---
quadrant: explanation
---

# What it costs to keep one answer stable on Metal

For prompt `p065`, Qwen2.5-0.5B-Instruct always started with token IDs
5567 and 8286 in these runs. The third token depended on its neighbors.
The [stock worker](../../results/acceptance/off.jsonl.gz)
chose 98284 alone and 14796 with 31 neighbors. The
[fixed worker](../../results/projection-schedules/tile32.jsonl.gz)
chose 14796 both times. A test that required the old solo answer would
have rejected the stable result.

Look at the gap between the two candidates' reported log probabilities.
A positive gap favors 98284. Both candidates appeared in every top-five
list at this step, and both continuations still had the same prefix.

| Worker | Gap at solo | Gap at batch 32 |
| --- | ---: | ---: |
| Stock | +0.03125 | −0.03125 |
| Fixed | −0.1328125 | −0.1328125 |

Read the four records from the repository root with Python alone.

```python
import gzip
import json

for path in ("acceptance/off", "projection-schedules/tile32"):
    with gzip.open(f"results/{path}.jsonl.gz", "rt") as f:
        next(f)  # manifest
        for row in map(json.loads, f):
            if row["prompt_id"] == "p065":
                scores = {t["token_id"]: t["logprob"] for t in row["top_logprobs"][2]}
                print(path, row["batch_size"], row["token_ids"][:3], scores[98284] - scores[14796])
```

The sign change rules out a tie at this step. It tells us where the
decision changed. To learn which operation moved the scores, we need a
test that holds that operation's inputs fixed.

## Start with a single row

Consider a separate example from [Qwen sparse attention](../../results/qsa-m2-max.md).
Keep the target query, visible tokens, selected groups, cache pages and
slot fixed. Keep the batch size at two. Replace a 32-token neighbor with
one that sees 2,305 tokens.

The launcher estimates parallel work across the whole grid. With
the longer neighbor it split the target's keys and values across
16 partitions instead of 32.
Eight of 4,096 FP16 output values changed relative to solo. In BF16,
one changed. With a short neighbor the target matched in both formats. The short row itself changed in FP16.

The [probe](../how-to/check-qsa.md) makes three comparisons
that help distinguish a scheduling effect from an accuracy problem.

1. Replay the target alone between launches. Check stored bits so even
   one changed value is visible.
2. Gather selected tokens from the original logical context and evaluate
   the row in [FP64](../../mbi/microbench/qsa_reference.py). Both layouts
   passed the accuracy check.
3. Repeat the two-row launch with the target's solo split count.
   Every difference in that row disappeared, including with the long
   neighbor first.

Keep this override in an isolated debug process. The existing split-KV
kernels stripe tiles across partitions and then merge the partials.
One split count applies to the **whole launch**. The 32-token neighbor
would use one partition alone. Forcing 32 for the target cannot also
reproduce that neighbor's solo schedule.

In the measured launcher, unsplit grids with at least 64 threadgroups bypass
the selector and write the result directly. With two groups per row,
32 rows reach that threshold even in pure decode. The measured mixed
case reached it with 31 prefill rows and one decode row.

This experiment ends at the attention output. The model that produced
`p065` uses a different attention path.

## Make the arithmetic independent of the neighbors

**Paged decode.** The ordinary [paged attention experiment](paged-attention-apple-silicon.md)
found a boundary at 513 tokens. Adding an eighteenth request changed
the answer. The [fixed decoder](../../mbi/kernels/paged_decode.py)
assigns each request chunks of 512 tokens. A 513-token request always
has two partial results, even when a longer neighbor needs more space.
The merge computes a common peak and rescales the partial softmax
sums in increasing chunk order.

```cpp
for (uint part = 0; part < count; ++part) {
    const size_t offset = base + size_t(part) * (D + 2);
    const float weight = exp(partials[offset + D] - peak);
    mass = fma(weight, partials[offset + D + 1], mass);
    numerator = fma(weight, partials[offset + channel], numerator);
}
```

**Quantized projection.** A matrix multiply can choose a different
reduction over the input width when the row count changes. Rounding
the whole input up to a multiple of 32 still exposes different sizes
to the dispatcher. The [worker](../../mbi/vllm_metal_patch.py) chooses
one tile height at startup. The [projection](../../mbi/kernels/quantized.py)
submits each tile separately and discards padded rows after the multiply.

```python
for start, stop in tile_spans(m, tile_rows):
    block = x[start:stop]
    rows = block.shape[0]
    if rows < tile_rows:
        block = mx.pad(block, ((0, tile_rows - rows), (0, 0)))
```

With 32-row tiles, a solo call computes 31 unused rows. A batch of
32 fills the tile. Switching to a smaller tile just for solo requests
would undermine the comparison. On the [same packed vocabulary weights](../../results/projection-schedules/README.md#why-a-batch-size-switch-fails),
the 16-row and 32-row paths differed on at least 1,397,881 output words
across 32 synthetic FP16 inputs.

**Dense projection.** The [reference kernel](../../mbi/kernels/metal_ops.py)
gives one thread a single output element and walks the input width in
order. Each fused multiply-add rounds once into an FP32 accumulator.

```cpp
float acc = 0.0f;
for (int k = 0; k < K; ++k) {
    const float x = float(lhs[a_start + k * lhs_strides[1]]);
    const float w = float(rhs[b_start + k * rhs_strides[0]]);
    acc = fma(x, w, acc);
}
```

This simple ordering makes a useful control. Its cost grows quickly
for wide projections.

## Three different timing questions

All measurements below used an Apple M2 Max. A ratio of 1.0 means equal
time. Each row compares against its own stock control.

| Timed work at batch 32 | Fixed / stock | Statistic |
| --- | ---: | --- |
| [Paged decode](../../results/README.md#fixed-partition-decode-on-m2-max), FP16, 2,048 tokens | 1.270× | Median of 12 paired ratios |
| [Dense projection](../../results/locked-matmul-m2-max-mlx-0.32.4.md), BF16, 512 inputs to 32,000 outputs | 13.08× | Ratio of two medians, seven calls each |
| [One cached MLX-LM step](../../results/projection-cost-m2-max-mlx-0.32.5.md), FP16, only quantized projections replaced, 16-row tiles | 1.375× | Median of seven paired ratios |

The first two rows time individual operations on MLX 0.32.4. The last
times a whole decode step on MLX 0.32.5 after a fresh stock prefill.
Adding isolated projection costs predicted 1.224× for that step. Even
within one runtime the estimate missed part of the cost. Multiplying
these ratios cannot predict the worker's latency.

## What a complete generation costs

The [offline worker runs](../../results/projection-schedules/README.md)
used vLLM-Metal 0.34.0 and MLX 0.32.4 with 4-bit Qwen2.5-0.5B-Instruct.
Each of 100 prompts generated 64 greedy tokens alone and at slot zero
with 31 neighbors. Both fixed workers replaced quantized projections
and ordinary paged decode. The sampler stayed unchanged.

| Worker | Exact sequences vs own solo | Total for 100 solo calls | Total for 100 batch-32 calls |
| --- | ---: | ---: | ---: |
| Stock | 82/100 | 62.57 s | 122.49 s |
| Fixed 16 rows | 100/100 | 164.84 s | 211.90 s |
| Fixed 32 rows | 100/100 | 160.47 s | 160.60 s |

Compared with stock, the integrated 32-row worker took **31.1% longer
at batch 32**. A solo call took **2.565× as long** on average. These totals
exclude startup and come from sequential runs. A [separate trial](../../results/projection-schedules/tile32-perf.json.gz)
alternated the order of seven warmed worker pairs on the same batch
and found a median ratio of 1.327×. The trial measures variation on
one batch. The totals cover the corpus.

All 6,400 chosen logprobs and top-five lists matched between solo and
batch 32 for each fixed schedule. Stock matched on only 181 chosen
logprobs and 101 top-five lists. These counts include positions after
the first token change, when the continuations can already differ.
Both fixed schedules changed 11 solo answers relative to stock. Keep
the mode and tile size with the test fixture. If an existing golden
answer changes, review the new output before adopting it.

## Limitations

- The [startup policy](../reference/support-matrix.md) admits full-attention
  Llama, Qwen2 and Qwen3 with BF16 activations and dense BF16 or uniform
  MLX affine 4-bit or 8-bit weights in groups of 32, 64 or 128. It refuses
  other model families, FP16 activations, GGUF, mixed formats, per-layer
  overrides and unknown quantization schemes.
- MoE, hybrid attention and GDN, MLA, multimodal inputs and sliding
  windows are outside that policy. The sparse attention probe is a
  standalone diagnostic.
- [Ordinary decode](../reference/invariant-mode.md#offline-vllm-metal-workers)
  requires one token per request, uncompressed KV, 16- or 32-token
  blocks and head width 64 or 128. Mixed batches still run native
  prefill and compute decode twice.
- One model, slot, device and prompt corpus cannot establish general
  serving performance, equality across machines or which of the two
  replacements was necessary. The [recorded scores](../../results/acceptance/README.md)
  cover the chosen token and top five candidates only.

For a kernel review, start with isolated replay and a high-precision
reference. If the test needs a stable token sequence under batching,
also run the full worker and time the batch sizes the application uses.
On this workload the same fix that met the [batch-32 budget](../SPEC.md#success-criteria)
more than doubled solo time.
