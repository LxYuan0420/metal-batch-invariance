# Greedy generation on Apple M2 Max

The worker flag removed all 18 batch-dependent token changes in this run.
**100/100** targets matched their own solo result with the flag on. Enabling
the flag also changed **11/100** solo answers. Pin the mode when comparing
results across runs.

The measurements here use the original **16-row** projection schedule.
The [32-row worker](../projection-schedules/README.md) reproduced every
recorded token and score while reducing total batch-32 time from 211.90 s
to 160.60 s. That is 31.1% above stock on these prompts.

## Agreement

Each of the 100 prompts ran alone and at slot zero with the next 31
prompts as neighbors, wrapping at the end of the corpus. Every target
produced 64 tokens. The unit of comparison is one complete token sequence.

| Worker operations | Identical sequences | Wilson 95% interval | Identical chosen scores | Identical top-five lists |
| --- | ---: | ---: | ---: | ---: |
| Stock | 82/100 | 73.3–88.3% | 181/6,400 | 101/6,400 |
| Fixed QMM and paged decode | 100/100 | 96.3–100% | 6,400/6,400 | 6,400/6,400 |

The score columns count positions with exactly equal recorded logprobs
or equal lists of token IDs and logprobs. They include positions after a
token change. They say nothing about unreported logits. The intervals
describe these prompt counts. Neighbor sets overlap.

First differing output token, one-based, among the 18 stock failures:

| Position | 3 | 11 | 16 | 18 | 20 | 22 | 23 | 25 | 31 | 36 | 40 | 47 | 54 | 59 | 62 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompts | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 2 |

At each first difference, both selected tokens appeared in both top-five
lists. In seven cases the reported scores strictly reversed their order.
The other eleven had equal scores for the two tokens in at least one list.
There were no first differences with the flag on.

Comparing **across modes** with `mbi compare` answers a different question.
Stock and fixed generation agreed on 89/100 solo answers and 85/100 batched
answers. The two modes used the same greedy sampler. The fixed path changes
floating-point reduction order.

## Cost at batch 32

The median paired slowdown was **1.926×** (92.6% extra time), with a
95% median interval of **1.761–1.980×**. Median batch latency was
1.069 s stock and 2.062 s with the flag on.

Each pair timed the same batch of prompts `p000` through `p031`. A fresh
worker per mode ran two warmups followed by one timed generation. Ordering
alternated, starting with the flag on. Latency covers the complete call,
including output conversion. Startup, warmups and shutdown are excluded.
All 14 timed batches produced 2,048 output tokens each.

The ratio is the median of seven paired on/off ratios. The two-sided 95%
order-statistic interval uses their minimum and maximum at this sample size.
It describes timing variation on one batch. It cannot estimate variation
across the corpus.

Across all 100 batch-32 calls in the accuracy runs, total generation time
rose from 122.49 s to 211.90 s (**1.730×**). The median ratio for matching
targets was 1.714×. These runs finished stock first and fixed second, so
the paired interval above does not apply. The [acceptance criteria](../../docs/SPEC.md#success-criteria)
require both exact sequences and less than 50% extra time. **The full
workload missed the time budget.**

| What changed | Evidence | Scope |
| --- | --- | --- |
| Both replacements | 82 to 100 identical sequences, 1.730× aggregate latency | This engine run |
| QMM alone | [1.375× per cached decode step at batch 32](../projection-cost-m2-max-mlx-0.32.5.md) | Separate MLX-LM measurement, MLX 0.32.5 |
| Paged decode alone | [Fixed and native kernel timings](../README.md#fixed-partition-decode-on-m2-max) | Isolated attention with resident KV pages |

The worker confirmed `vllm_metal.qmm` (16-row tiles) and `vllm_metal.paged_decode`.
Prefill attention, normalization and sampling stayed native. The isolated
measurements use different workloads. They cannot apportion the engine
slowdown or establish that both replacements are necessary.

## Reproduce

- Apple M2 Max, 30 GPU cores, 32 GiB unified memory, macOS 27.2.1 arm64.
- Python 3.12.7, MLX 0.32.4, MLX-LM `0.32.3.dev12+g4cfc64784`,
  vLLM `0.34.0+cpu` (`62d4bc3c7`), vLLM-Metal 0.34.0 with MLX GPU execution.
- `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, revision
  `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. The engine reported
  bfloat16, 64 maximum sequences, 8,192 batched tokens, chunked prefill
  enabled and prefix caching disabled.
- Greedy sampling, seed zero, five raw logprobs. The [100 prompts](../../data/prompts.jsonl)
  have SHA-256 `57481f728a7c32429d9a811d17d1bebfffe7ecc4f87159a3735c82e32980be27`.

The [stock run](off.jsonl.gz) and [fixed run](on.jsonl.gz) each start
with a manifest followed by 200 target records. [Paired timings](perf.json.gz)
include all trials. Local snapshot paths in model fields were replaced by
the checkpoint ID. Generation records are unchanged.

Inspect the archives from the repository root on a CPU:

```sh
mkdir -p runs/acceptance
for mode in off on; do
  gzip -dc "results/acceptance/$mode.jsonl.gz" > "runs/acceptance/$mode.jsonl"
  mbi report "runs/acceptance/$mode.jsonl" --report "runs/acceptance/$mode.md"
done
mbi compare runs/acceptance/off.jsonl runs/acceptance/on.jsonl \
  --report runs/acceptance/across-modes.md
gzip -dc results/acceptance/perf.json.gz | python -m json.tool
```

To reproduce the 16-row schedule, use the
[measured revision](https://github.com/LxYuan0420/metal-batch-invariance/tree/e692a0ecdf39b01ee8d9616b5f6f287a80946662).
Check that the worker reports `vllm_metal.qmm`. Other tile sizes can change
the solo reference. Set `MODEL` to the local snapshot and use the
[offline worker environment](../../docs/reference/invariant-mode.md#offline-vllm-metal-workers).

```sh
mkdir -p runs/measured
export VLLM_METAL_MULTIMODAL_MODE=text-only
for flag in 0 1; do
  VLLM_BATCH_INVARIANT=$flag mbi run --backend vllm-metal --model "$MODEL" \
    --quantization 4bit --limit 100 --batch-sizes 1,32 --slots 0 \
    --max-tokens 64 --out "runs/measured/flag-$flag.jsonl"
done
VLLM_BATCH_INVARIANT=0 mbi perf --backend vllm-metal --model "$MODEL" \
  --batch-sizes 32 --max-tokens 64 --warmups 2 --repeats 7 --compare \
  --out runs/measured/perf.json --report runs/measured/perf.md
```
