---
quadrant: explanation
---

# Why paged decode changes at 513 tokens

On the 30-core M2 Max, the same 513-token KV cache produced different fp16
attention output when the request ran alone and in a batch of 32. The
native diagnostic recorded two 512-token partitions for the solo call and
one unsplit launch for the batch. All 32 rows changed. At 512 tokens, every
tested batch matched. Both KV block sizes, 16 and 32, gave the same result.
[Measured cells, dispatches and heatmap](https://github.com/LxYuan0420/metal-batch-invariance/blob/126078e2b46796f07f443a2097e8b9afe54934cf/results/README.md#native-paged-decode-on-m2-max)

## How the engine chooses the reduction

All source locations below are relative to `vllm_metal/metal/` at vLLM-Metal
0.34.0 commit `d1447c4a539b86166ae85293d269fbdfada47753`. The installed
native extension's SHA-256 was
`8766e8b02e0745c1157297f93a8cb432b3666bf8a501a0cf285d9b83bb45027b`.
The experiment used 14 query heads, two KV heads and a head dimension of
64. That shape takes the per-token path. The separate GQA decoder admits
specific head and block geometries in `ops_internal.h:48–56` and
`paged_attention.cpp:835–868`.

| Step | Decision for one query token per request | Source |
| --- | --- | --- |
| Count partitions | With a 512-token partition, P = ceil(longest sequence length / 512). At 512 tokens, P = 1. At 513 tokens, P = 2. | `constants.py:4`, `paged_attention.cpp:805–806` |
| Check available parallel work | Split when P ≥ 2 and query heads × total query tokens < 8 × GPU cores. With this geometry and 30 cores, the rule predicts a split through B=17 (238 threadgroups) and an unsplit launch from B=18 (252). | `paged_attention.cpp:825–828`, `paged_attention_kernels.h:324–330` |
| Run unsplit | One launch processes each request and head across its context and writes the final output. | `paged_attention.cpp:1086–1104` |
| Run split | The first launch writes per-partition attention in the query dtype and softmax statistics in fp32. A second launch rescales and combines those partial results. | `paged_attention.cpp:1106–1141`, `kernels_v2/pagedattention.metal:1233–1242,1952–2011` |

The split changes both the grouping of the softmax sums and where the fp16
partial output is rounded. A request can therefore produce different
output bits even with identical query and KV inputs.
(`kernels_v2/pagedattention.metal:1180–1242,1952–2011,2067–2076`.)

## Reproduce the change

In the pinned engine environment, run the native sweep and compare the
513-token cells for B=1, 16 and 32. The JSON contains the selected kernel
for each launch and the indices of differing rows. The plot labels each
cell with its batched and solo partition counts. The full sweep recorded
20 differing cells out of 126, all above 512 tokens at B=32 or 64.
[Per-cell evidence](https://github.com/LxYuan0420/metal-batch-invariance/blob/126078e2b46796f07f443a2097e8b9afe54934cf/results/paged-decode-m2-max-v0.34.0.json.gz)

```bash
python -m mbi bench --op paged_decode --out runs/paged.json
```

To test the two batch sizes on either side of the predicted threshold, run
the smaller probe in the same environment. Each row uses its own solo
reference. The last column counts batch rows with at least one changed word.

```bash
python - <<'PY'
from mbi.microbench.paged_decode import Geometry, measure_cells
from mbi.microbench.paged_native import open_native_decode

with open_native_decode() as native:
    cells = measure_cells(native, (17, 18), (512, 513), (16,), Geometry())
print("tokens batch solo_partitions batch_partitions changed_rows")
for cell in cells:
    print(cell.sequence_length, cell.batch_size, cell.solo_dispatch.partitions,
          cell.batched_dispatch.partitions, len(cell.mismatching_rows))
PY
```

The M2 Max produced the following output.

```text
tokens batch solo_partitions batch_partitions changed_rows
512 17 1 1 0
512 18 1 1 0
513 17 2 2 0
513 18 2 1 18
```

A second run checked every B from 1 through 32 at lengths 512 and 513
for both 16- and 32-token KV blocks. At 512 every row matched. At 513
every row matched through B=17, then every row changed from B=18 through
B=32. The native dispatch record shows exactly where the partition count
changed. [All 128 measured cells](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/paged-decode-transition-m2-max-v0.34.0.json.gz)

## Keep the schedule stable for each request

For fixed inputs, model configuration and hardware, the request's own
length must determine its partition boundaries and merge order. A peer's
length or the total request count must not alter them. The alternatives
below are design choices. The benchmark measures the stock routing.

| Option | Cost and risk |
| --- | --- |
| Always use the 512-token split path | Reuses the producer and reducer. It allocates temporary outputs and statistics and needs a second launch where the unsplit path would have sufficed. The reducer's threadgroup memory increases with the partition count. See `paged_attention.cpp:563–603,1106–1141` and `paged_attention_kernels.h:376–380`. |
| Always use single-pass decode | Removes the partition buffer and merge. A long solo request with few heads exposes little parallel work across the GPU. See `paged_attention.cpp:1086–1104` and `paged_attention_kernels.h:314–330`. |
| Choose by each request's own length | Short requests can stay single-pass and long requests can keep fixed 512-token partitions. Mixed batches need routing that preserves each row's schedule. Using the longest request would reintroduce dependence on neighbors. See `paged_attention.cpp:805–828,1049–1141`. |

A length-only policy is a candidate for a fix. Its latency and bitwise
behavior across mixed lengths, GQA geometries and cache formats still need
measurement before enabling it.
