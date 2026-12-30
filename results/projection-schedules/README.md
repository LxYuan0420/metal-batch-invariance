# Fixed projection schedules on Apple M2 Max

Use 32-row tiles throughout an invariant Metal worker. Compared with the
16-row control, the trial cut total batch-32 time by **24.7%** while
keeping all 100 prompts identical to solo. Solo time increased **7.9%**.
Keep the smaller tile for standalone MLX-LM. Never select a schedule from
the live request count.

## Engine generation

The [stock and 16-row runs][control] and both 32-row runs used the
same 4-bit Qwen2.5-0.5B-Instruct snapshot, 100 prompts, slot zero
and 64 greedy tokens per target. Both fixed schedules used the same paged
decode replacement. Only the physical projection tile height changed
between them. Each schedule used its own solo reference.

| Schedule | Solo, 100 calls | Batch 32, 100 calls | Batch 32 / stock | Exact sequences |
| --- | ---: | ---: | ---: | ---: |
| Stock | 62.57 s | 122.49 s | 1.000× | 82/100 |
| Fixed 16 | 164.84 s | 211.90 s | 1.730× | 100/100 |
| Fixed 32 trial | 177.92 s | 159.64 s | 1.303× | 100/100 |
| Fixed 32 worker | 160.47 s | 160.60 s | 1.311× | 100/100 |

Both 32-row runs matched the 16-row run on every field except latency across
all 200 generation records. This includes token IDs, chosen scores and
top-five lists. Both fixed schedules changed 11 solo answers from stock.

Seven fresh worker pairs on prompts `p000` through `p031` gave a median
on/off latency ratio of **1.327×** (95% interval **1.159–1.469×**).
Median latency was 1.177 s stock and 1.491 s with 32-row tiles.
Each call returned 2,048 tokens. Each mode started a fresh worker,
discarded two warmups and timed one batch. The first pair started with
the flag on and subsequent pairs alternated order. The interval describes
variation across seven pairs on this single input batch. It uses the
smallest and largest paired ratios. [Individual timings](tile32-perf.json.gz)

Times sum the full generation calls for each batch size, excluding engine
startup. These measurements ran sequentially. The seven-pair interval
published for the 16-row control does not apply to the 32-row trial.
The engine used MLX 0.32.4 and vLLM-Metal 0.34.0. The initial trial and
timed pairs used a single change to the [control source][source], setting
`_TILE_ROWS` to 32. They retained the old operation label. The
[trial timings and manifest](decode-schedules.json.gz) record that scope.
The [worker confirmation](tile32.jsonl.gz) uses the new
`vllm_metal.qmm_tile32` label. Model fields use the checkpoint ID in
place of the local snapshot path.

## Cached decode

For a separate projection-only comparison, each trial began with a fresh
stock MLX-LM prefill. The timed step included all 169 projections, attention,
normalization, cache updates and greedy sampling. Each entry is the median
of nine alternating, synchronized candidate/stock latency ratios. Lower is
faster. Each candidate had its own stock control.

| Schedule | Batch 1 | Batch 2 | Batch 8 | Batch 32 |
| --- | ---: | ---: | ---: | ---: |
| 16-row tiles | 2.297× | 1.780× | 1.590× | 1.430× |
| 32-row tiles | 2.890× | 2.377× | 1.954× | 1.115× |
| One vector per matrix | 1.179× | 1.290× | 2.136× | 3.689× |
| Shared weights over 16-row matrices | 4.789× | 3.688× | 3.277× | 1.847× |

At batch 32, 32-row tiles submit one packed multiply per projection
instead of two. At batch 1, they compute 31 unused rows instead of 15.
In the isolated batch-32 measurements, the largest drops in overhead
relative to each schedule's stock control were 0.676 ms for 896 to 4,864
and 0.613 ms for 896 to 128. Each estimate multiplies the median paired
difference per call by 48 calls. The 4,864-to-896 projection lost its speed
advantage over stock. The [samples](decode-schedules.json.gz) include
the actual call counts, activation shapes and nine pairs for each group.
Isolated timings do not include overlap with other layers.

## Why a batch-size switch fails

On the checkpoint's packed 896-to-151,936 tied readout, compare the same
32 synthetic fp16 rows against the original stock singleton outputs.

| Schedule | Different output words out of 4,861,952 |
| --- | ---: |
| Vector | 0 |
| 16-row tiles | 8,076 |
| 32-row tiles | 1,405,957 |

The two fixed schedules therefore disagree on **at least 1,397,881**
words. Choosing the faster schedule separately for each batch size would
change the reference itself.

In the projection sweep, each fixed schedule matched its own solo rows in
all 420 cases. Stock differed in 262. The sweep covered seven shapes, fp16
and bf16, 4-bit and 8-bit affine weights, and 15 row counts from 1 to 64.
Across 7,875,648 output words, 16-row and 32-row tiles changed 720,217
and 3,141,197 words respectively against **stock** solo. The vector form
matched stock solo but incurred high batch-32 cost.

For batched tiles, a single output matrix can permit a split reduction
even with an explicit batch axis. Padding the same singleton to 16 instead
of 32 physical rows changed at least one word in 13 of 33 configurations.
Using at least two matrices matched solo in all 424 checks, including
projection batches of 799–801
rows. The readout was tested up to 32 rows. The extra padding and measured
cost exclude this form from the engine trial.

## Reproduce

The projection measurements used MLX and MLX-Metal 0.32.5, MLX-LM 0.32.2
and checkpoint revision `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`.
The MLX SHA in the archive identifies the release tag. The engine trial
used the [control environment][control]. Keep the two stacks separate.

In a disposable checkout of [the measured source][source], run the
following with the local checkpoint in `MODEL`. Repeat after changing
`_TILE_ROWS` in `mbi/kernels/quantized.py` from 16 to 32 for **all**
row counts. Use separate output directories for each run.

```sh
MBI_REQUIRE_METAL=1 pytest -m metal -k padded tests/test_qmm_invariant.py
mbi bench --compare-invariant --model "$MODEL" --batch-sizes 1,2,8,32 \
  --repeats 9 --out cost.json
```

For the engine measurement, use the same source and schedule in the
worker's import path. Run the command below with the offline environment.

```sh
VLLM_METAL_MULTIMODAL_MODE=text-only VLLM_BATCH_INVARIANT=1 \
  mbi run --backend vllm-metal --model "$MODEL" --quantization 4bit \
  --batch-sizes 1,32 --slots 0 --limit 100 --max-tokens 64 --out on.jsonl
mbi report on.jsonl --report on.md
VLLM_METAL_MULTIMODAL_MODE=text-only VLLM_BATCH_INVARIANT=0 \
  mbi perf --backend vllm-metal --model "$MODEL" --batch-sizes 32 \
  --max-tokens 64 --warmups 2 --repeats 7 --compare --out perf.json
```

To check the integrated worker on this branch, repeat the generation
and report commands without editing any constants. Confirm that the worker
reports `vllm_metal.qmm_tile32` and `vllm_metal.paged_decode`.

For the two broadcast controls, start with contiguous matrices. Give
each packed tensor a leading singleton dimension and call
`mx.quantized_matmul` with transposed weights. For the vector case,
reshape the input to `(M, 1, K)`. For the batched case, set
`T = max(2, (M + 15) // 16)`, zero-pad to `16 * T` rows and reshape
to `(T, 16, K)`. Flatten each result back to rows and keep the first M.
Generate weights and inputs with `mx.random.normal` using keys 200 and
199 respectively, then cast to the requested dtype. For each M, select
rows `(arange(M) + M) % pool_size` from a pool of 64 rows in the projection
sweep and 801 in the batched check. For the tied readout table, use the
first M of 32 synthetic rows and the checkpoint weights. The archive contains
the individual shapes, row counts and stored-word comparisons.

[control]: https://github.com/LxYuan0420/metal-batch-invariance/blob/e692a0ecdf39b01ee8d9616b5f6f287a80946662/results/acceptance/README.md
[source]: https://github.com/LxYuan0420/metal-batch-invariance/tree/e692a0ecdf39b01ee8d9616b5f6f287a80946662
