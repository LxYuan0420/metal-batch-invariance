---
quadrant: explanation
---

# Why batching changes an affine quantized projection

On an Apple M2 Max, MLX 0.32.4 produced different fp16 output bits for the
same input row and the same 4-bit weights when the row count changed. For a
2048-input, 2048-output projection, the first difference in the measured
sweep was at M=14. M=2 matched the standalone row. Across the twelve
activation, weight and group-size combinations for this shape, 38.2–44.0%
of the sampled output words differed at M=14. [Measured shapes and output words](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#operators)

## Follow the dispatch

The source references below refer to `mlx/backend/metal/quantized.cpp` in
MLX at `36969c094354086e15d2a327a9c50feb20b9cf11` (0.32.4).
`QuantizedMatmul::eval_gpu` uses K input features and N output features.
For one shared weight matrix and contiguous inputs, M counts all input rows.
A 14-row prefill and 14 one-token requests can therefore present the same
M to the operator.

| Condition | Family selected |
| --- | --- |
| Transposed weights, M below `get_qmv_batch_limit(K,N)` | `dispatch_qmv` tries `qmv_quad` for certain short K values (64 or 128) and power-of-two bit widths. With multiple rows it can try `qmv_wide` when the mode and GPU support it. Otherwise it uses `qmv`. Affine wide QMV needs architecture generation 15 or newer. |
| Transposed weights, M at or above the limit | With one output matrix, `qmm_splitk` chooses the number of K partitions from the output tile count, K alignment and group size. It falls back to `qmm` when only one partition fits. Multiple output matrices go directly to `qmm`. |
| Non-transposed weights | The vector limit is 4. Below it, K < 1024 uses `qvm`, and larger K uses `qvm_split_k`. At M ≥ 4 the operator uses `qmm`. |
| Plain `qmm` | An available, aligned NAX implementation can handle supported modes and dtypes. Otherwise the matrix kernel computes output tiles. |

For K=N=2048 on the measured GPU (`applegpu_g14s`), M=1 through 13
select the ordinary QMV family. At M=14 with group size 64, a 32×32
output tile covers the row dimension and 64 tiles cover the columns.
`qmm_splitk` targets 512 threadgroups, giving eight partitions of 256
K elements. It writes fp32 partial sums, adds them in a second kernel and
converts to the output dtype. Changing the grouping of additions changes
where intermediate rounding occurs. Each kernel can repeat its own answer
while the two kernels disagree on the same row.

The M2 Max measurements locate the first changed bits for each tested shape.
The branch names above follow from the pinned source and input layout.
Identifying the dispatched pipeline directly requires a Metal trace. Later
revisions can add paths before the vector-limit test, so record the installed
MLX and Metal versions with a new result.

## Why the MLX version matters

Keeping the tile size fixed can repeat a result that has already lost
precision. In MLX 0.32.3, `qmm_splitk` stores partial sums in the output
dtype. MLX 0.32.4 keeps the partials in FP32 until after the merge.

The affine test uses small integers and scales of 1/8 or 1/4 so the
reference dot products are exact in FP32. On an M2 Max, 13 of 119 BF16
values differed from the once-rounded reference for 4-bit weights with
group size 64 on 0.32.3. Both 16-row and 32-row tiles gave the same
count. All 119 matched on 0.32.4 and 0.32.5. This checks accuracy
independently of whether adding neighbors changes a row.

Run the check in the environment under test.

```sh
python -m pytest -m metal tests/test_qmm_invariant.py -k strided_affine
```

## Run the standalone reproducer

Run the example on Apple Silicon with the measured MLX release.

```bash
uv run --isolated --no-project --with mlx==0.32.4 python examples/mlx_qmm_repro.py
```

The script fixes the weights and input pool, quantizes once, and compares
the first output row against its own M=1 result. It evaluates the whole
batch before reading that row. It prints the M=2 comparison and the first
mismatch through M=34, or reports that the range matched. The mismatch count
compares stored words. The maximum ULP distance counts representable fp16
steps between finite values, with the two encodings of zero at the same
position. [Standalone example](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/examples/mlx_qmm_repro.py)

On the measured M2 Max, this example printed the following output.

```text
MLX 0.32.4, Apple M2 Max, K=N=2048
M=2: 0/2048 words differ, max ULP distance 0
M=14: 781/2048 words differ, max ULP distance 173
```

## When a changed logit changes a token

Consider fp16 logits 1.0009765625 and 1.0. The first token wins by one
representable step. If the first logit rounds down by one step and the
second rounds up by one step, the second token wins. A changed word elsewhere
in the vector can leave the winner unchanged. The projection experiment
measures the changed words. End-to-end generation is needed to measure
how often such a change reaches the selected token.
