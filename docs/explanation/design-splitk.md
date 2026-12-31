---
quadrant: explanation
---

# Fixed split-K

For a single row, a sequential dot product leaves little work to share
across the GPU. Split-K gives each output 32 parallel accumulators.
The partition boundaries stay the same when rows enter or leave a batch.

Try the two projections on a Mac with Metal.

```python
import mlx.core as mx
from mbi.kernels.metal_ops import split_k_matmul
from mbi.kernels.quantized import invariant_qmm

x = mx.ones((8, 4096), dtype=mx.float16)
w = mx.random.normal((1024, 4096), key=mx.random.key(42)).astype(x.dtype)
dense = split_k_matmul(x, w.T)
packed = mx.quantize(w, group_size=64, bits=4)
q4 = invariant_qmm(x, *packed, group_size=64, bits=4, strategy="split_k")
mx.eval(dense, q4)
```

## What stays fixed

One Apple GPU SIMD group computes one output. Lane `i` accumulates
features `i, i+32, i+64, ...` in FP32 with fused multiply-add. A lane
with no work contributes zero. The lanes add their partials at offsets
16, 8, 4, 2 and 1. Lane zero casts once to the input dtype. The partials
stay in registers, so there is no scratch matrix or second kernel launch.
Changing the batch size changes only the height of the grid.

For affine 4- and 8-bit weights each lane extracts a code and applies the
group scale and bias in the input dtype. Group sizes of 32, 64 and 128
are supported. The kernel never expands the full packed weight matrix.
Both kernels read contiguous rows along K. MLX may copy strided inputs.

Use the same strategy for every call, including the solo reference.
For example, in FP32 a sequential sum of `[2²⁴, 1, -2²⁴]` loses the one.
Here lanes zero and two cancel before the last addition, leaving one.

## Measured cost

Run from the checkout. No model weights are required.

```sh
uv run --frozen --extra metal python -m examples.bench_split_k --repeats 31
uv run --frozen --extra metal python -m pytest tests/test_kernel_plan_properties.py tests/test_locked_matmul.py tests/test_qmm_invariant.py
```

On an M2 Max with MLX 0.32.5, each entry below is the median of 31
paired time ratios (baseline divided by split-K). **Above 1 means
split-K was faster.** Each pair alternates which projection runs first.
Timings include dispatch and synchronization on resident FP16 inputs.
K was 4,096. The 4-bit weights used groups of 64. The locked 4-bit
baseline dequantizes on each call. The padded baseline uses 16 rows.

| Outputs | Rows | Dense vs locked | Dense vs stock | 4-bit vs locked | 4-bit vs stock | 4-bit vs padded |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 3.51 | 0.93 | 3.20 | 0.82 | 1.16 |
| 1,024 | 2 | 2.93 | 1.07 | 2.75 | 0.75 | 0.99 |
| 1,024 | 4 | 2.78 | 0.93 | 2.30 | 0.74 | 0.91 |
| 1,024 | 8 | 2.29 | 0.83 | 1.85 | 0.61 | 0.62 |
| 1,024 | 32 | 5.60 | 0.37 | 3.21 | 0.30 | 0.37 |
| 4,096 | 1 | 1.98 | 0.93 | 2.23 | 0.73 | 1.10 |
| 4,096 | 2 | 2.07 | 1.01 | 2.05 | 0.65 | 0.88 |
| 4,096 | 4 | 3.83 | 0.76 | 3.16 | 0.48 | 0.61 |
| 4,096 | 8 | 4.75 | 0.55 | 3.31 | 0.30 | 0.38 |
| 4,096 | 32 | 6.62 | 0.26 | 3.49 | 0.13 | 0.26 |

Split-K reached the 2× target against locked execution in 14 of the 16
cases with at most eight rows. The 4-bit path beat padding only at one
row. For larger batches, each row still reads and decodes its own copy
of each weight. Padding remains the default for quantized projections.

At 32 rows and 4,096 outputs, stock 4-bit MLX changed 4,602 of the
12,288 sampled words against solo calls. All fixed paths matched their
own solo calls. Separate tests move probes through batches of 1 to 256
rows and check FP16 and BF16 bits. These measurements cover individual
projections on one GPU. They do not establish model throughput or parity
across chips.

## Fixed native tiles

For larger batches, try the native MLX matrix product with a fixed number
of physical rows. This lets a matrix kernel reuse weights across rows.
The following call takes the same inputs as `split_k_matmul`.

```python
from mbi.kernels.metal_ops import padded_matmul

output = padded_matmul(x, w.T, tile_rows=32)
```

Choose 16 or 32 rows once, including for single prompts. At 33 rows a
32-row tile gives MLX two 32-row calls. The second has one real row and
31 zero rows. Both dense and packed projections strip padding before
joining results. The dense helper defaults to 32. The standalone
`invariant_qmm` default remains 16. The physical shape stays fixed while
MLX chooses the kernel, so repeat the checks after changing MLX or GPU.

```sh
uv run --frozen --extra metal python -m examples.bench_split_k --tiles --repeats 31
```

The same M2 Max setup gave these paired ratios (baseline time divided by
32-row time). Both tile sizes matched solo for every sampled row.

| Outputs | Rows | Dense vs stock | Dense vs 16 | 4-bit vs stock | 4-bit vs 16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 0.66 | 0.85 | 0.64 | 0.91 |
| 1,024 | 8 | 0.86 | 0.94 | 0.84 | 0.93 |
| 1,024 | 32 | 0.95 | 1.19 | 0.95 | 1.11 |
| 4,096 | 1 | 0.58 | 0.78 | 0.43 | 0.76 |
| 4,096 | 8 | 0.69 | 0.68 | 0.51 | 0.74 |
| 4,096 | 32 | 0.96 | 1.16 | 0.99 | 1.09 |

At 32 real rows the larger tile avoided a second launch. At one to eight
real rows, a 16-row tile spent less time on padding. Switching between
the two sizes during a run can change the reduction order.
