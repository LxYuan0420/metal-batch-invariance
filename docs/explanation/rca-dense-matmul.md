---
quadrant: explanation
---

# Why a dense projection changes when a row joins a batch

A 512-input, 512-output fp16 projection on an M2 Max changed one stored
word when a second row joined the batch. The benchmark held the input
rows and weights fixed. It compared each row of `X @ W.T` with the
corresponding single-row projection.

## Follow the source decision

The line numbers refer to `mlx/backend/metal/matmul.cpp` at MLX 0.32.4,
revision `36969c094354086e15d2a327a9c50feb20b9cf11`. M counts input
rows, N counts output columns and K is the reduction dimension. The
measured inputs were contiguous, zero-offset X[M,K] and W[N,K].

| Condition in source order | Predicted family | Source lines |
| --- | --- | --- |
| One scalar output and contiguous vectors | Dot product | 1609–1619 |
| Transposed W, generation 15 or later, 2–15 rows, aligned fp16 or bf16 vectors and K divisible by four | Wide GEMV | 1401–1444, 1621–1645 |
| One row or one column | GEMV | 1646–1668 |
| One output matrix, no NAX, at least eight 16-wide K tiles, and K ≥ max(M,N). The output's 16×16 tile count must fit the architecture budget. | Split-K GEMM | 958–975 |
| Remaining shapes in the measured M2 Max grid | Regular GEMM | 1115, 1671 |

On the M2 Max, the architecture is `applegpu_g14s`. It falls below the
wide GEMV generation threshold and has a split-K budget of 2,048 output
tiles. The source predicts the family. The recorded numbers below are
comparisons of actual output words.

| M | N | K | Predicted family | Differing / compared fp16 words |
| ---: | ---: | ---: | --- | ---: |
| 1 | 512 | 512 | GEMV | 0 / 512 |
| 2 | 512 | 512 | Split-K | 1 / 1,024 |
| 32 | 512 | 512 | Split-K | 38 / 16,384 |
| 2 | 2,048 | 512 | Regular GEMM | 6 / 4,096 |
| 32 | 2,048 | 2,048 | Split-K | 192 / 65,536 |

Across the full fp16 and bf16 grid, 8,070 of 8,192 shapes had a changed
word. The downloadable table records every M, N, K, dtype and comparison.
[Full M2 Max results](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#dense-matmul-on-m2-max)

## Fix the order of additions

A split-K launch computes partial dot products across different sections
of K, then merges them. Each intermediate addition can round. A GEMV or
tiled GEMM can group the products differently, so even the same input and
weights can yield different fp16 output bits. A fixed-order implementation
gives each output element one fp32 accumulator, visits K in ascending
order and casts to fp16 once. Adding rows changes how many accumulators
run. Each accumulator still sees the same operands in the same order.

The cost example assigns one Metal thread to each output. This keeps the
accumulation order fixed and gives up the parallel reduction over K.
It checks every row against its own solo result and checks selected
elements against a scalar reference before timing. The timings include
dispatch and completion with inputs already on the device.

```bash
uv run --isolated --no-project --with mlx==0.32.4 python examples/dense_reduction_cost.py
```

## Measured latency on M2 Max

Each value is the median of 12 warmed calls on MLX 0.32.4. The two implementations alternated launch order. The ratio divides the sequential median by the stock median.

| M | N | K | Stock (µs) | Sequential (µs) | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 512 | 200.3 | 220.6 | 1.10 |
| 16 | 512 | 512 | 213.7 | 210.9 | 0.99 |
| 32 | 2048 | 2048 | 353.7 | 905.1 | 2.56 |

At M=32 and K=N=2,048, the single-accumulator implementation took 2.56 times as long as stock. The K=N=512 calls took about 200 µs including dispatch and synchronization, so the small cases give limited information about arithmetic throughput. The measured cost applies to this thread mapping and these three shapes.

## Check the reduction order

Solo and batched calls can agree even if both use the wrong reduction
order. For small matrices, `sequential_fma32` checks the specified order
independently. It represents each finite binary32 operand as an integer
multiple of 2⁻¹⁴⁹. It adds the exact product to the previous accumulator,
then rounds once to binary32, nearest even. Rounding a binary64 sum to
binary32 can lose the small term that breaks a tie.

The reference returns the accumulator. The test rounds it to the input
format and compares all 16 bits per output. On Apple M2 Max with MLX
0.32.5 and NumPy 2.5.5, all 364 words matched `locked_matmul` at
`c6cd28d` across fp16 and bf16. The seeded (M, K, N) cases were
(1, 64, 33), (3, 257, 7) and (4, 896, 32). The last case distinguishes
fp32 and fp64 accumulation in both formats. This sample does not test
device handling of subnormals or overflow. CPU cases cover those boundaries.

```bash
uv run --extra metal pytest tests/test_softfloat_oracle.py
```
