---
quadrant: explanation
---

# Compare fixed-row tiles with explicit dequantization

**Decision** — use 32-row packed tiles for new invariant Metal workers.
Keep 16 rows for standalone MLX-LM and replays of the original worker
operation. Stock inference is unchanged.

A change in the real row count can move a quantized projection between vector
and matrix kernels. For K=N=2,048 on the measured M2 Max, the first changed
output appeared at 14 rows. [Quantized dispatch study](../explanation/rca-quantized-matmul.md)

A fixed tile presents every call with the same number of rows,
including the final partial tile. Padding is discarded after the projection.
This keeps the weights packed. It costs extra work on short batches and
requires a test showing that padding cannot affect a real row. The existing
`mbi.kernels.plan.tile_spans` defines the padded boundaries.

At batch 32, a single tile avoids a second dispatch and the output join.
On a 4-bit Qwen2.5-0.5B workload the 32-row trial cut batched generation
time by 24.7% relative to 16 rows. Solo generation took 7.9% longer.
The two schedules produced different words on identical readout inputs,
so choosing by live batch size would violate the singleton contract.
Keep the schedule fixed across prefill, decode and replay. The operation
name also keeps resumed sweeps from mixing schedules.
[Measurements and controls](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/projection-schedules/README.md)

A second candidate dequantizes the weights and sends them to a dense
projection with a fixed reduction order. A materialized fp16 weight matrix
needs two bytes per weight. Four-bit packed values need half a byte each,
before scales, biases and padding. Compare both candidates' output words,
peak memory and warmed timings on the same model shapes before choosing a
default. [Reduction order](../explanation/reduction-order.md)
