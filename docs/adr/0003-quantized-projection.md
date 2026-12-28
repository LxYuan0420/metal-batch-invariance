---
quadrant: explanation
---

# Compare fixed-row tiles with explicit dequantization

**Status** — candidates under measurement. Production selection is open.

A change in the real row count can move a quantized projection between vector
and matrix kernels. For K=N=2,048 on the measured M2 Max, the first changed
output appeared at 14 rows. [Quantized dispatch study](../explanation/rca-quantized-matmul.md)

A fixed-tile candidate presents every call with the same number of rows,
including the final partial tile. Padding is discarded after the projection.
This keeps the weights packed. It costs extra work on short batches and
requires a test showing that padding cannot affect a real row. The existing
`mbi.kernels.plan.tile_spans` defines the padded boundaries.

A second candidate dequantizes the weights and sends them to a dense
projection with a fixed reduction order. A materialized fp16 weight matrix
needs two bytes per weight. Four-bit packed values need half a byte each,
before scales, biases and padding. Compare both candidates' output words,
peak memory and warmed timings on the same model shapes before choosing a
default. [Reduction order](../explanation/reduction-order.md)
