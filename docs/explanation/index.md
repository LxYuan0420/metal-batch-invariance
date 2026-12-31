---
quadrant: explanation
---

# Explanation

- [Reduction order and batch dependence](reduction-order.md) traces a change in floating-point grouping to a change in output bits.
- [Measurement design](measurement-design.md) explains solo references, mixed batches and fixed-batch controls.
- [Sampling semantics](sampling.md) explains how greedy token selection and returned logprobs depend on logits.
- [Quantized matmul dispatch](rca-quantized-matmul.md) follows the measured M2 Max projection through the MLX source.
- [Paged decode dispatch](rca-paged-attention.md) explains the 512-token and batch-size boundaries in native attention.
- [Fixed-partition decode](fixed-paged-decode.md) describes the paged attention prototype and its native port.
- [Dense matmul dispatch](rca-dense-matmul.md) connects a changed output row to the reduction order and its measured cost.
- [Fixed split-K](design-splitk.md) compares parallel dot products with sequential and packed projections.
- [Proposed worker mode](../RFC.md) connects the engine measurements to rollout and compatibility decisions.
- [Architecture and decisions](../architecture.md) maps a comparison from its input rows to the saved evidence.
