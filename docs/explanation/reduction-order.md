---
quadrant: explanation
---

# How batch size can change a token

A projection computes a dot product for each output column of each input row.
In exact arithmetic the other input rows have no effect on that dot product.
On a GPU, the row count can change which kernel runs. A kernel can split the
feature dimension into partial sums to keep more threads busy. Each floating-point addition can round, so combining those partial sums can change the result.

Try two orders using Python's binary64 floats.

```python
large = float(2**53)
print((large + 1.0) - large)  # 0.0
print((large - large) + 1.0)  # 1.0
```

The spacing above `large` is two. In the first expression, adding one rounds
back to `large`. In the second, the subtraction is exact before one is added.

In the published 4-bit/8-bit quantized matmul study, a 2048-by-2048
projection first changed output bits at 14 rows on the measured M2 Max.
The threshold varied with the projection dimensions. A changed output bit can
move a logprob while the same token still wins. A sufficiently close pair of
logits can switch the winner. [Operator measurements](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#operators) · [Sampling semantics](sampling.md)
