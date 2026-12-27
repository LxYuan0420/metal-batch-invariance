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

## Check a reduction tree

The CPU checker in `mbi.reduction` follows one logical output element.
An indexed leaf identifies a probe operand. Each operation records its name,
arity and operand order. A fixed fold adds terms from left to right, starting
at positive zero. A fused multiply-add has one rounding step and a distinct
node from a multiply followed by an add.

A row model declares the first batch size for each distinct dispatch range.
The tree is constant within each range. Comparing its complete structure with
the solo tree once per range covers every integer M in the declared domain.
Supplying individual M values checks only those samples. Two different trees
can still produce the same number for particular inputs.

```python
from mbi.reduction.models import fixed_tile, sequential_dot, stock_affine_qmm

stock = stock_affine_qmm()
assert stock.first_difference() == 14
assert stock.first_difference((1, 2, 13)) is None
assert fixed_tile(stock, 16).first_difference() is None
assert sequential_dot(2048).first_difference() is None
```

The stock model covers M=1 through 32 for the measured M2 Max, MLX 0.32.4,
transposed 2048 × 2048 affine 4-bit weights, group size 64 and fp16 inputs.
Below M=14, 32 SIMD lanes each accumulate 16-weight groups spaced 512 features
apart. At M=14 the matrix path groups K into eight contiguous 256-feature
partitions before reducing their fp32 partials. The model treats device
primitives such as SIMD sum and matrix accumulation as opaque. Its witness
identifies different source-level groupings. The separate hardware study
counts changed output bits. [Measured results](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#operators)

The sequential-dot model uses the CPU reference's separate multiply and add.
The fixed-tile model selects the tree at the padded physical width, including
the final tile. The fixed-chunk model describes how an additive KV statistic
groups tokens and merges chunk partials. Its scope ends at that statistic.
