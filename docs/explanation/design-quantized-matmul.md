---
quadrant: explanation
---

# Batch-independent affine projections

On M2 Max with MLX 0.32.4, a 2,048 by 2,048 fp16 projection changed
781 output words when its first row moved from a singleton to a 14-row batch.
The packed 4-bit weights and input row were identical.
[Stock reproducer and dispatch analysis](rca-quantized-matmul.md)

`mbi.kernels.quantized.invariant_qmm` accepts a two-dimensional activation
matrix and one shared, transposed affine weight matrix. Activations, scales
and biases share an fp16 or bf16 dtype. The supported weights have 4 or 8
bits and groups of 32, 64 or 128 input features.

| Strategy | Work per call | Cost to measure |
| --- | --- | --- |
| `padded` | Use a fixed block of 16 or 32 rows against packed weights. Fill the last block with zeros and return only real rows. | A singleton pays for a full block. Large batches need multiple launches and a join. |
| `dequant_locked` | Dequantize the weights and accumulate each output in ascending K order with the fixed-order dense kernel. | Each call materializes two bytes per weight and pays for one sequential fp32 reduction per output. |
| [`split_k`](design-splitk.md) | Decode 4- or 8-bit affine weights in registers and combine 32 partials in a fixed order. | Each row reads the weight matrix. Measure against padding for larger batches. |

Rounding the entire batch up once would still let MLX see different row
counts and choose different K partitions. Calling the packed operator on
fixed-size blocks keeps that dispatch input constant. The offline Metal
worker binds 32-row tiles at load time. Standalone MLX-LM and older
worker replays use 16. [Decision](../adr/0003-quantized-projection.md)

At the measured shape the vector limit is 14, so MLX sees the matrix
branch even for one real row.
Each strategy has its own singleton result. Changing a reduction order can
change the rounded answer.

Run the bitwise suite and the timing comparison on an idle Apple GPU.

```bash
MBI_REQUIRE_METAL=1 uv run --extra metal pytest -m metal tests/test_qmm_invariant.py
uv run --extra metal python examples/bench_invariant_qmm.py
```

With `mlx-batch-invariant` installed, add `--compare-mlx-batch-invariant` to
include its public quantized projection on the same packed inputs. The
benchmark rotates execution order so each arm runs three times in each
position. It checks the first row against each arm’s own singleton and
reports raw latencies, medians, and additional peak MLX allocation above
resident inputs for the same 4-bit and 8-bit projection at 1, 8, 32 and 64
rows. Use the packed path to retain compressed weights and the sequential
path as a numerical reference. Selection for serving requires measured
projection cost and a model-level replay.

## M2 Max comparison

Each entry is the median of 12 synchronized calls on MLX 0.32.4. All four arms
used the same resident fp16 activations and packed 2,048 by 2,048 weights with group size 64.
The external comparison used version 0.2.0. Its source revision, raw timings,
peak allocations and first-row mismatch counts are in the measured JSON.

| Weight bits | Rows | Stock (ms) | Packed (ms) | Dequantized (ms) | External (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 0.3043 | 0.8109 | 0.6557 | 1.3426 |
| 4 | 8 | 0.3071 | 0.3612 | 1.4099 | 0.8480 |
| 4 | 32 | 0.3209 | 0.4626 | 4.3804 | 0.9998 |
| 4 | 64 | 0.4389 | 0.6790 | 9.3909 | 1.4773 |
| 8 | 1 | 0.2396 | 0.3642 | 0.6324 | 1.0435 |
| 8 | 8 | 0.2791 | 0.3224 | 1.6640 | 0.8127 |
| 8 | 32 | 0.3512 | 0.4686 | 4.9170 | 1.0935 |
| 8 | 64 | 0.4359 | 0.7410 | 9.9518 | 1.6389 |

The packed path had lower median latency than explicit dequantization in 7 of eight cases.
For one row, packed latency divided by external latency was 0.60× for 4-bit and 0.35× for 8-bit.
The stock first row differed from its singleton in 4 cases. The external projection differed in 0.
These ratios describe this projection on this device. End-to-end decoding also includes attention, sampling and scheduling.

[Raw M2 Max measurements](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/qmm-strategies-m2-max-mlx-0.32.4.json)
