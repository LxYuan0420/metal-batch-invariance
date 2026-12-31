# Quantized projections on M2 Max

Compare one decode batch with the same rows run individually. No model
download is needed. From the repository root, run

```sh
uv run --frozen --extra metal python -m examples.quant_formats
```

The command writes `runs/quant-formats.json` and exits with an error if a
fixed or solo-width projection changes any bits. Use `make check-results`
on a CPU to verify the [saved counts](quant-formats-m2-max.json.gz) and
rebuild this table in memory.

## Differing output words

Each cell counts differences among 4,224 output values (33 rows by 128
outputs, with 256 input features). The batch fills two 16-row tiles and
leaves one row. MLX 0.32.5 quantized the same seeded weights in each
format. Each comparison reads the raw 16-bit output, including signed zero.

- **Stock** compares a native batch with 33 native singletons.
- **Fixed** uses `qmm` for both calls. Every dispatch sees 16 rows,
  including the solo reference. It can differ from native solo.
- **Solo** uses `solo_qmm` with one row per matrix and broadcast weight
  views. Its reference is native solo.

| Mode | Bits | Group | Stock FP16 | Stock BF16 | Fixed FP16 | Fixed BF16 | Solo FP16 | Solo BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affine | 1 | 32 | 2727 | 2543 | 0 | 0 | 0 | 0 |
| affine | 1 | 64 | 2638 | 2481 | 0 | 0 | 0 | 0 |
| affine | 1 | 128 | 2587 | 2434 | 0 | 0 | 0 | 0 |
| affine | 2 | 32 | 4 | 0 | 0 | 0 | 0 | 0 |
| affine | 2 | 64 | 8 | 0 | 0 | 0 | 0 | 0 |
| affine | 2 | 128 | 2 | 1 | 0 | 0 | 0 | 0 |
| affine | 3 | 32 | 1309 | 1302 | 0 | 0 | 0 | 0 |
| affine | 3 | 64 | 1253 | 1226 | 0 | 0 | 0 | 0 |
| affine | 3 | 128 | 1136 | 1158 | 0 | 0 | 0 | 0 |
| affine | 4 | 32 | 1641 | 1585 | 0 | 0 | 0 | 0 |
| affine | 4 | 64 | 1592 | 1569 | 0 | 0 | 0 | 0 |
| affine | 4 | 128 | 1572 | 1523 | 0 | 0 | 0 | 0 |
| affine | 5 | 32 | 1651 | 1637 | 0 | 0 | 0 | 0 |
| affine | 5 | 64 | 1679 | 1735 | 0 | 0 | 0 | 0 |
| affine | 5 | 128 | 1672 | 1723 | 0 | 0 | 0 | 0 |
| affine | 6 | 32 | 1682 | 1704 | 0 | 0 | 0 | 0 |
| affine | 6 | 64 | 1727 | 1690 | 0 | 0 | 0 | 0 |
| affine | 6 | 128 | 1742 | 1734 | 0 | 0 | 0 | 0 |
| affine | 8 | 32 | 1682 | 1671 | 0 | 0 | 0 | 0 |
| affine | 8 | 64 | 1752 | 1711 | 0 | 0 | 0 | 0 |
| affine | 8 | 128 | 1808 | 1794 | 0 | 0 | 0 | 0 |
| mxfp4 | 4 | 32 | 0 | 0 | 0 | 0 | 0 | 0 |
| mxfp8 | 8 | 32 | 1 | 0 | 0 | 0 | 0 | 0 |
| nvfp4 | 4 | 16 | 2 | 0 | 0 | 0 | 0 | 0 |

## Which weights this covers

These are weight-only `mx.quantized_matmul` inputs. Affine weights use a
floating-point scale and bias per group. MXFP4, MXFP8 and NVFP4 store
byte scales without group biases. MLX 0.32.5 has no 7-bit affine format.
This test covers one projection shape. It does not certify an entire
checkpoint or change [worker eligibility](../docs/reference/support-matrix.md).

The following distinctions come from the loaders in `vllm-metal`
at `e30bad1a` and MLX-LM 0.32.2.

- The AWQ GEMM loader accepts 4-bit weights with group size 128 and a
  zero point. After conversion they use the affine layout. The table
  checks that layout. It does not test conversion. The loader rejects GPTQ.
- MXFP8 includes the FP8 conversion with UE8M0 scales and 32 by 32 blocks.
  Other FP8 paths can expand to BF16 first. Activation quantization uses
  `mx.qqmm` and BitNet uses a separate packed kernel. The projection
  experiment rejects both, even when the output layer uses a supported format.
  Routed expert gathers are [tested separately](../docs/reference/invariant-mode.md#check-qwen3-moe).
- GGUF has its own layers. The native loader repacks Q4_K and Q5_K with
  FP32 scales and casts the result back to the activation dtype. Q2_K,
  Q3_K and Q6_K use raw blocks with a separate decode kernel. The table
  cannot establish invariance for either path.
