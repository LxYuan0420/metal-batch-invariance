# How much does matching stock solo cost?

These runs used an Apple M2 Max, MLX 0.32.5 and MLX-LM 0.32.2.
The end-to-end test used `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
at revision `a5339a4`. The projection test used synthetic resident weights.
Run `make reproduce` to rebuild both tables from [paired timings](solo-decode-m2-max.json).

At batch 32, the 64-token run fits the 1.5× budget. The 128-token run
still exceeds it. This test measures a fixed batch of prompts. A different
length mix, stop pattern, model or GPU can change the timing.

Separate correctness runs compared against the original solo checkpoint.
At slot zero and batch 32, all 100 answers and 6,400 chosen-token logprobs
matched at 64 tokens. At 128 tokens, every slot matched in batches of 15,
16, 17, 31 and 32, including the transitions between projection paths.
Two extra stop tokens tested separately at batches 3, 8, 13 and 32 gave
112 matching completions after truncating the solo runs at the same stops.

## Full generation

Each cell compares `solo_qmm,unpad` with stock in 15 alternating pairs
after two warm-ups per mode. All calls emitted the requested token count.
Each column uses its own stock runs. The interval covers the median
paired ratio. A dash means that configuration was never measured.

- **Shared** reuses packed weights across four requests.
- **Indexed** narrows tile offsets and stores masked digits in FP16.
- **Current** compiles the prefill slices once per projection shape in
  each batch and moves left padding behind valid keys for short decode.
  At batch 32 it also uses matrix instructions for eligible projections.
  Batch 8 keeps the four-row vector reduction.

The matrix path is enabled on `applegpu_g14s` for complete 16-by-32
FP16 tiles with at least as many outputs as inputs and one packed Q4
word per lane. The two four-product sums inside each word stay separate.
Both a single eight-product sum and a different bias reduction changed
bits in local comparisons. The kernel keeps the vector reduction order
while sharing a scale and bias between two requests. Other architectures
continue to use the vector implementation.

| Batch | Tokens per row | Shared | Indexed | Current | Current 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 16 | 1.149× | 1.056× | 1.020× | 1.014–1.025× |
| 32 | 16 | 1.350× | 1.242× | 1.025× | 1.013–1.043× |
| 8 | 64 | 1.456× | 1.276× | 1.268× | 1.266–1.277× |
| 32 | 64 | 1.991× | 1.770× | 1.460× | 1.456–1.466× |
| 8 | 128 | — | 1.375× | 1.358× | 1.355–1.363× |
| 32 | 128 | — | 2.009× | 1.747× | 1.704–1.769× |

Run with `--max-tokens 16`, `64` and `128`, using a fresh output path each time.

```sh
uv run --frozen --extra metal mbi perf --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --ops solo_qmm,unpad \
  --compare --batch-sizes 8,32 --max-tokens 64 --warmups 2 --repeats 15 \
  --budget configs/perf-budget.toml --out runs/long.json
```

## Projection time at batch 32

Each shape uses four runs of 25 alternating pairs. Both arms reuse the
same FP16 activations and affine Q4 weights, with 64 weights per group.
Each layer has distinct weights. The script first checks every output
bit against a native single-row call. It then times a native batch
against the current projection. The last column multiplies the median
paired difference per call by the number of calls in one decode step.

| Input → output | Calls | Stock ms | Solo ms | Extra ms per step |
| --- | ---: | ---: | ---: | ---: |
| 896 → 896 | 48 | 0.0495 | 0.0793 | +1.41 |
| 896 → 128 | 48 | 0.0115 | 0.0153 | +0.19 |
| 896 → 4864 | 48 | 0.0501 | 0.1236 | +3.58 |
| 4864 → 896 | 24 | 0.1413 | 0.1292 | -0.28 |
| 896 → 151936 | 1 | 1.4839 | 4.2315 | +2.72 |

The two largest costs are the 48 gate and up projections (896 → 4864)
and the single vocabulary projection (896 → 151936). The first two rows
cover query and output, then key and value. These measurements group
calls by shape and synchronize each group. They omit attention, bias
adds, sampling and the rest of the model, so use the full generation
table to estimate request latency.

```sh
uv run --frozen --extra metal python -m scripts.benchmark_qmm --solo-profile runs/profile.json
```
