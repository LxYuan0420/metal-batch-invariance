# How much does matching stock solo cost?

These runs used an Apple M2 Max, MLX 0.32.5 and MLX-LM 0.32.2.
The end-to-end test used `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
at revision `a5339a4`. The projection test used synthetic resident weights.
Run `make reproduce` to rebuild both tables from [paired timings](solo-decode-m2-max.json).

## Full generation

Each cell compares `solo_qmm,unpad` with stock in 15 alternating pairs
after two warm-ups per mode. All calls emitted the requested token count.
The previous kernel shared weights across four rows. The current kernel
keeps the same reduction, uses narrower tile offsets where they fit and
stores the masked weight digits in half precision before widening for
the dot products. Each column uses its own paired stock runs.
The interval is the exact 95% interval for the median paired ratio.
A dash means the length was not measured with the previous kernel.

| Batch | Tokens per row | Previous | Current | Current 95% interval |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 16 | 1.149× | 1.056× | 1.048–1.065× |
| 32 | 16 | 1.350× | 1.242× | 1.228–1.249× |
| 8 | 64 | 1.456× | 1.276× | 1.272–1.284× |
| 32 | 64 | 1.991× | 1.770× | 1.737–1.784× |
| 8 | 128 | — | 1.375× | 1.366–1.388× |
| 32 | 128 | — | 2.009× | 1.998–2.017× |

Run with `--max-tokens 16`, `64` and `128`, using a fresh output path each time.

```sh
uv run --frozen --extra metal mbi perf --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --ops solo_qmm,unpad \
  --compare --batch-sizes 8,32 --max-tokens 64 --warmups 2 --repeats 15 \
  --out runs/long.json
```

## Projection time at batch 32

Each shape uses four runs of 25 alternating pairs. Both arms reuse the
same FP16 activations and affine Q4 weights, with 64 weights per group.
Each layer has distinct weights. The script first checks every output
bit against a native single-row call. It then times a native batch
against the shared-weight kernel. The last column multiplies the median
paired difference per call by the number of calls in one decode step.

| Input → output | Calls | Stock ms | Solo ms | Extra ms per step |
| --- | ---: | ---: | ---: | ---: |
| 896 → 896 | 48 | 0.0464 | 0.1032 | +2.69 |
| 896 → 128 | 48 | 0.0127 | 0.0167 | +0.19 |
| 896 → 4864 | 48 | 0.0501 | 0.1703 | +5.81 |
| 4864 → 896 | 24 | 0.1387 | 0.1278 | -0.25 |
| 896 → 151936 | 1 | 1.2972 | 5.1232 | +3.83 |

The two largest costs are the 48 gate and up projections (896 → 4864)
and the single vocabulary projection (896 → 151936). The first two rows
cover query and output, then key and value. These measurements group
calls by shape and synchronize each group. They omit attention, bias
adds, sampling and the rest of the model, so use the full generation
table to estimate request latency.

```sh
uv run --frozen --extra metal python -m scripts.benchmark_qmm --solo-profile runs/profile.json
```
