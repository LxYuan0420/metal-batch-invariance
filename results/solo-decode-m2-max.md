# How much does matching stock solo cost?

These runs used an Apple M2 Max, MLX 0.32.5 and MLX-LM 0.32.2.
The end-to-end test used `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
at revision `a5339a4`. The projection test used synthetic resident weights.
Run `make reproduce` to rebuild both tables from [paired timings](solo-decode-m2-max.json).

At batch 32, the 64-token run fits the 1.5× budget. At 128 tokens the
full call took 1.484× stock time with batch 8 first and 1.486× with
batch 32 first. A batch-32-only run was inconclusive. Check the
lengths, stop patterns and batch sizes you deploy.

Separate correctness runs compared against the original solo checkpoint.
At slot zero and batch 32, all 100 answers matched at each length, including
6,400 chosen-token logprobs at 64 tokens and 12,800 at 128 tokens.
At 128 tokens, every slot also matched in batches of 15, 16, 17, 31 and 32,
including the transitions between projection paths.
Two extra stop tokens tested separately at batches 3, 8, 13 and 32 gave
112 matching completions after truncating the solo runs at the same stops.

## Full generation

Each cell compares `solo_qmm,unpad` with stock in 15 alternating pairs
after two warm-ups per mode. All calls emitted the requested token count.
Each implementation has its own stock runs. The last two columns show the
current implementation on the same trials. The intervals cover the median
paired ratios. A dash means that configuration was never measured.

- **Shared** reuses packed weights across four requests.
- **Indexed** narrows tile offsets and stores masked digits in FP16.
- **Tiled** compiles the prefill slices once per projection shape in
  each batch and moves left padding behind valid keys for short decode.
  At batch 32 it also uses matrix instructions for eligible projections.
  Batch 8 keeps the four-row vector reduction.
- **Full call** measures the current code. It reuses the activation sum
  for each packed word across all output channels. Adjacent words share
  an affine group, and each attention copy thread handles four channels.
- **After first token** subtracts the first-token time within each trial
  before pairing. It includes host work through completion of the batch.

The matrix path is enabled on `applegpu_g14s` for complete 16-by-32
FP16 tiles with at least as many outputs as inputs and one packed Q4
word per lane. The two four-product sums inside each word stay separate.
Both a single eight-product sum and a different bias reduction changed
bits in local comparisons. The kernel keeps the vector reduction order
while sharing a scale and bias between two requests. Other architectures
continue to use the vector implementation.

| Batch | Tokens per row | Shared | Indexed | Tiled | Full call (95% CI) | After first token (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 16 | 1.149× | 1.056× | 1.020× | 1.007× (1.002–1.010) | 1.446× (1.442–1.448) |
| 32 | 16 | 1.350× | 1.242× | 1.025× | 0.971× (0.962–0.976) | 1.697× (1.687–1.713) |
| 8 | 64 | 1.456× | 1.276× | 1.268× | 1.240× (1.237–1.245) | 1.445× (1.440–1.448) |
| 32 | 64 | 1.991× | 1.770× | 1.460× | 1.318× (1.310–1.325) | 1.748× (1.739–1.751) |
| 8 | 128 | — | 1.375× | 1.358× | 1.328× (1.322–1.328) | 1.444× (1.441–1.445) |
| 32 | 128 | — | 2.009× | 1.747× | 1.484× (1.477–1.490) | 1.747× (1.743–1.751) |
| 32 only | 128 | — | — | — | 1.538× (1.494–1.562) | 1.857× (1.804–1.870) |
| 32 first | 128 | — | — | — | 1.486× (1.474–1.492) | 1.753× (1.745–1.761) |
| 8 second | 128 | — | — | — | 1.323× (1.321–1.326) | 1.443× (1.440–1.443) |

At 128 tokens in the two-size run, the median time to the first token
at batch 32 fell from 376 ms to 273 ms. The remaining time was 1.747×
stock. The 1.5× budget applies to the full call. Both modes slowed down
during the batch-32-only run. Its interval crosses the limit. Reversing
the batch order in another fresh process gave a result close to the
original. The timings alone cannot explain the variation.

Run with `--max-tokens 16`, `64` and `128`, using a fresh output path each time.
For the three control rows, run again at 128 tokens with `--batch-sizes 32`
and then with `--batch-sizes 32,8`.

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
| 896 → 896 | 48 | 0.0325 | 0.0480 | +0.77 |
| 896 → 128 | 48 | 0.0121 | 0.0164 | +0.21 |
| 896 → 4864 | 48 | 0.0575 | 0.1280 | +3.46 |
| 4864 → 896 | 24 | 0.1653 | 0.1465 | -0.34 |
| 896 → 151936 | 1 | 1.5439 | 3.6948 | +2.16 |

The two largest costs are the 48 gate and up projections (896 → 4864)
and the single vocabulary projection (896 → 151936). The first two rows
cover query and output, then key and value. These measurements group
calls by shape and synchronize each group. They omit attention, bias
adds, sampling and the rest of the model, so use the full generation
table to estimate request latency.

```sh
uv run --frozen --extra metal python -m scripts.benchmark_qmm --solo-profile runs/profile.json
```
