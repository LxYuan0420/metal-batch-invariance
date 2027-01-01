---
quadrant: reference
---

# Invariant operation registry

Use `VLLM_BATCH_INVARIANT=1 mbi run ...` to enable registered replacements for a measurement. The CLI accepts `1`, `true`, and `yes`, ignoring case and surrounding spaces. The same flag applies to `sweep`, `bench`, and `bisect`. Replay takes its mode from the source file.

To try one fixed-row projection in Python, call the kernel directly.

```python
import mlx.core as mx
from mbi.kernels.quantized import invariant_qmm

x = mx.random.normal((33, 256), key=mx.random.key(2)).astype(mx.float16)
weight = mx.random.normal((128, 256), key=mx.random.key(3)).astype(mx.float16)
packed = mx.quantize(weight, group_size=64, bits=4)
result = invariant_qmm(x, *packed, group_size=64, bits=4)
solo = invariant_qmm(x[:1], *packed, group_size=64, bits=4)
print(mx.array_equal(result[:1].view(mx.uint16), solo.view(mx.uint16)).item())
```

The kernel calls `mx.quantized_matmul` internally. Replacing that function
with `invariant_qmm` would call the replacement recursively. For model-level
experiments, use [operator selection](#compare-projection-replacements).
For custom implementations, register the attribute the caller looks up.
A reference imported before enabling still points to the original.

For the dense matmul benchmark, `supports` receives the shape `(M, N, K)`
for an `(M, K) @ (K, N)` projection, dtype `"float16"` or `"bfloat16"`,
and quantization `None`. A comparison needs support for both the requested
M and M=1. [Dense matmul benchmark](../SPEC.md#dense-matmul-dispatch-sweep)

The registry is process-wide. Configure it before starting shared inference. Embedded applications can use `enable()` and `disable()` for explicit ownership, or `use_invariant()` around a block. Replacements stay installed until the last scope exits and explicit ownership has been released. `snapshot()` returns the effective flag and the sorted names of installed replacements.

Runs record that snapshot in their manifest. An enabled mode with an empty `swapped_ops` list means the run installed zero replacements. Each kernel needs its own numerical verification.

## Offline vLLM-Metal workers

On a Mac with the MLX GPU backend, set `MODEL` to a local
[eligible checkpoint](support-matrix.md). Run a short comparison.

```sh
VLLM_BATCH_INVARIANT=1 mbi run --backend vllm-metal --model "$MODEL" \
  --batch-sizes 1,2 --slots 0 --limit 2 --max-tokens 4 \
  --out runs/worker.jsonl --report runs/worker.md
```

The Qwen2.5-0.5B-Instruct-4bit smoke test ran on an M2 Max with both
vLLM and vLLM-Metal 0.34.0, and with vLLM 0.36.0+cpu and vLLM-Metal
at `e9015f6c`. In both cases the worker used MLX on the GPU. Check
the [selected platform](backend-support.md#check-the-vllm-platform)
if startup fails.

Each worker binds the model's dense or quantized projections, including
the vocabulary readout, before paged attention wraps the model. Ordinary
one-token decode uses a fixed reduction over uncompressed KV pages.
It requires native decode routing metadata, blocks of 16 or 32 tokens and
head widths of 64 or 128. Mixed batches keep the native prefill rows and
compute the decode rows twice. RMSNorm, the sampler and prefill attention
stay native by default. The [prefix-hit experiment](backend-support.md#reproduce-a-prefix-hit-mismatch)
can opt into fixed prefill. Token equality still needs a comparison with solo generation.

Speculative verification can use the fixed worker when each query token
has a separate causal length. Keep `VLLM_METAL_SPEC_VERIFY_WINDOW=0`.
The worker rejects merged multi-token windows. Use the
[greedy comparison](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/spec-decode-m2-max.md)
for n-gram and draft-model decoding. Standard runs request logprobs,
which disable drafting on this Metal backend.

At startup, look for one line per confirmed operation on stderr, such as
`Enabled vllm_metal.qmm_tile32` and `Enabled vllm_metal.paged_decode`.
The run records these names in `invariant.swapped_ops`. Workers must agree.
The default packed projection uses 32 rows, including for solo generation.
[Replay](cli.md) restores 16 rows for older `vllm_metal.qmm` recordings.
The two schedules have distinct sweep identities.
An unsupported model stops the run unless `MBI_ALLOW_UNSUPPORTED=1` is
set. That override runs the unsupported model with stock operations and a
warning. It cannot enable unsupported devices or cache layouts.

### Compare with the original solo worker

For an uncompressed, affine Q4 checkpoint, try the following with
`VLLM_BATCH_INVARIANT` unset. This preserves the native reduction for each
request at the cost of extra kernel launches.

```sh
mbi run --backend vllm-metal --model "$MODEL" --batch-sizes 1 \
  --slots 0 --limit 10 --max-tokens 16 --out runs/original.jsonl
mbi run --backend vllm-metal --model "$MODEL" --batch-sizes 1,8 \
  --slots 0 --limit 10 --max-tokens 16 --ops solo_qmm,solo_paged --out runs/packed.jsonl
mbi compare runs/original.jsonl runs/packed.jsonl --require-identical-scores \
  --report runs/packed.md
```

`solo_qmm` projects packed prompt segments at their own widths and uses
one-row reductions for decode and the selective vocabulary readout.
`solo_paged` shares KV writes, then calls the native attention read once per
request with its own context length. Both options also work with `mbi ablate`
and `mbi perf --compare`. Measure both schedules on your model. A changed
prefill chunk boundary can still change projection widths. Use ordinary
greedy requests without speculative verification or prefix caching.

On one M2 Max, Qwen2.5-0.5B-Instruct-4bit with MLX 0.32.5 and Metal
source `e9015f6c` matched stock solo tokens and scores for 100/100 prompts
at both batch 1 and 32 (slot 0, 64 greedy tokens). Stock batch 32 matched
79/100 token sequences. In seven paired runs with two warmups the median
time ratio was 1.05 at batch 1 and 1.56 at batch 32. Use this schedule as
a correctness reference when testing faster kernels.

To test worker startup and generation with the same local model, run
`MBI_VLLM_SMOKE_MODEL="$MODEL" pytest -m metal tests/test_vllm_metal_patch.py`.
See the [worker integration proposal](../rfc/vllm-metal-diff.md) for the
dispatch points and cleanup order.

## Compare projection replacements

By default, `mbi ablate` uses MLX-LM. It compares stock with each subset of
the available operations on Llama, Qwen2, Qwen3, Qwen3 MoE and dense Qwen3.5.
Start with a short smoke test on a Mac.

```bash
uv run --extra metal mbi ablate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --ops all --batch-size 32 --slot 31 --limit 2 --max-tokens 8 --out runs/ablate
uv run --extra metal mbi replay runs/ablate/qmm.jsonl --out runs/replayed.jsonl
```

Omit `--limit` for all 100 bundled prompts. Use a new output directory for
each slot or corpus. The directory includes the prompt bytes and one JSONL
run per subset. A replay of a moved directory can find the same prompts by
their SHA-256 digest.

The experiment uses the stock greedy sampler throughout. Unset
`VLLM_BATCH_INVARIANT` before running it. Projection swaps apply to the loaded
model and include the vocabulary projection when embeddings are tied.
Input lookups stay unchanged.

- `qmm` uses 16-row tiles for quantized weight projections.
- `matmul` uses the fixed-order dense kernel. A linear bias is added after
  the projection, which can round differently from a fused bias.
- `matmul_tile32` runs [dense projections in 32-row tiles](../explanation/design-splitk.md#fixed-native-tiles)
  on MLX-LM. Select it explicitly. It replaces `matmul` in the operator list.
- `moe` orders tied experts by increasing ID and keeps a single row per
  selected expert on [unsharded Qwen3 MoE](#check-qwen3-moe).
- `all` discovers the projection types and supported expert blocks. Request
  `--ops qmm,matmul` explicitly to require both. A fully quantized model
  has no dense projection to replace. The default keeps attention native.
- `solo_qmm` and `unpad` are explicit MLX-LM experiments on Qwen2, Qwen3,
  dense Qwen3.5 and Llama. Choose either `qmm` or `solo_qmm` for quantized
  projections. Both accept affine weights at 1, 2, 3, 4, 5, 6 or 8 bits
  with groups of 32, 64 or 128, plus MXFP4, MXFP8 and NVFP4.
  `unpad` needs a full attention cache. It rejects
  Llama layers with a sliding window.

### Check dense projections

Two single-token prompts from a larger test give a small reproduction.
Run from the checkout on a Mac. The first command downloads the dense
checkpoint if needed.

```sh
uv run --frozen --extra metal mbi ablate --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts data/qwen2-dense.jsonl --ops matmul_tile32 \
  --batch-size 2 --max-tokens 1 --out runs/dense
uv run --frozen --extra metal mbi replay runs/dense/matmul_tile32.jsonl --out runs/dense-replay.jsonl
```

On an M2 Max with MLX 0.32.5, MLX-LM 0.32.2 and checkpoint `7ae5576`,
both stock next tokens changed in a batch of two. The leading space in
` Activity` is part of the prompt.

| Prompt | Stock solo ID | Stock batch ID | Tiled solo and batch ID |
| --- | ---: | ---: | ---: |
| `_CON` | 72030 | 38827 | 72030 |
| ` Activity` | 2038 | 220 | 2038 |

Both stock choices scored −3.0 in both runs. A zero logprob gap can hide
a token change. With tiles, the solo and batched scores matched each
other. For `_CON`, the score moved from −3.0 to −2.75.

The same two prompts matched their tiled solo tokens and scores in every
tested slot at batch sizes 2, 8 and 32. They were selected because they
failed under stock generation. Use your own prompts to estimate frequency.
With one generated token and nine paired timing runs, the median tiled
latency was 2.33× stock at batch one and 1.21× at batch two.

### Check weight formats

Run `uv run --frozen --extra metal python -m examples.quant_formats` on a Mac
to check 24 weight layouts in FP16 and BF16 without downloading a model.
The [format matrix](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/quant-formats-m2-max.md)
compares a batch of 33 with the same rows run alone. It covers weight-only
MLX projections. Models with activation-quantized or BitNet layers are
excluded. The [vLLM-Metal startup checks](support-matrix.md) still
limit quantized models to uniform affine 4-bit and 8-bit checkpoints.

### Check Qwen3 MoE

Run this on Apple Silicon without downloading a checkpoint.

```sh
uv run --frozen --extra metal pytest -sm metal tests/test_moe_invariant.py
```

The test builds a two-layer model that selects two of eight experts per
token. Each batch contains 1 to 32 five-token prompts. Each row is compared
with its own solo forward using the same settings. The table counts changed
16-bit logits out of 337,920 per column on an M2 Max with MLX 0.32.5 and
MLX-LM 0.32.2. The 4-bit models use 8-bit routers.

| Weights and activations | Stock | Projections only | Experts only | Both |
| --- | ---: | ---: | ---: | ---: |
| Dense FP16 | 102,077 | 77,329 | 52,039 | 0 |
| Dense BF16 | 1,222 | 1,215 | 7 | 0 |
| 4-bit FP16 | 270,512 | 227,893 | 268,678 | 0 |
| 4-bit BF16 | 271,120 | 229,090 | 268,877 | 0 |

MLX-LM groups rows by expert at 64 assignments. With the expert IDs held
fixed, the first FP16 block matched all 7,936 solo expert values at 31
single-token inputs. At 32 inputs, 174 of 8,192 values changed. The
`moe` operation keeps the native expert projections in input order.
It also uses a stable descending sort of the router probabilities.
The other projections, including the router itself, need `matmul` or `qmm`.

For a local checkpoint, set `MODEL` to its directory and run

```sh
uv run --frozen --extra metal mbi ablate --model "$MODEL" --batch-size 32 \
  --limit 2 --max-tokens 8 --out runs/moe
```

The report compares generated tokens and chosen scores. The full-logit
counts above apply only to the seeded model. Check the solo comparison
with stock too, since a tie can change which experts win.

### Run one configuration

Add `--ops solo_qmm,unpad` to an MLX-LM run to apply just that combination.
Omit `--ops` for stock. Both the saved run and the Markdown report record
the selected operations. `mbi replay` recovers them from the saved run.

```sh
uv run --frozen --extra metal mbi run --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --ops solo_qmm,unpad \
  --batch-sizes 1,8 --slots 0 --limit 2 --max-tokens 16 \
  --out runs/solo.jsonl --report runs/solo.md
```

The table compares each prompt alone and in a batch under the same
configuration. If you ran the [README example](https://github.com/LxYuan0420/metal-batch-invariance#test-a-model-on-apple-silicon)
without `--ops`, compare the new batches with the original solo answers
without loading the model again.

```sh
uv run --frozen mbi compare runs/qwen.jsonl runs/solo.jsonl \
  --against-solo --report runs/against-solo.md
```

Use [`mbi perf --compare --ops solo_qmm,unpad`](../how-to/measure-performance.md#mlx-lm)
to measure the latency and memory cost on your Mac.

Batch one keeps the original layer. During batched prefill, `solo_qmm`
preserves each prompt's projection width. MLX compiles those slices once
per shape and batch. Weights and biases remain inputs to each call.

On MLX 0.32.4, 0.32.5 and 0.33.0, affine 4-bit decode can share weights
across four rows on Metal. This requires matching FP16 or BF16 inputs
and scales, more than 128 input channels and a multiple of four outputs.
Other layouts keep native one-row projections with broadcast weights.

The M2 Max (`applegpu_g14s`) can also use 16-row FP16 tiles for square
or expanding projections. They require complete tiles of 16 requests
and 32 outputs, and a single packed word per lane. Other GPUs keep
the vector path because the tile depends on the GPU's sum order.

For short decode, `unpad` can move padding behind the real keys and
values before one native attention call. The cache and request order
stay unchanged. At 1,024 keys and above, MLX can switch to a different
reduction. Unequal rows then use separate calls.

At batch 32 on the M2 Max, 4-bit Qwen2.5-0.5B-Instruct took 0.97× stock
time for 16 tokens and 1.32× for 64. At 128 tokens it took 1.48× with
batch 8 first and 1.49× with batch 32 first. A separate batch-32 run
was inconclusive at 1.54×.
Batch 8 stayed within the 1.5× budget at all three lengths. Check the
[time after the first token](../how-to/measure-performance.md#did-a-faster-first-token-hide-a-slower-continuation)
before extrapolating to longer answers.
See the [paired timings and projection costs](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/solo-decode-m2-max.md).

On an M2 Max with MLX 0.32.5 and MLX-LM 0.32.2, the combination matched a
separate stock solo run for all 16 tested prompts per checkpoint at slot 0
of eight. The check compared both token IDs and chosen scores for up to 16
generated tokens. The local MLX community checkpoints were Qwen2.5-0.5B
Instruct 4-bit (`a5339a4`) and 8-bit (`6474d4c`), Llama-3.2-1B Instruct 4-bit
(`0823137`), Qwen3-4B Instruct 2507 4-bit (`50d4277`) and Qwen3.5-0.8B
4-bit (`da28692`).

### Try a chat question

Run this from the repository root on Apple Silicon.

```sh
uv run --frozen --extra metal python -m examples.chat_batch
```

The example pins Qwen3.5-0.8B-4bit at `da28692`. It uses the checkpoint's
chat template with thinking disabled for all eight requests. The first
request is `p004` from the bundled corpus. Append a quoted question to
replace it while keeping the same seven neighbors (`p005` through `p011`).
Use `--model PATH` to load a local copy.

On an M2 Max with MLX 0.32.5 and MLX-LM 0.32.2 the example printed

```text
Question: 'Compute 12 + 8 * 2. Reply with the number only.'
Stock solo: '12 + 16 = 28'
Stock batch: '16' (first difference at token 2)
solo_qmm,unpad batch: '12 + 16 = 28' (same tokens and scores)
```

Both batches use the original solo response as the reference. Token positions
start at one. If all emitted token IDs match, the example checks the bits of
each chosen token's log probability. It generates up to 16 tokens and checks
reproducibility only. Other devices or checkpoints may give different answers.

### Trace a Qwen3.5 mismatch

To check whether a batch preserves the original solo answers, run the
following from this repository on an Apple Silicon Mac. This prints a table
and saves all four runs. Add `--limit 4` for a quick check.

```sh
uv run --frozen --extra metal mbi ablate --model mlx-community/Qwen3.5-0.8B-4bit \
  --ops solo_qmm,unpad --batch-size 8 --slot 0 --max-tokens 16 --out runs/qwen35
```

On an M2 Max with MLX 0.32.5, MLX-LM 0.32.2 and checkpoint `da28692`,
each target generated 16 tokens. The first two columns compare each run
with its own solo output. The last checks whether changing the algorithm
changed the original solo answer.

| Intervention | Same tokens | Same tokens + scores | Solo tokens vs stock |
| --- | ---: | ---: | ---: |
| Stock | 81/100 | 12/100 | 100/100 |
| `solo_qmm` | 97/100 | 60/100 | 100/100 |
| `unpad` | 81/100 | 13/100 | 100/100 |
| Both | 100/100 | 100/100 | 100/100 |

Two details explain the choice of operations.

- **Projection width.** During prefill, `solo_qmm` projects each prompt at
  its valid length. In this measurement, decode used broadcast weights
  so MLX saw one row per matrix, including the vocabulary readout.
  The earlier 16-row
  `qmm` schedule with `unpad` also matched 100/100 within its own run,
  but changed 20 solo answers relative to stock.
- **Attention padding.** MLX-LM pads prompt chunks on the right, then
  moves the padding to the left for decoding. `unpad` calls native full
  attention on each valid span and restores the padded shape before
  the output projection. The recurrent update stays native.

These are offline results on one checkpoint. In nine warm alternating
pairs for prompt `p002` at slot 0 of eight, the median synchronized call
took 288.5 ms on stock and 331.5 ms with both changes. Median peak MLX
allocation including the model fell from 1,625.5 to 987.5 MiB. Use a separate
CLI process because `unpad` temporarily intercepts the model's full attention
function. Hybrid models remain unsupported in the invariant vLLM-Metal
worker.

To verify the saved batch or isolate the original padding difference,
use the commands below. The second command holds projections fixed with
`qmm` and checks the first decode call at layer 19 on `p002`. The query
and all 17 valid keys and values matched solo. One BF16 attention value
changed with 87 masked entries, even when the padded row ran alone.
Removing only that padding restored the third token and all 16 scores.

```sh
uv run --frozen --extra metal mbi replay runs/qwen35/solo_qmm-unpad.jsonl --out runs/replayed.jsonl
uv run --frozen --extra metal python -m examples.qwen35_padding
```

### Isolate worker replacements

In an environment with vLLM-Metal installed, use the same model and
prompts to measure projections and paged decode separately.

```bash
unset VLLM_BATCH_INVARIANT
mbi ablate --backend vllm-metal --model "$MODEL" --ops all \
  --batch-size 32 --slot 0 --max-tokens 64 --out runs/worker-ablation
mbi replay runs/worker-ablation/paged_decode.jsonl --out runs/decode-only.jsonl
```

Each subset gets a fresh engine with prefix caching off. The first worker
reports which operators are available. With a fully quantized checkpoint,
the four rows are stock, fixed paged decode, fixed 32-row QMM and both.
Use `--ops qmm` or `--ops paged_decode` for a single comparison against
stock. The worker must confirm the requested bindings before generation.
The experiment keeps the engine's environment flag off in every row.

Short prompts can miss changes caused by native attention partitioning.
To probe this path, repeat the experiment with `--prompts` pointing to a
longer corpus. The [M2 Max measurements](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#native-paged-decode-on-m2-max)
show why the 512-to-513-token transition matters for that machine.

On [the measured 4-bit Qwen2.5-0.5B checkpoint](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/worker-ablation/README.md),
only the combined worker matched all 100 short-prompt token sequences.
On 32 longer prompts, every subset matched the token IDs. Only the
combined worker matched every recorded chosen-token logprob.

### Read the report

Each row compares its own single-prompt output against the chosen batch
slot. **Same tokens + scores** requires matching token IDs and every chosen
logprob. **Solo tokens vs stock** counts unchanged single-prompt answers.
A sufficient subset preserves every measured token sequence. The
report lists all such subsets that have no smaller passing subset within
them. If stock already passes, the experiment shows no need for a swap
on that workload. Check the separate comparison to stock at B=1, output
lengths and logprob gaps before attributing an improvement to a kernel.
Equal token IDs can hide changes in the scores.

## Stock RMSNorm and softmax

Keep the stock MLX operations for the fp16 and bf16 shapes measured on the
M2 Max with MLX 0.32.4. Each operation matched its single-row reference
in all 1,096,704 output words checked. The sweep sampled the first, middle
and last slots across 13 row counts from 1 to 4,096 and widths from 896
to 8,192. The Metal regression moves the same input among different
neighbors and compares the stored output bits.

[Per-width results and tested slots](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/row-ops-m2-max-mlx-0.32.4.md)
