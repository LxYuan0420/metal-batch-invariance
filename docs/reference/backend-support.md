---
quadrant: reference
---

# Backend support matrix

| Backend | Execution | Token evidence | Use |
| --- | --- | --- | --- |
| `fake` | CPU, base installation | Synthetic token IDs, chosen logprobs and up to two top logprobs | Exercise the harness, introduce a known divergence and test report generation. |
| `mlx-lm` | Apple Silicon with MLX-LM and a compatible checkpoint | Generated token IDs and chosen logprobs | Compare rows in greedy text generation. Partial KL is unavailable. |
| `vllm-metal` | Apple Silicon with a separately installed compatible vLLM and Metal plugin | Generated token IDs, chosen logprobs and available top logprobs | Measure offline `LLM.generate`. The adapter checks sequence capacity and prefix-cache settings and records the resolved engine configuration. The block bisect can observe native paged prefill in an isolated worker. [Measurement spec](../SPEC.md#layer-bisect) |
| `http` | OpenAI-compatible completions endpoint, base installation | Server-provided IDs, token pieces or decoded text, depending on response mode | Compare one request with concurrent requests sent to the same endpoint. |

## MLX versions

The `metal` extra requires MLX 0.32.4 or newer. Run
`uv sync --frozen --extra metal` to install the pinned stack. The
base package still reads recordings from older versions without MLX.

The fixed projection and decode kernels require the safe-math compiler
option. MLX 0.31.0 rejects it. MLX 0.32.0 and 0.32.3 accept the option
but round some [quantized partial sums](../explanation/rca-quantized-matmul.md#why-the-mlx-version-matters)
early. The exact affine tests passed on 0.32.4, 0.32.5 and 0.33.0 on an M2 Max.

The nightly workflow tests those three releases on macOS 15. It also
builds MLX `main` with its Metal kernels on macOS 26 to catch changes
before the next release. Each job checks the loaded revision and runs
the bitwise tests for quantized and dense projections, sampling and
paged decode. These checks do not cover full model generation.

Run `gh workflow run nightly-properties.yml` to repeat the matrix.
The job summary shows the loaded revision and whether the tests ran.
Only a scheduled test failure on MLX `main` opens a tracking issue.
Build failures appear in the workflow. Check the release jobs before
attributing a failure to MLX.

## Check the vLLM platform

Before loading the model, `mbi` checks that vLLM selected `MetalPlatform`.
If it reports `CpuPlatform`, check that vllm-metal is installed in the
same Python environment. If you set `VLLM_PLUGINS`, include `metal` and
restart the process. Both platforms can report `cpu` as the device type.

## Model families on vLLM-Metal

Check the [five-family study](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/families-m2-max.md)
before choosing a checkpoint. The invariant worker matched all 16 solo
sequences in batches of eight on each tested Qwen3 and Llama checkpoint.
Four Llama solo answers changed relative to stock. Keep a stock solo run
if you need to detect this change. Strict mode rejected the tested Gemma 3,
Qwen3.5 hybrid and GLM-4.7 Flash checkpoints.

You can still use MLX-LM to [trace Qwen3.5 attention](invariant-mode.md#trace-a-qwen35-mismatch)
or [compare GLM expert choices](../SPEC.md#layer-bisect). To test Qwen sparse
attention without a checkpoint, use the [QSA check](../how-to/check-qsa.md)
with a compatible vLLM-Metal checkout.

## Prefix reuse on vLLM-Metal

Run `VLLM_BATCH_INVARIANT=1 mbi sweep configs/kv.toml --out runs/kv` in the
[offline worker environment](invariant-mode.md#offline-vllm-metal-workers).
The cache study uses a locally cached model at a pinned revision. Its
`prefix_caching` and `kv_cache_dtype` axes select fresh, paired trials.
Use a separate output directory per worker mode. Each run replaces
`cache-reuse.json` on success. Ordinary batch sweeps keep prefix caching
off and continue to use resumable JSONL cells.

| KV storage | Prefix caching off | Prefix caching on |
| --- | --- | --- |
| BF16 | Cold repeat control | Verified prefix hits after solo and paired primers |
| FP8 | Unsupported in 0.34.0 | Unsupported in 0.34.0 |

For exact replay on the stock 4-bit Qwen2.5-0.5B worker, keep caching off.
Changing the primer batch changed two of 20 sequences on an M2 Max.
The invariant worker matched all 20 for these short prompts.
[Measurements, limitations and rerun instructions](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/kv-reuse-m2-max.md)

### Reproduce a prefix-hit mismatch

Use the [offline worker environment](invariant-mode.md#offline-vllm-metal-workers)
with a local `mlx-community/Qwen2.5-0.5B-Instruct-4bit` snapshot at
`a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. Set `MODEL` to that directory.

```sh
python -m examples.staggered --model "$MODEL" --cache-pressure --seed 46 --scenarios 1 --out runs/native.jsonl
python -m examples.staggered --model "$MODEL" --cache-pressure --seed 46 --scenarios 1 --fixed-prefill --out runs/fixed.jsonl
```

On an M2 Max with vLLM and vLLM-Metal 0.34.0 and MLX 0.32.4 the first
command failed as expected. A cold 17-token prompt produced `[271, 13874]`.
With 16 cached tokens it produced `[271, 220]`. After eviction it produced
`[271, 13874]` again. Both commands use fixed projections and decode.

`--fixed-prefill` also applies the fixed attention order to each prompt
token, exposing only the prefix through that position. All three runs
then produced `[271, 220]`. This option can change the cold answer and
uses extra page table and reduction storage per query. It is opt-in for
this experiment. Ordinary worker runs keep native prefill.

Omit `--seed` and `--scenarios` to run seeds 0 through 199. With fixed
prefill, all 200 probes matched solo after preemption and readmission
with 48 cached tokens. All 200 short prompts matched before, during
and after a prefix hit. Use a new output path for each run. A mismatch
leaves the seed and outputs in the JSONL. An interrupted trial leaves
the active seed in `<output>.seed`.

Nightly CI separately replays 1,000 randomized page layouts on Metal
without a model or scheduler. To replay a failing layout, set
`MBI_CACHE_SEED` to the number in the `cache-failure` artifact and run
`uv run --frozen --extra metal pytest -m metal tests/test_cache_pages.py`
with `MBI_CACHE_SCENARIOS=1`.

## TurboQuant decode on vLLM-Metal

Run `python -m examples.turboquant` from this checkout in a vLLM-Metal
environment with the native TurboQuant operators. No model weights are
needed. The command writes `runs/turboquant.json` and fails if the fixed
decoder changes a request's output bits. It uses the shared paged operator
on 0.34.0 and the dedicated TurboQuant operator on newer builds that provide it.

On an M2 Max with MLX 0.32.5 and [vLLM-Metal 31d4205a](https://github.com/vllm-project/vllm-metal/tree/31d4205a09b9822a03a106f81095bc002d5d2159),
a 128-token request changed when its neighbor grew from 128 to 129 tokens.
The native FP16 `q8_0`/3-bit dispatch went from one partition to two.
The [writer](https://github.com/vllm-project/vllm-metal/blob/31d4205a09b9822a03a106f81095bc002d5d2159/vllm_metal/metal/kernels_v2/turboquant.metal#L330-L434)
computes key ranges and rotated value RMS per token and KV head, in groups
of 32 channels. Packed keys, values, scales and zero points matched byte
for byte with and without the neighbor.

| Target compared with its own solo run | Native changes | Fixed changes |
| --- | ---: | ---: |
| Beside 128 tokens | 0/90 | 0/90 |
| Before 129 tokens | 90/90 | 0/90 |
| After 129 tokens | 90/90 | 0/90 |

The 90 cases cover nine key names including aliases, five value widths
and FP16/BF16. Each uses 16 query heads, two KV heads, 128 channels and
16-token pages. For `q8_0` keys and 3-bit values, both decoders had
about 0.026 root mean square error against uncompressed fixed attention.
The median native and fixed times over 30 alternating pairs were 0.335
and 0.342 ms in FP16, and 0.365 and 0.322 ms in BF16. These short calls
include host setup and synchronization. They exclude cache writes.

`mbi.kernels.turboquant.fixed_turboquant_decode` expands the referenced
blocks and reduces each request in fixed 512-token chunks. The temporary
uncompressed buffers grow with the batch's live context. This is an
operator experiment. The invariant worker still requires uncompressed KV.

## Compare attention operators

Run `python -m examples.attention_variants` from this checkout with
[vLLM-Metal 31d4205a](https://github.com/vllm-project/vllm-metal/tree/31d4205a09b9822a03a106f81095bc002d5d2159)
and its native operators. It needs no model. Inspect
`runs/attention-variants.json` for the number of changed output words
per case. The [operator results](support-matrix.md#attention-operator-experiments)
count cases where at least one word changed relative to that schedule's
own solo run. They cover FP16 and BF16, batches of two and eight and
both end positions on an M2 Max with MLX 0.32.5.

- **MLA.** With FP16 and 16 heads, changing a neighbor from 63 to 64
  tokens split a 63-token request. Six output words changed. The fixed
  plan requests enough splits to keep each span at 32 tokens, up to
  8,192 tokens in the study. This can use more scratch space. The native
  planner still enforces its 128 MiB limit. More heads leave less room
  for splits, so these context lengths apply only to the tested 16 heads.
- **Paged attention.** `fixed_paged_decode(..., sliding_window=256)` starts
  the first chunk at the first visible token. The window includes the
  current token. Earlier pages can be absent. Keep the logical positions
  in the block table even when the first visible token falls inside a page.
- **GDN.** The check follows the output and the updated convolution and
  recurrent state through one or 16 decode steps. It checks an idle slot
  separately. The experiment excludes prefill and full hybrid models.

The fixed schedules can change the solo result. Check `solo_change` before
using a schedule as a baseline. For two equally long requests at the
maximum tested length, fixed/native median paired time ratios ranged from
0.89 to 0.97 for MLA, 1.36 to 2.82 for sliding windows and 2.99 to 3.42
for full attention across two runs. Each used 30 alternating pairs with
prebuilt plans. These timings exclude model execution and scheduling.

## Compare mixed LoRA adapters

Run `python -m examples.lora` in a vLLM-Metal environment with
[`PunicaWrapperMLX.token_slots`](https://github.com/vllm-project/vllm-metal/blob/31d4205a09b9822a03a106f81095bc002d5d2159/vllm_metal/v1/lora/punica_wrapper.py#L40-L48).
It needs no checkpoint. Inspect `runs/lora.json` for adapter IDs, counts
of changed output words and timings. The example holds the base output
fixed and changes which tokens share a rank-16 or rank-8 adapter.

The native wrapper groups tokens by adapter. On an M2 Max with MLX 0.32.5,
the first FP16 token matched solo when all 63 neighbors used the other
adapter. When they shared its adapter, 20 of its 896 output words changed.
`fixed_mapping` uses two one-row MLX gathers per token with the plugin's
zero-padded weights. Across five layouts, it matched its own solo result
for every row. Its FP16 solo result differed from native in 20 words per
layout. Neither path showed BF16 drift in these cases.

The one-row path took 1.20–1.30 times the native time when all rows
shared an adapter and 0.65–0.77 times the native time when they alternated.
These are median paired ratios over 30 pairs per layout, two runs and
both precisions. Timings exclude routing setup and the base projection.

To check full logits, run `python -m pytest -m metal tests/test_lora_invariant.py`
with the same plugin. The test uses fixed base projections on a two-layer
Qwen2 with dense or 4-bit weights. Wrap the linear layer with LoRA before
creating `ProjectionPlan` so it can find the underlying base layer.
The example excludes embeddings, vision and expert adapters and leaves
the serving worker unchanged.

## Check Qwen3-VL images

Set `MBI_VISION_MODEL` to the local directory for
[`mlx-community/Qwen3-VL-4B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit/tree/2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b).
From this checkout in a vLLM-Metal environment, run

```sh
MBI_VISION_MODEL=/path/to/checkpoint python -m pytest -m metal tests/test_vision_invariant.py
```

The [Qwen3-VL adapter](https://github.com/vllm-project/vllm-metal/blob/31d4205a09b9822a03a106f81095bc002d5d2159/vllm_metal/multimodal/qwen3_vl/adapter.py#L227-L287)
calls the vision tower separately for each image. The test compares the
final features and all three DeepStack outputs bit for bit with isolated
encodes. It uses red, blue and green images with 64, 128 and 289 visual
tokens. It then asks “What color?” about the red image. With that image
first, last or in the middle, all 151,936 next-token logits matched the
standalone MLX-VLM result on an M2 Max with MLX 0.32.5 and MLX-VLM 0.7.11.

Only image encoding receives multiple requests. The language model runs
the target prompt alone. The check does not cover batched text decoding,
video, or reuse of cached encoder outputs.

## Check MLX ring reductions

Check a seeded two-layer FP16 Qwen2 on one Mac. No download of model
weights is needed. Run this from the checkout.

```sh
uv run --frozen --extra metal python -m examples.verify_tensor_parallel
```

Each PASS line means every worker finished and the batch of 32 prompts
matched all 32 solo runs. The verifier also compares the SHA-256 of all
20,480 logit words with the one-rank result. It allows two minutes per
rank count. MLX 0.32.5 can exit zero after a worker fails, so the verifier
requires the launcher's verbose completion message for every worker.

On an M2 Max with MLX 0.32.5 and MLX-LM 0.32.2, four ranks with fixed
local projections still changed 15,110 logits between solo and batch.
Adding adjacent pairs in a fixed order brought that to zero. Changing
the rank count still moved the point where each dot product rounded.

| Local ranks | Fixed sum only vs one rank | Fixed sum and fixed dot-product boundaries vs one rank |
| ---: | ---: | ---: |
| 1 | 0 | 0 |
| 2 | 15,453 | 0 |
| 4 | 15,900 | 0 |

Both columns use fixed local projections. The second divides each
row-parallel input into four equal parts even on one rank. Each part
rounds to FP16 before addition. This reference differs from a single
unsplit dot product in 15,900 logits. The check covers this seeded model
over loopback. It does not cover separate machines or pipeline stages.

The split uses up to four local products and stores their partials.
For 160 rows and 256 outputs, median split/unsplit time ratios were
0.98 and 0.98 at input widths 256 and 512. With half the input per rank
the ratios were 1.03 and 0.98. These are 30 alternating pairs per shape
on one GPU, excluding communication and the rest of the model.

For the individual controls or the reduction benchmark, run

```sh
uv run --frozen --extra metal mlx.launch -n 4 -- python -m examples.tensor_parallel
uv run --frozen --extra metal mlx.launch -n 4 -- python -m mbi bench --op all_sum --out runs/ring4.json
```

Use `-n 2` and a fresh output path for two ranks. For one rank, omit
`mlx.launch -n 4 --` and run Python directly. Rank zero writes the JSON.
Check its `world_size` and watch for launcher warnings on these direct runs.

The benchmark gives each rank a contiguous share of four seeded arrays.
It compares the first, middle and last rows of a 32 × 256 sum with their
solo results. The fixed version gathers rank contributions and adds
adjacent pairs in the input precision. This preserves the same four-leaf
sum at each rank count, at the cost of storing every rank's partials.

| Local ranks | Native FP16 changes | Native FP32 changes | Fixed changes in either dtype |
| ---: | ---: | ---: | ---: |
| 1 | 0/768 | 0/768 | 0/768 |
| 2 | 0/768 | 0/768 | 0/768 |
| 4 | 269/768 | 262/768 | 0/768 |

On an M2 Max with MLX 0.32.5, all 8,192 fixed values also matched the
four-leaf reference at every rank count. Across 30 alternating pairs
on four ranks, median fixed/native timing ratios were 1.38 for FP16
and 1.33 for FP32. These are rank-zero times over loopback.

## HTTP completions

```sh
mbi run --backend http --model local-model --base-url http://127.0.0.1:8000/v1 --batch-sizes 1,4 --limit 2 --out run.jsonl --report report.md
mbi replay run.jsonl --base-url http://127.0.0.1:8000/v1 --out replay.jsonl
```

Use the model name advertised by your server. A host by itself selects `/v1/completions`. You can also supply the API root or the full text completions endpoint. The adapter sends one greedy request per prompt to the completions endpoint. Batch size is the number of concurrent client requests, up to 128. Slot is the original input position. The server decides which requests share a physical batch.

| `--http-mode` | What the harness compares |
| --- | --- |
| `standard` (default) | Numeric IDs when supplied, otherwise returned token pieces and available logprobs. A response with only text and a completion count supports text equality. |
| `token-ids` | Numeric model IDs from a server that implements the vLLM token-ID extensions. |
| `text` | Exact decoded text. The server must return `usage.completion_tokens` to measure throughput. |

If the server returns `finish_reason: "content_filter"`, the run stops before saving results. Two filtered replies can look identical even when the model produced different answers. An empty reply with a normal stop remains valid.

The run manifest records the destination and any server header or system fingerprint returned with completions. Its chip, packages and invariant settings describe the client process.

### Compare LM Studio with direct MLX-LM

On an M2 Max, the same 4-bit DeepSeek Coder V2 Lite checkpoint gave the
following results. Each row compares the first 32 bundled prompts with
**that engine's own solo answers**. Each target occupied position zero
beside three other prompts. Both clients requested greedy decoding with
an eight-token cap and seed zero.

| Path | Target text matching solo | Target matching repeat at four | Whole group matching repeat at four |
| --- | ---: | ---: | ---: |
| LM Studio 0.3.18, MLX backend 0.19.7, four HTTP clients | 32/32 | 32/32 | 32/32 |
| MLX-LM 0.32.2, MLX 0.32.5, batch of four | 28/32 | 32/32 | 32/32 |

Both paths also repeated all 32 solo answers. **None of the solo texts
matched across engines.** LM Studio returned text and token counts.
HTTP concurrency does not show whether requests shared a physical batch.
The endpoint exposed neither input token IDs nor the internal schedule.
Direct MLX-LM used Transformers 5.26.0, which selected `TokenizersBackend`
for the ByteLevel tokenizer. The comparison cannot isolate an engine effect.

Set `MODEL_DIR` to the same local directory that LM Studio loads for
`mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`. The two weight
shards had SHA-256 prefixes `c214f2581fd1` and `7b3da7cd54c7`, in file
order. With the local server listening on loopback port 1234, run from
a checkout with the Metal extra installed.

```sh
lms load mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx --exact \
  --identifier mbi-deepseek --context-length 1024 --ttl 600 -y
mbi run --backend http --model mbi-deepseek \
  --base-url http://127.0.0.1:1234/v1 --http-mode text \
  --limit 32 --batch-sizes 1,4 --slots 0 --max-tokens 8 --repeat-control 1 \
  --out runs/served.jsonl --report runs/served.md
lms unload mbi-deepseek
mbi run --backend mlx-lm --model "$MODEL_DIR" \
  --limit 32 --batch-sizes 1,4 --slots 0 --max-tokens 8 --repeat-control 1 \
  --out runs/direct.jsonl --report runs/direct.md
mbi compare runs/direct.jsonl runs/served.jsonl --text --report runs/answers.md
```

On direct MLX-LM, both text and token IDs changed on `p000`, `p010`,
`p012` and `p016`. To [trace the first-token change on p012](../SPEC.md#deepseek-v2-operator-trace),
use the direct model directory. The HTTP response alone cannot locate it.

### Check Ollama with one and four server slots

Use the same [Qwen2.5 Q4_0 GGUF](#check-parallel-llamacpp-slots) for both
runs. With port 11434 free, start a local server in one terminal.

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_CONTEXT_LENGTH=1024 \
  OLLAMA_NUM_PARALLEL=4 ollama serve
```

In another terminal, set `GGUF` to the absolute file path. Register the
local model under an unused name.

```sh
mkdir -p runs
printf 'FROM %s\n' "$GGUF" > runs/Modelfile.mbi
ollama create mbi-qwen-q4 -f runs/Modelfile.mbi
mbi run --backend http --model mbi-qwen-q4 --base-url http://127.0.0.1:11434/v1 \
  --http-mode text --batch-sizes 1,4 --slots 0 --limit 100 --max-tokens 16 \
  --repeat-control 1 --out runs/four.jsonl --report runs/four.md
```

Stop that server and restart with `OLLAMA_NUM_PARALLEL=1`. Repeat just
`mbi run` with `one.jsonl` and `one.md` in the same output directory. Run
`mbi compare runs/one.jsonl runs/four.jsonl --text --report runs/slots.md`.

On an Apple M2 Max, each server offloaded 25/25 layers to Metal. The
server logs showed one active slot ID in the control and four distinct
slot IDs with parallelism enabled. Each run followed a two-prompt warmup.

| Ollama | Server slots | Four clients matching solo | Target matching repeat at four | Whole group matching repeat at four |
| --- | ---: | ---: | ---: | ---: |
| 0.40.26 | 1 | 100/100 | 100/100 | 100/100 |
| 0.40.26 | 4 | 100/100 | 100/100 | 100/100 |

All solo repeats matched. Changing the server slot count preserved the
decoded text for all 100 prompts at each client count. This is a short
greedy text check. It cannot establish token or score equality. Even
with identical weights, none of the solo texts matched the separate
llama.cpp study below. Server defaults and builds differed.

### Check parallel llama.cpp slots

With `llama-server` on PATH and a local GGUF file, run this from the
repository root. Append `--limit 2` for a smoke test.

```sh
python3 -m examples.llama_slots /path/to/qwen2.5-0.5b-instruct-q4_0.gguf
```

The script starts a loopback server with eight slots, runs the bundled
prompts and stops the server. It prints the directory under `runs/` with
the Markdown report, JSONL and debug log. The log includes prompt text
and local paths. Check the device and offload count before interpreting
the results as Metal measurements.

On an Apple M2 Max, build `b4713-a4f011e8` offloaded 25/25 layers.
The model was `Qwen/Qwen2.5-0.5B-Instruct-GGUF` at revision
`9217f5db79a29953eb74d5343926648285ec7e67`, file SHA-256
`7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
Each target occupied client position zero, with greedy decoding up to
16 tokens and 1,024 context tokens per server slot.

| Run | Clients | Target text matching solo | Whole batch matching repeat | Target matching repeat |
| --- | ---: | ---: | ---: | ---: |
| First | 1 | Reference | 100/100 | n/a |
| First | 4 | 99/100 | 100/100 | n/a |
| First | 8 | 98/100 | 96/100 | n/a |
| Second | 1 | Reference | 100/100 | 100/100 |
| Second | 4 | 98/100 | 97/100 | 100/100 |
| Second | 8 | 98/100 | 99/100 | 99/100 |

The first recording used schema 1.4, which saved only whole-batch
repeat counts. In the second run, all three failed repeats at four
clients came from neighbors. At eight clients the target itself changed
on a repeat of `p055`. The same solo inputs produced identical text in
both runs. The four-client answer for `p053` differed from solo in
both runs, as did the eight-client answer for `p032`.

These counts measure decoded text only. Scheduling can vary between
runs. A batch difference on one attempt does not establish a stable
failure for a given prompt.

Source revision `a4f011e8d02179f032627130f961eb77ee30401c`

- `examples/server/server.cpp` lines 2884–2895 and 3089–3162 add a token
  per decoding slot and can mix prompt work into the same batch. The
  script counts a decode step only when the number of distinct decoding
  slots equals the logged token count. Both runs recorded 2,155 steps
  with eight decoding slots. This log format is specific to b4713.
- `ggml/src/ggml-metal/ggml-metal.m` lines 2162–2189, 2338–2363 and
  2464–2468 select the Q4_0 kernels. The small-batch path requires K
  divisible by 256 for two through eight rows. K=896 misses that path.
  For untransposed operands with FP32 activations, one plane and K=896
  on this GPU, one through four rows use matrix-vector dispatch. Larger
  row counts use matrix-matrix dispatch. The HTTP trace cannot attribute
  an answer change to a specific kernel.

The matrix describes measurements the adapter can produce. A guarantee for a
specific model, weight format, kernel or chip needs evidence for that
configuration. A process with invariant mode enabled can have zero registered
replacements. Inspect `invariant.swapped_ops` and the recorded backend before
interpreting an on/off comparison. [Invariant mode](invariant-mode.md)

The stock quantized matmul study records measured shapes, weight formats and
the first differing row count on an M2 Max. The quick operator benchmark also
includes dense matmul and attention over gathered pages. [Published operator results](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#operators)
