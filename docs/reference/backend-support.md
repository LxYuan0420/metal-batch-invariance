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
decoder changes a request's output bits.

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

The run manifest records the destination and any server header or system fingerprint returned with completions. Its chip, packages and invariant settings describe the client process.

The matrix describes measurements the adapter can produce. A guarantee for a
specific model, weight format, kernel or chip needs evidence for that
configuration. A process with invariant mode enabled can have zero registered
replacements. Inspect `invariant.swapped_ops` and the recorded backend before
interpreting an on/off comparison. [Invariant mode](invariant-mode.md)

The stock quantized matmul study records measured shapes, weight formats and
the first differing row count on an M2 Max. The quick operator benchmark also
includes dense matmul and attention over gathered pages. [Published operator results](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#operators)
