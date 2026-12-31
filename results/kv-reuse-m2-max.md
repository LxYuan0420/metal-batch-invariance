# Does the batch that filled the prefix cache matter?

**Yes, on this stock worker.** Two of 20 greedy sequences changed when
the same prefix was filled alongside a neighbor instead of alone. The
target request ran alone both times and reused the same number of tokens.
Fifteen of 20 sequences had at least one change in the chosen logprob.
All 20 matched on the invariant worker.

Use the [pinned configuration](../configs/kv.toml) to check a model before
relying on cache reuse for exact replay. Keep caching off for a cold baseline.
The measurements cover a single 4-bit checkpoint and short contexts.

## Results on Apple M2 Max

The target after a two-request primer is the common test case. **Cold**
compares it with a fresh target. **Solo primer** compares it with the
target after the primer ran by itself. With caching off, both are repeat
controls. Each fraction counts complete 16-token sequences.

| Worker | KV dtype | Prefix caching | Reference | Cache hits | ID exact | Chosen exact | Top exact |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Stock | bfloat16 | Off | Cold | 0/20 | 20/20 | 20/20 | 20/20 |
| Stock | bfloat16 | Off | Solo primer | 0/20 | 20/20 | 20/20 | 20/20 |
| Stock | bfloat16 | On | Cold | 20/20 | 18/20 | 0/20 | 0/20 |
| Stock | bfloat16 | On | Solo primer | 20/20 | 18/20 | 5/20 | 5/20 |
| Stock | fp8 | Off | Unsupported | — | — | — | — |
| Stock | fp8 | On | Unsupported | — | — | — | — |
| Invariant | bfloat16 | Off | Cold | 0/20 | 20/20 | 20/20 | 20/20 |
| Invariant | bfloat16 | Off | Solo primer | 0/20 | 20/20 | 20/20 | 20/20 |
| Invariant | bfloat16 | On | Cold | 20/20 | 20/20 | 20/20 | 20/20 |
| Invariant | bfloat16 | On | Solo primer | 20/20 | 20/20 | 20/20 | 20/20 |
| Invariant | fp8 | Off | Unsupported | — | — | — | — |
| Invariant | fp8 | On | Unsupported | — | — | — | — |

[Per-request differences and worker settings](kv-reuse-m2-max.json) ·
[Measurement protocol](../mbi/cache_probe.py)

- Both changes against the solo primer came from 16-token prefixes.
  The first two probes changed at generated tokens 10 and 2 respectively.
  The first probe matched the cold token IDs, so a cold reference alone
  would miss the effect of changing the primer batch.
- Against cold, the two stock changes came at tokens 2 and 7 after hits
  of 16 and 32 tokens. This comparison also changes how the target suffix
  is computed. It cannot isolate the effect of a neighbor.
- The invariant worker used fixed 32-row quantized projections and paged
  decode. These contexts fit a single decode partition. This experiment
  cannot attribute the gain to a particular operator or establish agreement
  with stock across workers.
- The Metal plugin rejected both FP8 KV requests at startup. It stores
  dense paged KV in the model dtype. No FP8 decode or scale reduction ran.
  TurboQuant uses a different cache layout and is outside this measurement.

## Protocol

The probe draws synthetic token IDs with seed 216. It uses five targets at
each prefix length of 16, 32, 64 and 128 tokens. A target adds 17 tokens to
the shared prefix. Its primer adds five different tokens and generates one
token. The two-request call alternates the primer's position alongside an
unrelated 105-token request. Both requests fit the scheduler budget. Slot
refers to submission order.

Each trial runs cold, then after the paired primer, then after the solo
primer. With caching enabled the driver resets the cache before each arm.
It requires zero cached tokens for the cold target and every primer request.
Both primed targets must report exactly the requested prefix length, or
zero in the disabled control. A partial hit stops the experiment.

Scores compare the bit patterns of the returned logprobs. Top compares all
returned token IDs and scores by token ID with five alternatives requested.
Each comparison covers every step, including steps after a token mismatch.
The JSON stores the first differing step, zero-based, or null for agreement.
Fields starting with `primer_` use the solo primer as reference.

## Reproduce

Use the [offline worker environment](../docs/reference/invariant-mode.md#offline-vllm-metal-workers).
Cache `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at revision
`a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` in the local Hugging Face cache.
From the repository root run the two modes separately.

```sh
export VLLM_METAL_MULTIMODAL_MODE=text-only
VLLM_BATCH_INVARIANT=0 python -m mbi sweep configs/kv.toml --out runs/kv-stock
VLLM_BATCH_INVARIANT=1 python -m mbi sweep configs/kv.toml --out runs/kv-fixed
```

Each command runs one fresh process per cell and writes `cache-reuse.json`.
The published input groups both objects under `runs`. Run `make check-results`
to check the saved table on CPU.

The [baseline runtime](baseline-2027-01/runtime.json) used here includes
MLX 0.32.4, vLLM 0.34.0+cpu and vLLM-Metal 0.34.0 on macOS 27.2.1.
The worker ran on Metal with BF16 model dtype, 16-token blocks, a 2 GiB
KV budget, a 192-token context limit, two active sequences and a 256-token
scheduler budget. Sampling was greedy with seed zero, EOS ignored and
asynchronous scheduling off. The engine warned about chat template warmup
because tokenizer initialization was disabled. All requests used token IDs.
