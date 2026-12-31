# Batch agreement across five model families on Apple M2 Max

The stock worker changed 13 of 80 greedy output sequences when seven
neighbors joined a batch. **All 80 first-token log probabilities changed.**
Qwen3 and Llama matched every token and chosen score across batch sizes
with invariant mode enabled. Four Llama prompts also changed their solo
answer when the worker changed.

| Family | Stock IDs | Stock chosen | Invariant IDs | Invariant chosen | Solo IDs vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 16/16 | 0/16 | 16/16 | 16/16 | 16/16 |
| Llama 3.2 | 12/16 | 0/16 | 16/16 | 16/16 | 12/16 |
| Gemma 3 | 16/16 | 0/16 | Unsupported | — | — |
| Qwen3.5 hybrid | 13/16 | 0/16 | Unsupported | — | — |
| GLM-4.7 Flash MoE | 10/16 | 0/16 | Unsupported | — | — |

Each fraction counts complete sequences out of 16. IDs compare the
generated token IDs in order. Chosen compares the bits of every returned
chosen-token log probability, including the sign of zero. The first four
rates compare a worker with itself at batch sizes 1 and 8. The final
column compares the two workers at batch size 1. Unsupported means the
strict worker rejected the checkpoint before generation.

[Per-request first differences and checkpoint revisions](families-m2-max.json)
use zero-based positions in prompt order `p000` through `p015`.
A null position means the whole sequence matched. The sample covers one
4-bit checkpoint per family and one batch slot. It cannot establish
agreement for other checkpoints, prompt lengths or schedules.

## Which change mattered on Llama?

The two controls use the same worker limits and prompts. Each enables
one replacement from the invariant worker.

| Single replacement | IDs | Chosen | Solo IDs vs stock |
| --- | ---: | ---: | ---: |
| Paged decode | 14/16 | 0/16 | 14/16 |
| QMM | 16/16 | 16/16 | 14/16 |

Fixing the quantized projections (QMM) alone gave exact batch agreement
on this sample. It changed the solo output for `p002` and `p008`. With
both replacements, the changed solo outputs were `p002`, `p003`, `p005`
and `p006`. Keep a stock reference when evaluating a replacement.
A stable answer can still differ from a previously recorded answer.

## Where the first differences appeared

The native probe compares decoder block outputs on the final prompt token
in a packed prefill. The MLX-LM probe checks individual operations on the
same token in a right-padded batch. The five native input ID digests
matched the checkpoint tokenizers. Layer numbers start at zero.
Different runtimes and layouts can move the first observable difference.
These traces locate prefill drift. They cannot identify which operation
caused a later token choice.

- **Qwen3 4B Instruct 2507.** The stock worker kept every token ID.
  For `p000`, native outputs first differed at block 1. MLX-LM already
  differed at the query projection in block 0. Comparing text alone
  would miss this drift.
- **Llama 3.2 1B Instruct.** Stock IDs changed on `p005`, `p006`, `p009`
  and `p011`. The native trace for `p005` differed at block 0. All four
  MLX-LM traces first differed at its query projection. The two additional
  solo changes on `p002` and `p003` showed the same prefill sensitivity.
- **Gemma 3 1B IT.** The worker guard rejects sliding-window attention.
  This checkpoint mixes 512-token windows and global attention. The short
  probes never reach a window boundary. On `p000` native block 0 differed
  and MLX-LM first differed at its query projection, before applying
  attention. Token agreement here cannot validate window eviction.
- **Qwen3.5 0.8B.** The guard rejects the mix of gated delta network
  (GDN) state updates and full attention. Stock IDs changed on the third
  token of three prompts. Native `p002` first differed at block 1.
  MLX-LM first differed at its GDN input projection `in_proj_z` on
  `p002`, at `in_proj_qkv` in the same block on `p015`, and at the
  block 0 MLP down projection on `p013`. These taps do not measure the
  recurrent state.
- **GLM-4.7 Flash.** The guard rejects expert routing. This model uses
  multi-head latent attention and selects four of 64 routed experts
  after the first dense block. Native `p000` first differed at block 1.
  All six stock ID failures showed MLX-LM differences in block 0, at a
  query projection in five cases and the attention output projection
  in one. The first observed difference there precedes expert routing.

## Reproduce

Run `make check-results` to verify the two tables offline. For a new
measurement use the [offline worker setup](../docs/reference/invariant-mode.md#offline-vllm-metal-workers)
and the [engine versions](baseline-2027-01/runtime.json). Set `MODEL` to
a local snapshot from the JSON and `NAME` to a distinct output stem.
Use a 512 MiB KV allocation (`536870912` bytes) for GLM and 2 GiB for
the other four. The engine reported BF16 for each checkpoint.

```sh
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_METAL_MULTIMODAL_MODE=text-only
export MBI_VLLM_MAX_MODEL_LEN=640 MBI_VLLM_MAX_NUM_BATCHED_TOKENS=1024
export MBI_VLLM_KV_CACHE_MEMORY_BYTES=2147483648
unset MBI_ALLOW_UNSUPPORTED
for flag in 0 1; do
  VLLM_BATCH_INVARIANT=$flag python -m mbi run --backend vllm-metal \
    --model "$MODEL" --quantization 4bit --max-num-seqs 8 \
    --batch-sizes 1,8 --slots 0 --limit 16 --max-tokens 16 \
    --prompts data/prompts.jsonl --out "runs/$NAME-$flag.jsonl"
done
```

Each target occupies slot zero with the next seven corpus rows as
neighbors. Sampling uses temperature zero, seed zero, up to 16 tokens,
normal EOS stopping and five top logprobs. Prefix caching is off.
For the Llama controls use `VllmMetalBackend` with `max_num_seqs=8`
and `worker_ops=("qmm",)` or `worker_ops=("paged_decode",)` inside
`mbi.invariant.use_invariant()`. Pass the same settings to `run_to_path`.

For a native trace, set `INDEX` to the prompt number from `stock_prefill`
in the JSON. For example, use `5` for Llama.

```sh
MBI_VLLM_TRACE_LAYERS=1 VLLM_BATCH_INVARIANT=0 python -m mbi bisect \
  --backend vllm-metal --model "$MODEL" --prompts data/prompts.jsonl \
  --prompt-index "$INDEX" --batch-size 8 --slot 0 --tol 0 \
  --out "runs/$NAME-$INDEX-native.json"
```

For operator traces use the project's locked MLX 0.32.5 and MLX-LM
0.32.2 environment on the same snapshot. The native worker used MLX
0.32.4 and MLX-LM 0.32.3.dev12.

```sh
VLLM_BATCH_INVARIANT=0 uv run --frozen --group dev --extra metal mbi bisect \
  --backend mlx-lm --granularity op --model "$MODEL" --prompts data/prompts.jsonl \
  --prompt-index "$INDEX" --batch-size 8 --slot 0 --tol 0 \
  --out "runs/$NAME-$INDEX-ops.json"
```
