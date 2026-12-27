---
quadrant: explanation
---

# Sampling semantics and logprob invariance

Greedy decoding picks one token ID from a vocabulary-wide logit vector and, in `mbi`, records the chosen token's log-probability. Even when a model produces identical logits across batch sizes, three sampling details can change token IDs or logprobs: tie-breaking, dtype cast order, and normalization precision.

## Engine contracts

### MLX 0.32.5 and MLX-LM 0.32.2

- **Argmax tie-breaking.** `mlx`'s Metal `arg_reduce_general` kernel runs one threadgroup per row. Within each lane, `ArgMax::reduce_many` scans indices in ascending order and updates only on strict `vals[i] > best.val`. Across lanes and simdgroups, `ArgMax::reduce` breaks equal values by `best.index > current.index`. Ties therefore resolve to the lowest token ID, independent of batch size and slot.
- **Rowwise log-softmax.** `mlx`'s `logsumexp` and `logsumexp_looped` kernels run one threadgroup per row, accumulate `max` and the exponential sum in `float32`, and cast the final scalar back to the input dtype `T`.
- **Order of operations in `mlx-lm`.** In `GenerationBatch._step`, `mlx-lm` computes `logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)` in the model's logit dtype without casting to `float32` first, then passes those normalized `logprobs` into `greedy_sampler` (`mx.argmax(logprobs, axis=-1)`). `batch_generate` returns only `r.logprobs[r.token].item()`.

### `vllm-metal` (`0.34.0`)

`sample_from_logits` routes greedy requests down two separate paths depending on whether sample logprobs are requested:

1. **No sample logprobs (`can_use_native_greedy` and `not needs_logprobs`).** Runs `mx.argmax(logits_2d, axis=-1)` on Metal in the model's raw logit dtype with no `float32` cast and no `log_softmax`.
2. **Sample logprobs requested (`needs_logprobs`, the path `mbi` uses).** Evaluates `logits_2d`, casts to `mx.float32`, bridges to PyTorch CPU, computes `logits.log_softmax(dim=-1, dtype=torch.float32)` (`logprobs_mode="raw_logprobs"`), runs CPU greedy `argmax` on the `float32` logits, and gathers top-K entries with `torch.topk`.

The logprob request changes the execution path. Widening the same stored `bfloat16` logits preserves their values and ties. The normalization precision still affects the chosen logprob.

## Where sampling can break invariance

- **Cast order creates irreversible ties.** Rounding logits to `bfloat16` before `argmax` collapses gaps smaller than half a `bfloat16` ULP into equal values. Once rounded, widening back to `float32` keeps the tie and hands the step to the lowest tied token ID.
- **Low-precision logprob normalization.** Rounding the log-normalizer and subtracting in `bfloat16` can change the result relative to a `float32` reduction. The two paths each remained stable across the measured batch sizes.
- **Top-K ties.** When `top_logprobs = K` cuts across equal logprob values, an unspecified tie-break order in `topk` can change which tied token IDs enter the returned set and perturb partial KL.

## Measured evidence

Measured on Apple M2 Max (`mlx 0.32.5`, `mlx-lm 0.32.2`) with `pytest -m metal tests/test_sampling_invariance.py` (9/9 passed):

- **Tie-break rule:** Across 257- and 4097-wide vocabularies with equal maxima placed at indices `2`, `64`, and `width - 1`, both `mx.argmax` and `mlx-lm`'s `make_sampler(temp=0)` selected token `2` at batch sizes `1`, `7`, and `64` in first, middle, and last slots for both `float32` and `bfloat16`.
- **Cast order:** For `[1.0, 1.0 + 2^-9]`, `mx.argmax` selected token `1` in `float32`, token `0` after casting to `bfloat16`, and still token `0` after widening the rounded `bfloat16` array back to `float32`.
- **Rowwise logprob stability:** `logits - mx.logsumexp(logits, axis=-1, keepdims=True)` matched its `B = 1` reference bit for bit at `B = 1, 2, 7, 32, 64` across first, middle, and last slots in both `float32` (`uint32` bits) and `bfloat16` (`uint16` bits).
- **`bfloat16` vs `float32` logprob drift:** Starting from identical `bfloat16` logits, `bfloat16` and `float32` rowwise logprobs differed at all `257/257` entries (max abs gap `0.03733444`) and all `4097/4097` entries (max abs gap `0.05777550`).

## Contract for invariant sampling mode

The invariant MLX-LM path implements the following greedy sampling contract.

1. **Single `float32` cast before sampling.** Widen logits to `float32` once before `argmax` and before `log_softmax`, using the same path whether or not logprobs are requested.
2. **Per-row `float32` log-softmax.** Reduce each row independently in `float32` and keep logprobs in `float32` rather than rounding the normalizer back to `bfloat16` or `float16`.
3. **Deterministic tie-breaking.** Select the lowest token ID among equal maximum raw logits. Even distinct logits can round to equal fp32 logprobs during normalization. MLX-LM returns the chosen logprob only. A backend that exposes top-K alternatives also needs an explicit ordering for equal scores.

## Running invariant sampling

```sh
VLLM_BATCH_INVARIANT=1 mbi run --backend mlx-lm --model MODEL \
  --batch-sizes 1,8,32 --slots mid --limit 2 --out runs/invariant.jsonl
mbi replay runs/invariant.jsonl --out runs/replay.jsonl
```

The run manifest records `mlx_lm.greedy_sampling` in `invariant.swapped_ops`. The MLX-LM adapter uses a row logits processor to capture the raw winner and center the fp32 row on its maximum. Its shared sampler returns those IDs in batch order. MLX-LM applies rowwise log-softmax to the centered inputs and records the chosen fp32 values. This also preserves per-row winners when a sequence finishes early.

Call `mbi.invariant.sampling.greedy_sample(logits)` for the same computation on a two-dimensional MLX array. Use `result.token_ids` and `result.chosen_logprobs` to read the two batch-length arrays. Each row needs a finite maximum. Negative infinity can mask other entries. One finite choice yields exactly positive zero as its logprob.

The Metal tests compare chosen-logprob bits at every batch size from 1 through 64 for identical input rows, across fp16, bf16, and fp32. Model layers can still produce different input logits for different batch shapes. The vLLM-Metal engine has a separate sampling path.
