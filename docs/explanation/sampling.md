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

The [sampler and trainer comparison](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/rl-parity-m2-max.md) measures how often a full forward pass reproduces the score from incremental decoding. The two paths can emit identical IDs and still assign different probabilities.

## Processors and per-request seeds in vLLM-Metal 0.34.0

A processor can change the winning token even when every input logit is identical
between the solo and batched runs. To test row isolation, hold the target's logits,
history and parameters fixed, then move it among requests with different state.
For structured output, compare the full masked row and check neighboring rows too.

The checks below ran on an Apple M2 Max with MLX `0.32.4`, vLLM `0.34.0+cpu`,
vLLM-Metal `0.34.0` and PyTorch `2.16.0.dev20261013`. The target occupied
first, middle and last slots at batch sizes 1, 2, 7 and 32.

| Operation | Observed result |
| --- | --- |
| Allowed token IDs and bad words | The full masked row and greedy winner matched the expected values. A multi-token ban applied only after the matching suffix. |
| Minimum tokens and logit bias | The stop token was masked before the minimum and available at the minimum. A positive bias changed the winner at every placement. |
| Presence, frequency and repetition penalties | The processed logits matched the expected values for prompt-only tokens and repeated output tokens, including negative logits. |
| Temperature, top-k, top-p and min-p | The CPU sampler preserved the two eligible tokens and the target's twelve seeded draws. A disabled top-p row has the separate tail failure below. |
| Structured grammar mask | On both the MLX CPU and Metal GPU streams, the full masked tensor matched the expected values at all four widths. The scheduler's request ID selected its bitmask, and only the last row of the prefill chunk changed. |

The native GPU sampler reproduced the same 16 target draws at each placement
for four configurations: unfiltered, top-k, top-p and min-p. The 1,025-token
vocabulary spans two sampler blocks. The test exercises mixed seeded and
unseeded neighbors and fails if the target falls back to PyTorch. Both stock
and patched packages passed these four cases. The complete Metal run had
23 passes and five expected failures on stock packages. With both patches
applied, all 28 checks passed with expected failures enforced.

For an eligible native random batch, the plugin derives a row's key from its
explicit seed and the number of tokens that row has already generated. In the
PyTorch CPU sampler the request owns a generator whose state advances with its
draws. Reproducing a draw requires the same sampling path, input logits,
parameters and request position or generator state. Requesting sample logprobs,
or adding a neighbor that requires a CPU-only processor, can switch the batch
to PyTorch. MLX and PyTorch use different random streams. Without a request
seed, scheduling and other requests can consume shared random draws.

The Metal runner rejects custom logits processors. Its normal sampling metadata
leaves the optional thinking-budget hook unset. The table covers operations the
pinned runner can actually select.

### A finite tail with top-p disabled

With logits `[1, 0, -120]` and `top_p=1`, the pinned CPU sampler returns
`-121.31326293945312` for token 2 in processed-logprob mode when sampled alone.
Add one request with `top_p=0.6` and that same entry becomes `-inf`. Token 0
still wins. Its chosen logprob stays at `-0.31326165795326233`, and asking for
raw logprobs preserves the finite tail in both placements. The same finite-tail
failure occurred for a seeded random target with temperature 1 and seed 8.

The softmax probability of token 2 rounds to zero in float32. Grouping the
requests activates vLLM's top-p filter for the batch. On a row with `p=1`,
the stock comparison removes cumulative probabilities at or below zero.
The correction gives disabled rows a cutoff of negative infinity, while rows
with an active filter keep their original threshold. The Metal plugin imports
this operation from vLLM. [Patch for the vLLM 0.34.0 PyTorch implementation](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/patches/vllm-0.34.0-top-p.patch)

The native MLX filter has a different failure before the random draw. With
`top_k=3` and logits `[0, -20, -21, -100]`, a target with `top_p=1`
retained tokens 0, 1 and 2 in isolation. Adding a row with `top_p=0.5`
left only token 0 eligible on both rows. Here the small probabilities are
positive, but float32 cumulative probability rounds to one. Giving disabled
rows an infinite cutoff preserves their top-k candidates. This probe measures
the set presented to the native draw. [Patch for the vLLM-Metal 0.34.0 MLX implementation](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/patches/vllm-metal-0.34.0-top-p.patch)

To verify both corrections, apply each source patch to its corresponding
0.34.0 checkout and use those checkouts in the test environment. Run the
regression from this project.

```sh
pytest -m metal tests/test_processors_invariant.py --runxfail
```

This command requires both disabled-top-p regressions to pass, including on
versions with a known failure. Install the Metal plugin in the test environment. The CPU
sampler tests use PyTorch CPU tensors. The native draw test uses MLX on the GPU.
The grammar test applies xgrammar's bitmask to the packed logits.
