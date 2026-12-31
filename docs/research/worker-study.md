---
quadrant: explanation
---

# When a repeatable answer replaces a stable one

## Abstract

A change that makes greedy generation insensitive to batch size can also
replace answers that already agreed. On an Apple M2 Max we ran 100 prompts
through a 4-bit Qwen2.5 worker, alone and with 31 neighbors. Fixing the
projection and attention schedules increased exact sequence agreement from
82 to 100 prompts. Of the original 82 agreements, four changed to a
different sequence in both placements. Across the 100 batched calls,
generation took 31.1% longer. A paired test on a single batch put the
median overhead at 36.4%. These observations motivate two separate checks
for a serving change. Test consistency within each worker and compare
answers across worker versions. [Recorded results][schedules] ·
[Paired timings][timings] · [Reproduce the analysis](artifact.md)

## 1. Why the old answers matter

Suppose a service records a successful greedy completion in a regression
test. Running the request alongside other users can change that completion.
A new worker might always return the same sequence in both settings. Does
it still pass the old regression test?

Let `S₁` and `S₃₂` denote the stock output token sequences for one prompt
at batch sizes 1 and 32. Let `F₁` and `F₃₂` denote the corresponding fixed
worker outputs. The first check is `F₁ = F₃₂`. To check preservation on an
already stable prompt, also require `S₁ = S₃₂ = F₁`. A count of agreements
within each mode cannot answer that second question.

![Four of 82 stable answers changed. Of the other 18, eleven matched stock solo and seven matched stock batch.](answer-changes.svg)

**Figure 1.** Each square represents one target, grouped by outcome. The
inputs are the [stock archive][stock] and [fixed 32-row archive][fixed].
Every fixed answer agreed across placements. Among the 18 stock failures,
the fixed worker matched the solo choice 11 times and the batched choice
seven times. Among the 82 stock agreements it preserved 78. Thus 89 solo
and 85 batched answers survived the change. These are exact token matches.
There are no quality labels.

## 2. From a score difference to a token change

Greedy decoding chooses a highest-scoring token. It can expose a small
rounding difference when two candidates are close. In the [short-prompt
ablation][arms], target `p003` generated the same first 53 IDs alone and
in slot zero with neighbors `p004` through `p034`. At the next position,
subtract the reported logprob of ID 3070 from that of ID 5512.

| Worker | Solo ID | Batch 32 ID | Solo gap | Batch 32 gap |
| --- | ---: | ---: | ---: | ---: |
| Stock | 5512 | 3070 | +0.015625 | -0.03125 |
| Paged decode | 3070 | 5512 | -0.015625 | +0.03125 |
| QMM | 5512 | 3070 | +0.0625 | 0 |
| Both | 3070 | 3070 | -0.015625 | -0.015625 |

The signs in the stock row show a strict reversal before the generated
histories diverge. A zero gap at reported precision cannot establish an
internal tie. Across the [acceptance run][accept], seven first differences
had strict reversals and eleven had a reported tie on at least one side.
After a token changes, the next step also has a different input. We use
the first difference to study the decision and the full sequence to
measure its effect.

### Two sources of shape dependence

Floating-point additions can round differently when regrouped. Two
operations in this worker choose their grouping using dimensions that a
neighbor can change.

* **Quantized matrix multiplication (QMM).** The number of input rows can
  change [which packed projection the runtime selects](../explanation/rca-quantized-matmul.md).
  We split activations into tiles of a fixed height, pad a short last
  tile, run the packed operation and keep the real rows. The worker uses
  the same height for solo and batched calls. A one-row request therefore
  pays for unused rows. The [projection trials][schedules] compare two
  heights and a native singleton reference.
* **Paged attention.** The [native operator experiment](../explanation/rca-paged-attention.md)
  holds a query and its cached keys and values fixed. Changing the batch
  can change the number of partial reductions. The [replacement](../explanation/fixed-paged-decode.md)
  partitions each request into blocks of 512 tokens. It keeps a maximum,
  exponential sum and weighted value sum in FP32, rescales them to a common
  maximum and merges in ascending partition order. It leaves prefill on
  the native path.

The [operator results][operators] show a dispatch change for a 513-token
context. The short prompts here contain 8–126 tokens and generate only 64.
They never reach that boundary. The operator test establishes one mechanism.
The worker experiment measures the effect of changing two operations and
does not identify the first faulty instruction.

## 3. Experiment and controls

The [acceptance manifest][accept] records an Apple M2 Max with 30 GPU cores
and 32 GiB of unified memory, macOS 27.2.1, MLX 0.32.4, vLLM and
vLLM-Metal 0.34.0. The engine used bfloat16 and a 4-bit
Qwen2.5-0.5B-Instruct snapshot at `a5339a4`. We used 64 sequence slots,
a budget of 8,192 batched tokens, chunked prefill and no prefix caching.

Each target ran alone and in slot zero with the next 31 prompts in corpus
order, wrapping at the end. We generated 64 greedy tokens at seed zero
and requested five logprobs. We count a sequence as equal only if every
token ID matches. The score checks compare the recorded chosen logprob
and the ordered top-five ID and logprob list at each position, including
positions after divergence. They cannot check unreported logits.

### Which operations are necessary on this sample?

We ran all four subsets of the two worker changes on the same short
corpus. In a second experiment, 32 prompts of 512 tokens each generated
16 tokens per target. The [four-arm archives][arms] provide the following
counts.

| Corpus | Worker | Matching sequences | Matching chosen scores | Matching top-five lists | Solo sequences matching stock |
| --- | --- | ---: | ---: | ---: | ---: |
| Short | Stock | 82/100 | 180/6,400 | 100/6,400 | 100/100 |
| Short | Paged decode | 87/100 | 171/6,400 | 101/6,400 | 87/100 |
| Short | QMM | 83/100 | 175/6,400 | 102/6,400 | 86/100 |
| Short | Both | 100/100 | 6,400/6,400 | 6,400/6,400 | 89/100 |
| 512 tokens | Stock | 32/32 | 35/512 | 32/512 | 32/32 |
| 512 tokens | Paged decode | 32/32 | 33/512 | 32/512 | 32/32 |
| 512 tokens | QMM | 32/32 | 96/512 | 96/512 | 32/32 |
| 512 tokens | Both | 32/32 | 512/512 | 512/512 | 32/32 |

Only the combined intervention achieved exact agreement on all measured
scores in both experiments. A sequence-only test on the second corpus
would pass every arm. Those longer prompts also change the content,
generation length and prefill schedule, so this comparison cannot isolate
the effect of context length.

The separate [acceptance stock run][accept] matched 181 chosen scores
and 101 top-five lists. Stock in the ablation matched 180 and 100.
The [archive comparison][arms] found the same 200 sequences but different
reported scores on three batched targets. We keep those samples separate.
The acceptance run's 95% Wilson intervals for sequence agreement are
73.3–88.3% for stock and 96.3–100% for the original fixed schedule.
Overlapping neighbors limit a population interpretation.

## 4. Generation cost

The [schedule study][schedules] reported these sums of sequential generation
times. Each column includes 100 calls. Startup is excluded.

| Schedule | Solo, 100 calls | Batch 32, 100 calls | Batch 32 / stock | Exact sequences |
| --- | ---: | ---: | ---: | ---: |
| Stock | 62.57 s | 122.49 s | 1.000× | 82/100 |
| Fixed 16 | 164.84 s | 211.90 s | 1.730× | 100/100 |
| Fixed 32 trial | 177.92 s | 159.64 s | 1.303× | 100/100 |
| Fixed 32 worker | 160.47 s | 160.60 s | 1.311× | 100/100 |

Both fixed schedules produced the same 200 generation records apart from
latency. At batch 32 the larger tile replaces two packed calls with one
per decode projection. Solo generation still cost 2.56× stock. A switch
back to a different reduction for small batches would undermine the
comparison that motivates the change.

A separate [15-pair test][timings] held the input batch fixed and alternated
the worker order. Each call produced 2,048 tokens. With two warmups per
mode, the median paired ratio was 1.364× with a 95% order-statistic
interval of 1.170–1.434×. This estimates timing variation on one batch.
It is not a confidence interval for the corpus totals. See the
[rollout decision](../rfc/default-on-vllm-metal.md) for its cost threshold.

## 5. A second use for score comparisons

A trainer may rescore tokens generated by an incremental sampler. Even
when the IDs are identical by construction, the two computations can
assign different probabilities. A [separate MLX-LM test][parity] held
each sampled sequence fixed and ran one uncached teacher forward. With
4-bit weights the stock teacher matched 5,435 of 6,400 chosen scores
and zero full vocabulary vectors. Matching the sampler's projection
shapes and attention queries together produced 6,400 matches on each
measure. The archive stores counts of exact vectors. Verifying individual
entries requires inference.

This test used one request at a time. It establishes a forward-pass
result for that stack. It does not test this Metal worker against a
trainer, gradient equality or learning outcomes.

## 6. Related work and limits

Thinking Machines Lab's *Defeating Nondeterminism in LLM Inference*
describes reduction order as a source of batch dependence. The vLLM
*Batch Invariance* documentation describes runtime controls for supported
accelerators. See [background items B4 and B5][background]. Here the
experimental unit is a complete request through an Apple GPU worker,
including quantized projections, paged decode and the sampler. Comparing
four outputs per target exposes the cost of replacing a stable answer.

The worker measurements cover one machine, checkpoint, slot and neighbor
rule. They do not imply reproducibility across chips, library upgrades,
all context lengths or arbitrary serving schedules. For a deployment,
record the existing solo answers, test the new worker in both placements
and review changed answers before switching the default.

## Appendix. Reproducibility

The [artifact guide](artifact.md) lists the input digests, output checks,
software versions and commands. `make reproduce` regenerates Figure 1
and the linked result tables. The [offline demo](talk.md) uses the same
archives. No inference is needed to audit the counts.

[stock]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/acceptance/off.jsonl.gz
[fixed]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/projection-schedules/tile32.jsonl.gz
[accept]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/acceptance/README.md
[arms]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/worker-ablation/README.md
[schedules]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/projection-schedules/README.md
[operators]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/README.md#native-paged-decode-on-m2-max
[timings]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/dispatch-policy-m2-max.json
[parity]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/rl-parity-m2-max.md
[background]: https://github.com/LxYuan0420/metal-batch-invariance/issues/296
