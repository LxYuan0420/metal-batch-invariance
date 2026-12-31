---
quadrant: explanation
---

# Why compare a prompt to itself?

A changed output has several possible causes. The harness keeps the target
prompt, checkpoint and greedy sampling settings fixed, then changes the batch
size or the target's physical slot. A solo generation supplies the reference
sequence. Deterministic filler ordering makes the mixed batch reproducible.

A fixed-batch repeat control asks a different question. It submits the same
batch again and checks the complete returned rows, including tokens and
logprobs. Repeated matches establish repeatability for that input and
configuration. A repeatable result at one batch size can still differ from a
repeatable result at another.

Sequence agreement counts a match only when all generated token IDs and the
sequence length match. Logprob differences measure numerical changes. After
two sequences select different tokens, the chosen logprobs at an aligned
position can refer to different tokens. Keep those distinctions when relating
an operator's changed bits to a model run. [Report guide](../how-to/read-a-report.md)

The same prompt can appear at several slots. The per-cell interval uses the
prompts measured at one size and slot. The pooled rate counts each observed
pair, so a prompt measured in three slots contributes three pairs. [Measurement specification](../SPEC.md)

## Background

A [vLLM-Metal control](https://github.com/vllm-project/vllm-metal/issues/1233)
reported a greedy request that diverged at token 46 in a mixed batch.
A difference this late makes the first changed score useful even when
the first few tokens match. Read [how batch size can change a token](reduction-order.md)
for an example of the arithmetic behind this behavior.

- [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
  explains how changing the reduction order can change inference results.
- [Upstream vLLM](https://docs.vllm.ai/en/stable/features/batch_invariance/)
  uses `VLLM_BATCH_INVARIANT=1` for batch invariance on supported devices.
  Check [the operations installed by this project](../reference/invariant-mode.md)
  when interpreting a Metal run.
- [MLX quantized matmul dispatch](https://github.com/ml-explore/mlx/issues/4819)
  illustrates how changing the row count can select different Metal kernels.
