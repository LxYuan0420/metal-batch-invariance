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
