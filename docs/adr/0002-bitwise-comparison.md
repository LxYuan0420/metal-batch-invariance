---
quadrant: explanation
---

# Require identical output words for row invariance

**Status** — adopted.

Moving a row can change the order of floating-point additions. A tolerance
can hide a changed word, including a change near an argmax tie. A kernel
claim therefore compares the same row's stored output bytes at each tested
placement. Preserve dtype and shape and evaluate the entire device output
before extracting the probe.

Accuracy has its own test against an independent higher-precision result.
An implementation that always returns zero can be perfectly row-invariant
and numerically wrong. End-to-end reports compare generated token IDs and
record available logprob differences. These observations answer a different
question from kernel equality.
[Reference vectors and comparison rules](../reference/invariance-spec.md)
