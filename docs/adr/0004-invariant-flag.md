---
quadrant: explanation
---

# Use one flag and record effective replacements

**Status** — adopted.

`VLLM_BATCH_INVARIANT=1` requests invariant mode using the established vLLM
flag spelling. The CLI enters the process-local registry scope for a
measurement. Each registered entry names its target and replacement. Leaving
the scope restores the original binding according to the registry's ownership
rules.

A run manifest records `invariant.enabled` and `invariant.swapped_ops`.
An enabled scope can contain zero replacements. A process boundary also
matters when an engine executes an operator in a separate worker. Use the
effective operation list and backend-specific evidence when interpreting an
on/off comparison. Replay uses the recorded mode and checks the replacement
set. [Registry contract](../reference/invariant-mode.md)
