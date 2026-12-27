# Metal Batch Invariance

Use the [measurement spec](SPEC.md) to compare the output of one prompt across
batch sizes on Apple Silicon. The [report guide](how-to/read-a-report.md) explains
how to interpret sequence agreement and logprob differences.

- [Sampling semantics](explanation/sampling.md) explains how each engine selects a token.
- [Kernel row invariance](reference/invariance-spec.md) defines probe placement and publishes reproducible dense reference vectors.
- [API stability](reference/api-stability.md) lists public interfaces and their compatibility guarantees.
- [Run JSONL schema](reference/run-schema.md) documents the manifest and generation records.
- [Invariant operation registry](reference/invariant-mode.md) describes how to register and enable an operation.
- [Working in this repository](AGENTS.md) covers local checks and pull requests.
