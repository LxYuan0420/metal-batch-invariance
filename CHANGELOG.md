# Changelog

## Unreleased

- MLX-LM sweeps preserve prompt tokenization across batch sizes, validate shared decode admission, and report when partial KL is unavailable.

- The vLLM measurement harness records effective engine settings and package revisions. It rejects oversized batches and missing chosen-token logprobs, and reports top-logprob shortfalls.

- Repository skeleton, measurement harness, reports, MLX kernels, and the invariant mode are landing on `main`. The 0.1.0 notes are written when that set is tagged.
