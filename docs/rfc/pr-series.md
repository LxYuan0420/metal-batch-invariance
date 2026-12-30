---
quadrant: explanation
---

# Proposed engine changes

Review the changes independently against a pinned engine version. The
[worker sketch](vllm-metal-diff.md) describes the 0.34.0 prototype.
Paths below are relative to the engine repository. The estimates include
tests and count additions plus deletions. Split a change before review if
it would exceed about 400 lines.

**Every step defaults off.** With the flag unset or zero, require the
same callable identities, dispatch decisions and output bits as before.
Test both cases. Keep partial implementations unavailable through the
public flag until a complete configuration passes the final checks.
Roll back an enabled deployment by clearing the flag and restarting
workers. No checkpoint or cache format changes.

## 1. Establish capability checks (120–190 lines)

Read the existing engine setting in `vllm_metal/platform.py` and check the
resolved model and cache in `vllm_metal/v1/worker.py`. Keep dispatch
unchanged. Reject an explicit request for an unsupported configuration
before serving it. Avoid a second parser or a Metal-only flag.

In `tests/test_platform.py` and `tests/test_v1_worker.py`, check a stock
startup and the exact refusal reason for unsupported models and caches.
Include a Qwen sparse attention model in the refusal tests until its
neighbor-dependent partitioning has separate coverage.
The main risk is reporting an active mode before any bindings exist.
Revert the admission change independently if it affects stock startup.

## 2. Pin the greedy sampling contract (100–180 lines)

Exercise `mlx_greedy_tokens` and `sample_from_logits` in
`vllm_metal/v1/sampling_batch.py` and the CPU logprob path in
`vllm_metal/v1/sampling/sampler.py`. Start with tests in
`tests/test_native_sampling.py` and `tests/test_sampling.py`. Cover exact
ties, unequal logits that round to a tie after normalization, masked
values and requested logprobs. Preserve random sampling.

A different input logit is a projection or attention investigation.
Require a fixed-logit failure before proposing a sampler change. A test
change can be reverted without touching worker execution.

## 3. Bind the vocabulary projection (220–320 lines)

In `vllm_metal/v1/worker.py`, bind supported dense readouts to the loaded
model before `vllm_metal/v1/cache_policy.py` wraps layers. Follow
`vllm_metal/v1/model_adapter.py` for the logits path. Preserve normal
embedding lookup on tied heads and model-owned logits postprocessing.
Exclude custom heads until their execution path is verified. Keep dense
models ineligible until their attention and feed-forward projections also
pass the row-invariance checks. Binding the readout covers only the final
projection.

Test tied and independent readouts in `tests/test_model_adapter.py` and
`tests/test_v1_worker.py`. Compare each row's stored bits to solo and
check that startup failure and shutdown restore the original objects.
Withdraw dense eligibility if a model bypasses the binding.

## 4. Fix the paged decode schedule (260–380 lines)

Pass an immutable decode policy from `vllm_metal/attention/impls/sdpa.py`
through `vllm_metal/metal/mlx_bindings.cpp` and `ops_internal.h` to
`paged_attention.cpp`. Make it part of primitive equivalence. Reuse the
existing partition machinery where it preserves the reduction order.
Keep scratch limits and validate every supported head and block size.
A test-only forced dispatch can bypass those limits.

In `tests/test_gqa_paged_decode.py`, `tests/test_attention_dispatch.py`
and `tests/test_attention_sdpa.py`, test 511, 512 and 513 tokens, mixed
lengths and a packed decode prefix followed by prefill. Require a single
KV write, unchanged prefill and exact solo decode bits. Check that the
mixed route carries the policy through its own dispatch decision. Revert
the binding and native change together and rebuild.

## 5. Cover affine quantized projections (230–340 lines)

Reuse the worker's model bindings for MLX-LM quantized linear layers
and tied embedding readouts. Inspect the objects returned through
`vllm_metal/v1/model_lifecycle.py`. Preserve scales, biases and packed
weights. Fix the reduction grouping for every tile, including solo and
the tail.

In `tests/test_model_lifecycle.py` and `tests/test_model_adapter.py`,
test 4-bit and 8-bit weights, nonzero output bias, unsupported formats
and tile boundaries. Require exact equality with the same row run alone.
Measure peak memory and warmed latency. Withdraw quantized eligibility
independently if dispatch changes with the row count.

## 6. Qualify one configuration (160–260 lines)

Use the [two-layer regression](vllm-metal-diff.md#reproduce-greedy-identity-with-a-local-two-layer-model)
as the token check. Extend it to verify scores and real arrivals.
Run a seeded tiny checkpoint in a fresh worker via
`tests/conftest.py::run_in_spawn_process`. In
`tests/e2e/test_batch_invariance.py`, compare solo with both request
orders and confirm physical decode widths. Compare exact token IDs and
chosen logprobs. Check worker agreement and stock startup. Repeat at fixed batch size with a longer
neighbor. A test that submits two requests but executes them serially
must fail.

Document the supported checkpoint, versions, measured costs and restart
procedure. Advertise only configurations that pass the agreed acceptance
criteria. If a regression appears, remove that configuration from the
capability check and retain the failing case.

## Before submission

The engine's `docs/CONTRIBUTING.md` at `e30bad1a` describes native builds,
checks, performance claims and review limits. Recheck those sections on
the intended base. The 0.34.0 release and that revision use different
paged attention planners. Trace both pure and mixed dispatch before
porting the native change.

- Rebuild changed native sources with `python -m vllm_metal.metal.build`
  and start a fresh process. Run `scripts/lint.sh`, `scripts/test.sh`
  and the changed end-to-end test.
- Run native MLX-LM parity for model changes. Report `EXACT` and
  `TOP_K_MATCH` separately. For performance claims include controlled
  before and after serving measurements.
- Follow the receiving project's sign-off and manual checklist rules.
  Keep at most two changes ready for review at once.
