---
quadrant: explanation
---

# RFC: Batch-invariant greedy decoding on Metal

**Draft for discussion.** The decision is whether to support an opt-in
mode for offline regression tests. Keep the default path unchanged.

## Summary

A request should produce the same greedy token IDs when it runs alone,
changes slots, or acquires neighbors. Hold model weights, input IDs,
generation settings, software and device fixed. Compare each request
against a solo run **in the same mode**.

On one Apple M2 Max, the prototype improved agreement from **82/100 to
100/100** on a 4-bit Qwen2.5-0.5B checkpoint. Enabling the mode
also changed 11 solo answers. [Control runs and complete records][run]

The worker with fixed 32-row projections took 160.60 s across 100
batch-32 calls, 31.1% longer than stock. This meets the
[initial target](SPEC.md#success-criteria) on one configuration. It supports a diagnostic mode. Keep existing
deployments on their current path. [Schedule comparison][tiles]

## Motivation

A greedy control request was reported to diverge partway through a
mixed batch. A separate quantized projection report connected token
changes to the number of rows. Fixing a seed cannot control the order in
which a GPU adds partial sums. Even a small rounding difference can switch
the winner when two logits are close.

Differences in returned logprobs matter for comparing sampled data with a
trainer forward pass. That is a separate contract. A repeatable inference
result alone cannot establish trainer parity.

The main engine already has a batch-invariance flag, worker initialization
and attention capability checks. Reuse that interface so one setting selects
the mode across the driver and its workers.

## Design

### Activation and failure

1. Read `VLLM_BATCH_INVARIANT` through the engine's environment settings
   when the worker starts. With the flag off, preserve the current model
   loader, kernel routing and sampling paths. Do no extra model traversal.
2. With the flag on, check the resolved model configuration and the attention
   backend's `supports_batch_invariance` capability. Restrict initial trials
   to [eligible full-attention models](reference/support-matrix.md).
   Verify the actual KV format and routing metadata before accepting requests.
3. Initialize once per loaded model, after weight loading and before paged
   attention wraps the layers. Confirm the same operation list from every
   worker. Reject unsupported configurations or inconsistent bindings with
   the reason. Restore the original bindings on startup failure and shutdown.
4. Record the active operators, resolved configuration, model revision and
   device with each run. Changing modes requires a fresh worker.

The original worker recording uses `vllm_metal.qmm` for 16-row tiles.
The 32-row worker reports `vllm_metal.qmm_tile32` so replay can restore
the same schedule. Both workers produced identical token IDs, chosen-token
logprobs and ordered top-five lists on the measured workload.
[Worker comparison][run]

The [worker integration sketch](rfc/vllm-metal-diff.md) describes the
attachment points. The measurement harness currently selects a worker
subclass. An engine implementation should own the choice at construction.

### Stable reductions

| Operation | Constraint | Evidence |
| --- | --- | --- |
| Affine quantized projections, including a tied vocabulary head | Keep the physical row count fixed for each projection. Pad the tail and discard its output. | For a 2,048-square projection the first mismatch was at 14 rows on the measured device. [Dispatch sweep][qmm] |
| Dense projections | Fix the accumulation order along the input dimension for each output. Include the output bias exactly once. | [Dense evidence][dense]. The headline engine run used quantized weights. |
| Paged decode | Partition each request by its own context length. Merge partial attention statistics in a fixed order. | Native outputs changed at 513 tokens when the batch reached 18 requests. [Boundary study][paged] |

Keep cache writes single. For pure decode, read the existing paged cache
with the [fixed reduction](explanation/fixed-paged-decode.md). In mixed
steps, the prototype keeps the native prefill outputs and replaces the
decode prefix. This preserves packed offsets but repeats some work. A
native port should avoid that duplicate computation.

Qwen sparse attention (QSA) needs a separate capability check. In a
[two-request probe][qsa], replacing a short neighbor with a long one
changed the split count from 32 to 16. Of 4,096 target values, 8 changed
in FP16 and 1 in BF16. Restoring the solo split count removed the
differences in both formats. This isolates an operator effect. It leaves
the impact on generated tokens open. Exclude QSA from the initial mode.

Keep the native sampler until a fixed-logit test shows a remaining
failure. Test [greedy selection and logprobs](explanation/sampling.md)
separately. The prototype leaves normalization and prefill attention
unchanged. Long prefill, continuous batching, speculation and prefix-cache
reuse need separate evidence before inclusion.

## Alternatives

- **Serialize all requests.** A useful reference, but it removes the
  scheduling conditions the regression test needs to exercise.
- **Force one sampler or tie rule.** This misses the seven stock failures
  where the reported scores strictly reversed order at the first differing
  token. [First differences][run]
- **Force a fixed schedule inside the array library.** This can remove
  padding and repeated dispatches. A library option needs coverage for the
  supported formats and shapes. It cannot fix engine-specific KV routing.

## Cost

Across 100 batch-32 calls stock took 122.49 s. The [16-row prototype][run]
took 211.90 s and the 32-row worker took 160.60 s. The earlier
[32-row trial][tiles] took 159.64 s, 30.3% longer than stock. The larger
tile saved a dispatch for each 32-row projection. The trial took 7.9%
longer on the solo workload than the smaller tile. Keep a single schedule
for each loaded model. Changing tiles as requests arrive can change the
result for a fixed input row.

With seven alternating pairs on a fixed batch, the 32-row trial measured
a median on/off ratio of 1.327× (95% interval 1.159–1.469×).
The interval covers repeated timings of one batch. The full workload
ran stock first. [Timings and protocol][tiles]

In a separate cached MLX-LM experiment, changing only projections took
1.375× as long per decode step at batch 32. [Projection costs][cost]
That experiment excludes engine scheduling and prefill. Profile those
phases before assigning the engine overhead to a kernel.

## Compatibility

Keep the mode off by default. Enabling it can change the solo reference,
so tag golden outputs with their execution mode. Compare scores within
the same mode and retain the stock reference for migration checks.
The current result covers one checkpoint, one slot and a fixed stack.
The guarantee is specific to the hardware and software versions tested.
Use the [cross-device checks](explanation/reduction-order.md#compare-two-macs)
when moving between Macs or upgrading MLX.

## Testing

- On CPU, check the disabled path, rejection reasons, worker agreement,
  failed initialization and teardown. Test that a mode switch cannot
  reuse old bindings.
- On Metal, compare stored bits against each row's own singleton result
  across dispatch boundaries. Poison unused padding, permute slots and
  mix context lengths. At fixed batch size, replace a short neighbor with
  a long one while holding the target row and its slot fixed. Record the
  partition counts and compare both runs to the same solo result. Keep
  a stock witness on the affected stack.
- For the engine, record the actual scheduled decode width. Compare the
  same tokenized requests solo and together in both orders. Repeat the
  fixed batch to separate run-to-run drift from a neighbor effect.
- Repeat the [acceptance run][run] for every configuration proposed for
  support. Check tokens, chosen scores, timings and peak memory separately.
  A passing kernel test alone cannot qualify an engine configuration.

## Rollout

Start with a small engine regression test. Introduce capability checks,
then review projection and paged attention changes independently. Keep
the flag unavailable on incomplete configurations. Enable the first
configuration only with a passing workload and a published cost.

The [proposed PR series](rfc/pr-series.md) starts with capability tests
and checks greedy sampling. It separates dense readout, paged decode, affine
projections and final qualification. Each step needs tests with the
flag disabled. To revert a deployment, disable the flag and restart
workers with the stock reference.

The [worker rollout proposal](rfc/default-on-vllm-metal.md) and
[MLX dispatch proposal](rfc/default-on-mlx.md) give separate costs,
qualification tests and rollback steps. Both keep the current defaults.

## Open questions

- Which checkpoint and engine versions should define the first supported set?
- Can a native reduction schedule reduce the solo penalty while preserving
  the same result as the 32-row path?
- Which replacements are necessary when tested individually on the same
  engine workload?
- Should exact chosen-token logprobs be a release requirement alongside token
  equality, and how should short top-k lists be compared?

[run]: https://github.com/LxYuan0420/metal-batch-invariance/blob/849bb68e9396e8f25cb4c4c7e330ec4b52169c9f/results/acceptance/README.md
[qsa]: https://github.com/LxYuan0420/metal-batch-invariance/blob/74ccec8044cd58073114802c610a230e5cbd3500/results/qsa-m2-max.md
[qmm]: https://github.com/LxYuan0420/metal-batch-invariance/blob/6bb3e2bb3f10daf56f504df01e8cf9ba2da1d540/results/README.md#operators
[dense]: https://github.com/LxYuan0420/metal-batch-invariance/blob/6bb3e2bb3f10daf56f504df01e8cf9ba2da1d540/results/README.md#dense-matmul-on-m2-max
[paged]: https://github.com/LxYuan0420/metal-batch-invariance/blob/6bb3e2bb3f10daf56f504df01e8cf9ba2da1d540/results/README.md#fixed-partition-decode-on-m2-max
[cost]: https://github.com/LxYuan0420/metal-batch-invariance/blob/6bb3e2bb3f10daf56f504df01e8cf9ba2da1d540/results/projection-cost-m2-max-mlx-0.32.5.md
[tiles]: https://github.com/LxYuan0420/metal-batch-invariance/blob/c7f59173d1b0909b35e6cec2804abcef9d8d98b3/results/projection-schedules/README.md
