---
quadrant: explanation
---

# RFC for invariant projections and paged decode in `vllm-metal`

**Proposed changes against 0.34.0.** Paths below are relative to
`vllm_metal/`. Keep the scheduler, sampler and native attention ABI unchanged.

## Worker startup

1. In `v1/worker.py`, snapshot `vllm.envs.VLLM_BATCH_INVARIANT` in
   `MetalWorker.__init__`. vLLM already parses this integer flag and uses it
   to select compatible operations. A separate Metal flag could disagree.
   Keep stock behavior when unset or `0`. With `1`, check the resolved
   `self.model_config` against the [eligibility rules](../reference/support-matrix.md)
   before loading weights. Reject unsupported configurations with the reason.
2. In `MetalWorker.load_model`, immediately after `self.model_runner.load_model()`,
   bind the fixed projections on `self.get_model()`. This precedes
   `ModelCachePolicy._initialize_upstream_storage` in `v1/cache_policy.py`,
   where `runtime.patch_model` wraps attention. Port the model-local
   `ProjectionPlan.bind` logic from `mbi/invariant/ops.py` into a new
   `v1/batch_invariant.py`. Preserve bias, `out_features` and tied readout
   via `as_linear`. Leave embedding lookups alone. Save the original projection
   owners so startup failure and `MetalWorker.shutdown` can restore them
   even after wrappers hide the inner attention modules.
3. Add `invariant_decode = False` to `MetalPagedKVCache` in
   `attention/caches/kv_cache.py`. For enabled workers, validate
   `self.model_runner.paged_attention_runtime` before warmup in
   `MetalWorker.compile_or_warm_up_model`. Require SDPA, uncompressed KV,
   matching physical and kernel blocks of 16 or 32, and head width 64 or 128.
   Reject speculative decoding and score modifiers. Then enable the field
   on `runtime.kv_cache`.

## Packed attention

In `attention/impls/sdpa.py`, keep the single `reshape_and_cache` write
in `sdpa_forward`. Use its returned strided K/V views for both reads.
For enabled caches, let `d = ctx.num_decode_requests`.

- For zero decode requests, keep native prefill, including one-token chunks.
- Require `d == ctx.num_decode_tokens` and `ctx.verify_window_q == 1`.
  Run [fixed decode](../explanation/fixed-paged-decode.md) on the first
  `d` queries, table rows and lengths with `ctx.max_decode_context_len`
  and the layer scale. Skip native attention for pure decode.
- For mixed batches, keep the original read-only `paged_attention_primitive`
  call with all packed offsets and routing hints. Concatenate fixed outputs
  with `native_output[d:]` before truncation and output projection.
  This computes the decode prefix twice and preserves native prefill routing.

The [proposed changes](pr-series.md) separate routing, projections and
worker admission for review.

## Evidence to require

Log installed operation names once after warmup and expose them through
`MetalWorker.mbi_operations()`. Have the harness call `LLM.collective_rpc`
and require matching replies before recording `invariant.enabled` and
`invariant.swapped_ops`. A driver flag alone cannot confirm worker bindings.

Test disabled startup, refusal, binding order and cleanup. On Metal, compare
solo and batched decode bits at 512 and 513 tokens with strided KV.
Check mixed row order, native prefill output and a single cache write.
Measure mixed-batch cost separately. These checks leave full-model token
parity and prefill invariance open.

## Reproduce greedy identity with a local two-layer model

The [test patch](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/patches/vllm-metal-0.34.0-batch-invariance.patch)
adds `tests/test_batch_invariance.py` to a clean `vllm-metal` test checkout.
It exercises the prototype in this project. It requires the 0.34.0 Metal
plugin environment and the `run_in_spawn_process` fixture from
`tests/conftest.py` (tested at `e30bad1ad78e`). Make this project's
`mbi` package importable in that environment. The test creates a seeded
bf16 Llama in pytest's temporary directory and supplies token IDs directly.
It downloads no weights or tokenizer.

From the test checkout, set `MBI` to this repository's absolute path.

```bash
git apply --check "$MBI/patches/vllm-metal-0.34.0-batch-invariance.patch"
git apply "$MBI/patches/vllm-metal-0.34.0-batch-invariance.patch"
PYTHONPATH="$MBI" VLLM_METAL_E2E=1 python -m pytest -m slow tests/test_batch_invariance.py
```

The test uses a fresh spawned process with a 120-second timeout. It keeps
the engine in that process to observe the real paged decode calls. Two
prompts straddle a 16-token page boundary. The test checks the installed
operations, verifies that the scheduler actually reaches both decode
widths and compares eight greedy token IDs for each prompt alone and in
both request orders. A scheduler that serializes both rows fails the test.

With the worker at `6bb3e2b`, MLX 0.32.4 and the 0.34.0 engine on Apple
M2 Max, the test passed in 25.39 seconds under pytest (26.91 seconds
including startup). Token-only
mode can warn that chat template warmup has no tokenizer. The test does
not use chat rendering. These measurements cover one small dense model.
They do not establish parity for quantized checkpoints or mixed prefill.

When the engine owns the flag and reports decode widths, replace the
prototype imports and observation hook with the native engine interfaces.
