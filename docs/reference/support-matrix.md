---
quadrant: reference
---

# Invariant mode startup checks

<!-- Regenerate with uv run python tests/support_examples.py > docs/reference/support-matrix.md -->

The offline vLLM-Metal backend checks the resolved model after engine creation
and before the first invariant request. Stock runs skip this check.
Eligible configurations use `llama`, `qwen2`, `qwen3` with full attention, bfloat16
activations and one of the weight formats below. Unknown families, mixed
quantization, per-layer overrides and other formats are refused.

| Weight format or reason for refusal | Startup | Policy test |
| --- | --- | --- |
| dense bfloat16 | Eligible | [`test_dense_bfloat16`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| affine 4-bit, group size 32 | Eligible | [`test_affine_weights`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| affine 4-bit, group size 64 | Eligible | [`test_affine_weights`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| affine 4-bit, group size 128 | Eligible | [`test_affine_weights`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| affine 8-bit, group size 32 | Eligible | [`test_affine_weights`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| affine 8-bit, group size 64 | Eligible | [`test_affine_weights`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| affine 8-bit, group size 128 | Eligible | [`test_affine_weights`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| MoE expert routing is unverified | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| hybrid attention and GDN state updates are unverified | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| MLA is unverified | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| multimodal inputs are unverified | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| sliding-window attention is unverified | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| unverified vLLM quantization 'gguf' | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| unverified checkpoint quantization method | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| expected bfloat16 activations, got torch.float16 | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |
| unverified model type 'custom' | Refused | [`test_refusal_exposes_the_reason`](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py) |

Eligibility only permits a measurement. The tests linked here verify the
startup decision. Check the [worker operations](invariant-mode.md#offline-vllm-metal-workers)
and compare the target request with its solo run to measure token equality.

For exploratory measurements, `MBI_ALLOW_UNSUPPORTED=1` runs an unsupported
model with stock operations and a warning. Its manifest records an empty
`invariant.swapped_ops` list. The override cannot bypass the engine's own
restrictions. Removing it restores the check on a reused Python backend.

## MLX-LM experiments

These checks run outside the vLLM-Metal worker and do not change its startup policy.

| Model | Operations | Measured scope |
| --- | --- | --- |
| [Weight formats](invariant-mode.md#check-weight-formats) | `qmm` or `solo_qmm` | 24 layouts |
| [Qwen3 MoE](invariant-mode.md#check-qwen3-moe) | `moe` + `matmul` or `qmm` | Seeded, B=1 to 32 |

## Attention operator experiments

[Compare attention operators](backend-support.md#compare-attention-operators)
on the same inputs in isolation and in batches. These checks do not
enable new model families in the worker.

| Operator | Native changes | Fixed changes |
| --- | ---: | ---: |
| Multi-head latent attention (MLA) | 106/248 | 0/248 |
| Sliding windows of 256 and 4,096 tokens | 150/496 | 0/496 |
| Full attention up to 16,384 tokens | 88/248 | 0/248 |
| Gated delta network (GDN) convolution and history | 0/32 | Native retained |
| GDN recurrent output and state | 0/32 | Native retained |

## Feature isolation

These checks run outside the scheduler. Multimodal serving remains unverified.

| Check | Scope | Result against solo |
| --- | --- | --- |
| [Mixed LoRA][lora] | Text projections, 64 tokens | 5/5 layouts matched with one-row gathers |
| [Qwen3-VL][vision] | Vision tower and DeepStack | 7/7 image placements matched natively |
| [MLX ring][ring] | Qwen2, four fixed partials | 20,480 logits matched across 1, 2 and 4 ranks |

[lora]: backend-support.md#compare-mixed-lora-adapters
[vision]: backend-support.md#check-qwen3-vl-images
[ring]: backend-support.md#check-mlx-ring-reductions
