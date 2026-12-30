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
startup decision. They do not establish token equality or that a separate
worker installed the requested operations. Check the [registry](invariant-mode.md)
and compare the target request with its solo run.

For exploratory measurements, `MBI_ALLOW_UNSUPPORTED=1` permits an unsupported
configuration with a warning. It cannot bypass the engine's own restrictions
or enable missing kernels. Removing the override restores the check on a
reused Python backend.
