"""Render the startup policy without importing vLLM or loading a checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

from mbi.invariant.support import (
    AFFINE_BITS,
    AFFINE_GROUPS,
    ALLOW_UNSUPPORTED,
    MODEL_TYPES,
    supports_batch_invariance,
)

_TESTS = (
    "https://github.com/LxYuan0420/metal-batch-invariance/blob/main/tests/test_support_matrix.py"
)


@dataclass
class Model:
    hf_config: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(model_type="qwen2"))
    dtype: object = "torch.bfloat16"
    quantization: str | None = None
    is_moe: bool = False
    is_hybrid: bool = False
    use_mla: bool = False
    is_multimodal_model: bool = False
    sliding_window: int | None = None

    def get_sliding_window(self) -> int | None:
        return self.sliding_window


REFUSALS = (
    (Model(is_moe=True), "MoE"),
    (Model(is_hybrid=True), "GDN"),
    (Model(use_mla=True), "MLA"),
    (Model(is_multimodal_model=True), "multimodal"),
    (Model(sliding_window=4096), "sliding-window"),
    (Model(quantization="gguf"), "gguf"),
    (
        Model(
            hf_config=SimpleNamespace(
                model_type="llama", quantization_config={"quant_method": "fp8"}
            )
        ),
        "quantization method",
    ),
    (Model(dtype="torch.float16"), "float16"),
    (Model(hf_config=SimpleNamespace(model_type="custom")), "custom"),
)


def _row(model: Model, test: str, weights: dict[str, int] | None = None) -> str:
    """Resolve an example through the same checks as an offline engine."""
    allowed, reason = supports_batch_invariance(model, weights)
    status = "Eligible" if allowed else "Refused"
    return f"| {reason} | {status} | [`{test}`]({_TESTS}) |"


def render() -> str:
    """Generate the reference from the model examples and the accepted formats."""
    families = ", ".join(f"`{name}`" for name in MODEL_TYPES)
    rows = [_row(Model(), "test_dense_bfloat16")]
    for bits in AFFINE_BITS:
        for group in AFFINE_GROUPS:
            weights = {"bits": bits, "group_size": group}
            rows.append(_row(Model(), "test_affine_weights", weights))
    for model, _reason in REFUSALS:
        rows.append(_row(model, "test_refusal_exposes_the_reason"))
    table = "\n".join(rows)
    return f"""---
quadrant: reference
---

# Invariant mode startup checks

<!-- Regenerate with uv run python tests/support_examples.py > docs/reference/support-matrix.md -->

The offline vLLM-Metal backend checks the resolved model after engine creation
and before the first invariant request. Stock runs skip this check.
Eligible configurations use {families} with full attention, bfloat16
activations and one of the weight formats below. Unknown families, mixed
quantization, per-layer overrides and other formats are refused.

| Weight format or reason for refusal | Startup | Policy test |
| --- | --- | --- |
{table}

Eligibility only permits a measurement. The tests linked here verify the
startup decision. Check the [worker operations](invariant-mode.md#offline-vllm-metal-workers)
and compare the target request with its solo run to measure token equality.

For exploratory measurements, `{ALLOW_UNSUPPORTED}=1` runs an unsupported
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
"""


if __name__ == "__main__":
    print(render(), end="")
