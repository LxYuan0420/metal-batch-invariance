"""Startup policy for resolved vLLM configs, including MLX-only weight metadata."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from mbi.invariant.support import (
    ALLOW_UNSUPPORTED,
    check_invariant_support,
    supports_batch_invariance,
)

from support_examples import REFUSALS, Model, render


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3"])
def test_dense_bfloat16(family: str) -> None:
    model = Model(hf_config=SimpleNamespace(model_type=family))
    assert supports_batch_invariance(model, None) == (True, "dense bfloat16")
    check_invariant_support(model)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_affine_weights(bits: int, group: int) -> None:
    quant = {"bits": bits, "group_size": group}
    model = Model(hf_config=SimpleNamespace(model_type="qwen2", quantization=quant))
    assert supports_batch_invariance(model, None) == supports_batch_invariance(model, quant)
    assert supports_batch_invariance(model, quant) == (
        True,
        f"affine {bits}-bit, group size {group}",
    )
    check_invariant_support(model)
    check_invariant_support(
        Model(
            hf_config=SimpleNamespace(model_type="llama", quantization={**quant, "mode": "affine"})
        )
    )


@pytest.mark.parametrize(("model", "reason"), REFUSALS)
def test_refusal_exposes_the_reason(
    model: Model, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ALLOW_UNSUPPORTED, "true")
    eligible, message = supports_batch_invariance(model, None)
    assert not eligible and reason in message
    with pytest.raises(ValueError) as error:
        check_invariant_support(model)
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("quant", "reason"),
    [
        ({"bits": 2, "group_size": 64}, "bit width"),
        ({"bits": 4, "group_size": 16}, "group size"),
        ({"bits": 4, "group_size": 64, "mode": "mxfp4"}, "affine"),
        ({"bits": 4, "group_size": 64, "layer.0": False}, "per-layer"),
        ({"bits": 4}, "group size"),
        ("4bit", "uniform"),
    ],
)
def test_mlx_quantization_cannot_pass_as_dense(
    quant: object, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ALLOW_UNSUPPORTED, raising=False)
    model = Model(hf_config=SimpleNamespace(model_type="qwen2", quantization=quant))
    with pytest.raises(ValueError, match=reason):
        check_invariant_support(model)


def test_generated_matrix_matches_policy() -> None:
    root = Path(__file__).resolve().parents[1]
    assert render() == (root / "docs/reference/support-matrix.md").read_text()
