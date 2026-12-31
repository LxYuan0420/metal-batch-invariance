"""Check fixed-width and native-width projections on the installed Metal runtime."""

from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from examples.quant_formats import DTYPES, measure
from mbi.backends.mlx_unpad import SoloQMM
from mbi.invariant.ops import ProjectionPlan
from mbi.kernels.quantized import QMM_FORMATS, invariant_qmm
from mbi.metal_probe import metal_status

pytestmark = pytest.mark.metal


@pytest.mark.parametrize(("mode", "bits", "group"), QMM_FORMATS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_quantized_projection(mode: str, bits: int, group: int, dtype: str) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    changes = measure(mode, bits, group, dtype)
    assert changes["qmm"] == changes["solo_qmm"] == 0


@pytest.mark.parametrize(
    ("mode", "bits", "group"),
    [("affine", 3, 64), ("mxfp4", 4, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16)],
)
def test_tied_quantized_readout(tiny_qwen: Any, mode: str, bits: int, group: int) -> None:
    mx = import_module("mlx.core")
    nn = import_module("mlx.nn")
    tiny_qwen.set_dtype(mx.bfloat16)
    nn.quantize(tiny_qwen, group_size=group, bits=bits, mode=mode)
    plan = ProjectionPlan(tiny_qwen)
    tokens = mx.random.randint(0, tiny_qwen.args.vocab_size, (33, 1), key=mx.random.key(13))
    for schedule in (None, SoloQMM()):
        with plan.bind(("qmm",), qmm_override=schedule, qmm_tile_rows=32):
            solo = mx.concatenate([tiny_qwen(row[None]) for row in tokens])
            batch = tiny_qwen(tokens)
            plan.check_generation()
            assert mx.all(mx.isfinite(solo)).item()
            assert mx.array_equal(batch.view(mx.uint16), solo.view(mx.uint16)).item()


@pytest.mark.parametrize("mode", ["mxfp8", "nvfp4", "bitnet"])
def test_tied_readout_cannot_mask_unsupported_projections(tiny_llama: Path, mode: str) -> None:
    nn = import_module("mlx.nn")
    model, _ = import_module("mlx_lm.utils").load_model(tiny_llama)
    if mode == "bitnet":
        import_module("mlx_lm.models.bitlinear_layers").bitnet_quantize(model, {})
    else:
        nn.quantize(model, mode=mode, class_predicate=lambda _, m: isinstance(m, nn.Embedding))
        nn.quantize(
            model,
            mode=mode,
            quantize_input=True,
            class_predicate=lambda _, m: isinstance(m, nn.Linear),
        )
    with pytest.raises(ValueError, match="requires dense or weight-only"):
        ProjectionPlan(model)


@pytest.mark.parametrize(
    ("mode", "bits", "group"), [case for case in QMM_FORMATS if case[0] != "affine"]
)
def test_float_formats_dequantize_at_activation_precision(mode: str, bits: int, group: int) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    w = mx.random.normal((16, 128), key=mx.random.key(22)).astype(mx.float16)
    packed = mx.quantize(w, group_size=group, bits=bits, mode=mode)
    output = invariant_qmm(
        mx.eye(128, dtype=mx.float16),
        *packed,
        group_size=group,
        bits=bits,
        mode=mode,
        strategy="dequant_locked",
    )
    expected = mx.dequantize(*packed, group_size=group, bits=bits, mode=mode, dtype=mx.float16)
    assert output.dtype == mx.float16
    assert mx.array_equal(output, expected.T).item()
