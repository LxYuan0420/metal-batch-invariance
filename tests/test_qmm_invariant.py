"""Exercise quantized projections across row counts, slot positions and weight formats."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
from typing import Any, Literal

import numpy as np
import pytest
from mbi.kernels.quantized import invariant_qmm
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits

from kernel_harness import assert_row_invariant, stock_must_fail

Strategy = Literal["padded", "dequant_locked", "split_k"]


_SCHEDULES = [("padded", 16), ("padded", 32), ("dequant_locked", 16), ("split_k", 16)]


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return import_module("mlx.core")


@pytest.mark.metal
@pytest.mark.parametrize(
    ("strategy", "tile_rows", "dtype"),
    [(*schedule, "float16") for schedule in _SCHEDULES] + [("split_k", 16, "bfloat16")],
)
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_all_row_counts(
    mx: Any, strategy: Strategy, tile_rows: Literal[16, 32], bits: int, group: int, dtype: str
) -> None:
    # A different cyclic permutation at each M moves rows across tile boundaries.
    # Compare every output word with the corresponding row's own singleton.
    rng = np.random.default_rng(193)
    rows, k, n = 256, 128, 32
    with mx.stream(mx.gpu):
        scalar = getattr(mx, dtype)
        inputs = mx.array(rng.normal(size=(rows, k)), dtype=scalar)
        weight = mx.array(rng.normal(size=(n, k)), dtype=scalar)
        packed = mx.quantize(weight, group_size=group, bits=bits)

        def words(x: Any) -> np.ndarray:
            result = invariant_qmm(
                x, *packed, group_size=group, bits=bits, strategy=strategy, tile_rows=tile_rows
            )
            return np.asarray(output_bits(mx, result))

        expected = np.concatenate([words(inputs[i : i + 1]) for i in range(rows)])
        for m in range(1, rows + 1):
            order = (np.arange(m, dtype=np.int32) + m) % rows
            np.testing.assert_array_equal(
                words(inputs[mx.array(order)]), expected[order], err_msg=f"M={m}"
            )


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize(("strategy", "tile_rows"), _SCHEDULES)
def test_strided_affine_values_and_nan_neighbors(
    mx: Any, dtype: str, bits: int, group: int, strategy: Strategy, tile_rows: Literal[16, 32]
) -> None:
    # Construct known packed words independently of MLX quantize/dequantize.
    # Dyadic scale/bias and small integer inputs keep these dot products exact.
    rng = np.random.default_rng(193)
    n, k = 7, 256
    codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint32)
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    words = np.sum(codes.reshape(n, -1, per_word) << shifts, axis=-1, dtype=np.uint32)
    scales = rng.choice([0.125, 0.25], (n, k // group))
    biases = scales * rng.choice([-4.0, 1.0], (n, k // group))
    x = rng.integers(-2, 3, (17, 2 * k))
    dense = codes * scales.repeat(group, axis=1) + biases.repeat(group, axis=1)
    with mx.stream(mx.gpu):
        scalar = getattr(mx, dtype)
        packed = (
            mx.array(words.T.copy()).T,
            mx.array(scales.T.copy(), dtype=scalar).T,
            mx.array(biases.T.copy(), dtype=scalar).T,
        )
        inputs = mx.array(x, dtype=scalar)[:, ::2]

        def project(rows: Any) -> Any:
            return invariant_qmm(
                rows, *packed, group_size=group, bits=bits, strategy=strategy, tile_rows=tile_rows
            )

        result = project(inputs)
        expected = mx.array(x[:, ::2] @ dense.T, dtype=scalar)
        np.testing.assert_array_equal(output_bits(mx, result), output_bits(mx, expected))
        padded = mx.pad(inputs, ((0, 15), (0, 0)), constant_values=float("nan"))
        poisoned = project(padded)
        np.testing.assert_array_equal(output_bits(mx, poisoned)[:17], output_bits(mx, result))


@pytest.mark.metal
@pytest.mark.parametrize(
    "arm",
    [
        "padded",
        "dequant_locked",
        "split_k",
        pytest.param(
            "stock", marks=stock_must_fail(reason="M2 Max MLX 0.32.4 changes QMM at M=14")
        ),
    ],
)
def test_recorded_qmm_dispatch_witness(mx: Any, arm: Any) -> None:
    if arm == "stock" and (
        version("mlx") != "0.32.4" or mx.device_info(mx.gpu)["device_name"] != "Apple M2 Max"
    ):
        pytest.skip("stock witness pinned to M2 Max and MLX 0.32.4")
    width = 2048
    with mx.stream(mx.gpu):
        weights = mx.random.uniform(-1, 1, (width, width), dtype=mx.float16, key=mx.random.key(0))
        pool = mx.random.uniform(-1, 1, (34, width), dtype=mx.float16, key=mx.random.key(1))
        packed = mx.quantize(weights, group_size=64, bits=4)

        def project(indices: np.ndarray) -> np.ndarray:
            x = pool[mx.array(indices)]
            if arm == "stock":
                out = mx.quantized_matmul(x, *packed, transpose=True, group_size=64, bits=4)
            else:
                out = invariant_qmm(x, *packed, group_size=64, bits=4, strategy=arm)
            return np.asarray(output_bits(mx, out))

        assert_row_invariant(project, np.arange, [2, 14, 17, 33], probe_rows=[0])


@pytest.mark.parametrize("tile_rows", [16, 32])
@pytest.mark.parametrize(
    ("mode", "bits", "group"),
    [
        ("affine", 4, 64),
        ("affine", 3, 32),
        ("mxfp4", 4, 32),
        ("mxfp8", 8, 32),
        ("nvfp4", 4, 16),
    ],
)
def test_packed_call_geometry(
    monkeypatch: pytest.MonkeyPatch, tile_rows: Literal[16, 32], mode: str, bits: int, group: int
) -> None:
    """Observe every underlying dispatch shape, including a noncontiguous tail."""
    from types import SimpleNamespace

    from mbi.kernels import quantized

    calls = []

    def capture(
        block: np.ndarray,
        weight: np.ndarray,
        scales: np.ndarray,
        biases: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        assert block.flags.c_contiguous
        assert weight is w and scales is scale and biases is bias
        assert kwargs == {"transpose": True, "group_size": group, "bits": bits, "mode": mode}
        calls.append(block.copy())
        return block[:, :1]

    api = SimpleNamespace(
        uint8=np.uint8,
        uint32=np.uint32,
        float16=np.float16,
        bfloat16=object(),
        zeros=np.zeros,
        contiguous=np.ascontiguousarray,
        pad=np.pad,
        concatenate=np.concatenate,
        quantized_matmul=capture,
    )
    monkeypatch.setattr(quantized, "import_module", lambda _: api)
    x = np.arange(33 * 128, dtype=np.int32).astype(np.float16).reshape(33, 128)[:, ::2]
    w = np.zeros((1, x.shape[1] * bits // 32), dtype=np.uint32)
    scale = np.ones((1, x.shape[1] // group), dtype=np.float16 if mode == "affine" else np.uint8)
    bias = np.zeros_like(scale) if mode == "affine" else None
    packed = (w, scale, bias) if bias is not None else (w, scale)
    for m in (0, 1, 16, 17, 32, 33):
        calls.clear()
        out = invariant_qmm(
            x[:m], *packed, group_size=group, bits=bits, mode=mode, tile_rows=tile_rows
        )
        np.testing.assert_array_equal(out, x[:m, :1])
        assert [block.shape for block in calls] == [(tile_rows, 64)] * (
            (m + tile_rows - 1) // tile_rows
        )
        if m % tile_rows:
            np.testing.assert_array_equal(calls[-1][m % tile_rows :], 0)


def test_qmm_contract_rejects_invalid_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from mbi.kernels import quantized

    api = SimpleNamespace(uint8=np.uint8, uint32=np.uint32, float16=np.float16, bfloat16=object())
    monkeypatch.setattr(quantized, "import_module", lambda _: api)
    x = np.ones((1, 64), dtype=np.float16)
    w = np.zeros((2, 8), dtype=np.uint32)
    scale = np.ones((2, 1), dtype=np.float16)
    inputs: dict[str, Any] = dict(x=x, w=w, scales=scale, biases=scale, group_size=64, bits=4)
    fp_scale = np.ones((2, 2), dtype=np.uint8)
    fp: dict[str, Any] = dict(mode="mxfp4", group_size=32, scales=fp_scale, biases=None)
    cases: list[tuple[dict[str, Any], str]] = [
        ({"strategy": "unknown"}, "strategy"),
        (fp | {"strategy": "split_k"}, "4- or 8-bit affine"),
        ({"strategy": "split_k", "bits": 2, "w": w[:, :4]}, "4- or 8-bit affine"),
        ({"tile_rows": 17}, "tile_rows"),
        ({"bits": 7}, "unsupported QMM format"),
        ({"group_size": 16}, "group size"),
        ({"mode": "unknown"}, "unsupported QMM format"),
        (fp | {"bits": 8}, "unsupported QMM format"),
        (fp | {"group_size": 64}, "group size"),
        (fp | {"scales": fp_scale[:, :1]}, "one scale"),
        (fp | {"scales": fp_scale.astype(np.float16)}, "uint8 scales and no biases"),
        (fp | {"biases": fp_scale}, "uint8 scales and no biases"),
        ({"x": x[0]}, "two matrices"),
        ({"w": w[0]}, "two matrices"),
        ({"x": x[:, 1:]}, "input K"),
        ({"w": w[:, 1:]}, "input K"),
        ({"scales": scale.T}, "one scale"),
        ({"biases": None}, "one scale and one bias"),
        ({"biases": scale.T}, "one scale and one bias"),
        ({"w": w.astype(np.int32)}, "uint32"),
        ({"x": x.astype(np.float32)}, "float16"),
        ({"scales": scale.astype(np.float32)}, "share a dtype"),
        ({"biases": scale.astype(np.float32)}, "share a dtype"),
    ]
    for changes, reason in cases:
        with pytest.raises(ValueError, match=reason):
            invariant_qmm(**(inputs | changes))
