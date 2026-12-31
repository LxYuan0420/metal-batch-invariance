"""Exercise quantized projections across row counts, slot positions and weight formats."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
from typing import Any, Literal

import numpy as np
import pytest
from mbi.kernels.quantized import invariant_qmm
from mbi.kernels.solo_qmv import solo_qmv
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits

from kernel_harness import assert_projection_rows, assert_row_invariant, stock_must_fail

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
    rng = np.random.default_rng(193)
    rows, k, n = 256, 128, 32
    with mx.stream(mx.gpu):
        scalar = getattr(mx, dtype)
        inputs = mx.array(rng.normal(size=(rows, k)), dtype=scalar)
        weight = mx.array(rng.normal(size=(n, k)), dtype=scalar)
        packed = mx.quantize(weight, group_size=group, bits=bits)

        def project(x: Any) -> Any:
            return invariant_qmm(
                x, *packed, group_size=group, bits=bits, strategy=strategy, tile_rows=tile_rows
            )

        assert_projection_rows(mx, inputs, n, project)


def test_solo_qmv_rejects_unsafe_kernel_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject malformed storage before Metal can read a partial pack or output tile."""
    from types import SimpleNamespace

    from mbi.kernels import solo_qmv as module

    dtypes = SimpleNamespace(uint32=np.uint32, float16=np.float16, bfloat16=object())
    monkeypatch.setattr(module, "import_module", lambda _: dtypes)
    x = np.zeros((3, 1, 256), dtype=np.float16)
    w = np.zeros((4, 32), dtype=np.uint32)
    params = np.ones((4, 4), dtype=np.float16)
    for activation, weight, biases, message in (
        (x[:, 0], w, params, "activations"),
        (x, w[0], params, "weight matrix"),
        (x[:, :, :128], w, params, "K > 128"),
        (x, w[:-1], params, "multiple of four"),
        (x, w[:, :-1], params, "packed uint32"),
        (x, w, params[:, :-1], "scale and bias"),
        (x, w, None, "scale and bias"),
        (x, w, params.astype(np.float32), "matching float16"),
    ):
        with pytest.raises(ValueError, match=message):
            solo_qmv(activation, weight, params, biases, group_size=64)


@pytest.mark.metal
@pytest.mark.parametrize("k", [192, 512])
def test_solo_qmv_high_nibble(mx: Any, k: int) -> None:
    """The high digit fits in half, but its product must accumulate in float."""
    with mx.stream(mx.gpu):
        weights = mx.full((4, k // 8), 0xF0000000, dtype=mx.uint32)
        scales = mx.full((4, k // 64), 1 / 16, dtype=mx.float16)
        biases = mx.zeros_like(scales)
        x = mx.zeros((5, 1, k), dtype=mx.float16)
        x[:, 0, 7] = mx.array([65504, -65504, 2.0**-24, -(2.0**-24), -0.0], dtype=x.dtype)
        result = solo_qmv(x, weights, scales, biases, group_size=64)
        expected = mx.concatenate(
            [
                mx.quantized_matmul(x[i : i + 1], weights, scales, biases, group_size=64, bits=4)
                for i in range(len(x))
            ]
        )
        assert mx.all(mx.isfinite(expected)).item()
        np.testing.assert_array_equal(output_bits(mx, result), output_bits(mx, expected))


@pytest.mark.metal
@pytest.mark.parametrize("k", [192, 512])
def test_solo_qmv_bf16_rescaling(mx: Any, k: int) -> None:
    """A packed nibble can lose a tiny activation before multiplication on Metal."""
    with mx.stream(mx.gpu):
        weights = mx.full((4, k // 8), 0xFFFFFFFF, dtype=mx.uint32)
        scales = mx.ones((4, k // 64), dtype=mx.bfloat16)
        biases = mx.zeros_like(scales)
        rows = [2.0**-126, 2.0**-120, float("nan"), 2.0**-116, 1.0]
        x = mx.broadcast_to(mx.array(rows, dtype=mx.bfloat16)[:, None, None], (5, 1, k))
        result = solo_qmv(x, weights, scales, biases, group_size=64)
        for i, value in enumerate(rows):
            if np.isnan(value):
                continue
            solo = mx.quantized_matmul(x[i : i + 1], weights, scales, biases, group_size=64, bits=4)
            np.testing.assert_array_equal(output_bits(mx, result[i : i + 1]), output_bits(mx, solo))


@pytest.mark.metal
def test_solo_qmv_falls_back_after_device_change(mx: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan prepared on Metal must still run native Q4 when the stream changes."""
    from mbi.backends.mlx_unpad import SoloQMM

    nn = import_module("mlx.nn")
    with mx.stream(mx.gpu):
        schedule = SoloQMM()
    with mx.stream(mx.cpu):
        layer = nn.Linear(256, 32, bias=False)
        layer.weight = mx.random.normal((32, 256), key=mx.random.key(1), dtype=mx.float16)
        projection = nn.QuantizedLinear.from_linear(layer, group_size=64, bits=4)
        x = mx.random.normal((3, 1, 256), key=mx.random.key(2), dtype=mx.float16)
        solo = mx.concatenate([projection(x[i : i + 1]) for i in range(len(x))])
        np.testing.assert_array_equal(
            output_bits(mx, schedule(projection, x)), output_bits(mx, solo)
        )
    with mx.stream(mx.gpu):
        monkeypatch.setattr(mx, "__version__", "unverified")
        solo = mx.concatenate([projection(x[i : i + 1]) for i in range(len(x))])
        np.testing.assert_array_equal(
            output_bits(mx, schedule(projection, x)), output_bits(mx, solo)
        )


@pytest.mark.metal
@pytest.mark.parametrize(("k", "group"), [(192, 32), (896, 128), (1088, 64)])
def test_solo_qmv_complete_tiles_match_native_during_cancellation(
    mx: Any, k: int, group: int
) -> None:
    """Exercise two full request tiles and the short final K stripe with nonuniform exponents."""
    from mbi.kernels import _solo_tile

    rows, n = 32, k + 32
    assert _solo_tile.supports_tile(rows, k, n)
    rng = np.random.default_rng(430)
    shape = (rows, 1, 2 * k)
    values = np.ldexp(rng.normal(size=shape), rng.integers(-26, 5, size=shape))
    with mx.stream(mx.gpu):
        x = mx.array(values, dtype=mx.float16)[:, :, ::2]
        weight = mx.array(rng.normal(scale=0.001, size=(n, k)), dtype=x.dtype)
        packed = mx.quantize(weight, group_size=group, bits=4)
        expected = mx.concatenate(
            [
                mx.quantized_matmul(x[i : i + 1], *packed, group_size=group, bits=4)
                for i in range(rows)
            ]
        )
        actual = solo_qmv(x, *packed, group_size=group)
        np.testing.assert_array_equal(output_bits(mx, actual), output_bits(mx, expected))


@pytest.mark.metal
def test_solo_qmv_vocabulary_readout(mx: Any) -> None:
    """Exercise the tied embedding path with many more outputs than inputs."""
    from mbi.backends.mlx_unpad import SoloQMM

    nn = import_module("mlx.nn")
    with mx.stream(mx.gpu):
        width, vocab = 256, 32768
        layer = nn.Embedding(vocab, width)
        layer.weight = mx.random.normal((vocab, width), key=mx.random.key(42), dtype=mx.float16)
        head = nn.QuantizedEmbedding.from_embedding(layer, group_size=64, bits=4)
        x = mx.random.normal((5, 1, width), key=mx.random.key(43), dtype=mx.float16)
        solo = mx.concatenate([head.as_linear(x[i : i + 1]) for i in range(len(x))])
        np.testing.assert_array_equal(output_bits(mx, SoloQMM()(head, x)), output_bits(mx, solo))


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize(("k", "n"), [(896, 32), (512, 36), (1024, 32)])
def test_solo_qmv_matches_native_rows(mx: Any, dtype: str, group: int, k: int, n: int) -> None:
    """Compare both lane widths against native decode with shared rank-two weights."""
    rng = np.random.default_rng(193)
    rows = 17
    shape = (rows, 1, 2 * k)
    values = np.ldexp(rng.normal(size=shape), rng.integers(-8, 5, size=shape))
    with mx.stream(mx.gpu):
        scalar = getattr(mx, dtype)
        weight = mx.array(rng.normal(size=(n, k)), dtype=scalar)
        packed = mx.quantize(weight, group_size=group, bits=4)
        inputs = mx.array(values, dtype=scalar)[:, :, ::2]
        native = [
            mx.quantized_matmul(
                inputs[i : i + 1], *packed, transpose=True, group_size=group, bits=4
            )
            for i in range(rows)
        ]
        solo = np.asarray(output_bits(mx, mx.concatenate(native, axis=0)))
        order = rng.permutation(rows)[:-1].astype(np.int32)
        for x, expected in (
            (inputs[:1], solo[:1]),
            (inputs, solo),
            (inputs[mx.array(order)], solo[order]),
        ):
            result = solo_qmv(x, *packed, group_size=group)
            assert result.dtype == scalar and result.shape == (x.shape[0], 1, n)
            np.testing.assert_array_equal(output_bits(mx, result), expected)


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
