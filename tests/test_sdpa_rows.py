"""Exercise row pairing and mask boundaries without a Metal device."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi.microbench import sdpa_study


def test_each_query_key_and_value_row_is_compared_to_its_own_solo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    singles: list[int] = []
    engine = SimpleNamespace(
        arange=np.arange,
        eval=lambda _: None,
        float16=np.dtype(np.float16),
        bfloat16=object(),
        float32=np.dtype(np.float32),
        uint16=np.uint16,
        uint32=np.uint32,
    )

    def observations(
        mx: Any, q: np.ndarray, k: np.ndarray, v: np.ndarray, *, mask: np.ndarray
    ) -> np.ndarray:
        np.testing.assert_array_equal(mask.reshape(-1), [False, True, True])
        out = q + k[:, :, -1:, :] + v[:, :, -1:, :]
        out[..., 0] = 0.0
        if len(q) == 1:
            singles.append(int(q[0, 0, 0, 0]))
        else:
            out[-1, 0, 0, 0] = -0.0
        return out

    monkeypatch.setattr(sdpa_study, "_sdpa", observations)
    q = np.arange(4, dtype=np.float16).reshape(4, 1, 1, 1)
    q = np.broadcast_to(q, (4, 2, 1, 4))
    k = np.arange(4 * 3 * 4, dtype=np.float16).reshape(4, 1, 3, 4)
    v = k[::-1] / np.float16(2)
    cases = sdpa_study._measure_mode_mask(
        engine, q, k, v, mode="decode", mask="sliding", batch_sizes=(1, 2, 4), window_size=2
    )
    assert singles == [0, 0, 1, 2, 3]
    assert [case["row_mismatches"] for case in cases] == [[0], [0, 1], [0, 0, 0, 1]]
    assert all(case["words_per_row"] == 8 and case["gqa"] == 2 for case in cases)


def test_seeded_fixture_keeps_decode_on_the_last_prefill_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batches: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def normal(shape: tuple[int, ...], *, dtype: Any, key: int) -> np.ndarray:
        return np.random.default_rng(key).normal(size=shape).astype(dtype)

    def capture(
        mx: Any,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        *,
        mode: str,
        mask: str,
        batch_sizes: tuple[int, ...],
        window_size: int,
    ) -> list[sdpa_study.SdpaCase]:
        batches[mode, mask] = (q, k, v)
        return []

    engine = SimpleNamespace(
        eval=lambda *arrays: None,
        float16=np.float16,
        random=SimpleNamespace(
            key=int,
            split=lambda key, n: np.random.default_rng(key).integers(1 << 31, size=n),
            normal=normal,
        ),
    )
    monkeypatch.setattr(sdpa_study, "_measure_mode_mask", capture)
    originals = None
    for _ in range(2):
        sdpa_study._measure_shape(
            engine, length=8, head_dim=4, gqa=4, batch_sizes=(1, 2), window_size=3
        )
        q, k, v = batches["prefill", "causal"]
        assert q.shape == (2, 4, 8, 4) and k.shape == v.shape == (2, 1, 8, 4)
        assert not np.array_equal(k, v) and not np.array_equal(q[:, :1], k)
        for mask in ("causal", "sliding"):
            decode = batches["decode", mask]
            np.testing.assert_array_equal(decode[0], q[:, :, -1:, :])
            for mode in ("decode", "prefill"):
                inputs = batches[mode, mask]
                np.testing.assert_array_equal(inputs[1], k)
                np.testing.assert_array_equal(inputs[2], v)
        if originals is not None:
            for original, current in zip(originals, (q, k, v), strict=True):
                np.testing.assert_array_equal(original, current)
        originals = (q, k, v)


def test_full_study_requests_every_required_shape_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the public sweep plan without allocating the full native workloads."""
    shapes: list[tuple[int, int, int]] = []

    def record(
        mx: Any,
        *,
        length: int,
        head_dim: int,
        gqa: int,
        batch_sizes: tuple[int, ...],
        window_size: int,
    ) -> list[sdpa_study.SdpaCase]:
        assert batch_sizes == (1, 2, 4, 8, 16, 32) and window_size == 128
        shapes.append((length, head_dim, gqa))
        return []

    engine = SimpleNamespace(
        stream=lambda _: nullcontext(),
        gpu=object(),
        device_info=lambda _: {"device_name": "test device"},
    )
    monkeypatch.setitem(sys.modules, "mlx.core", engine)
    monkeypatch.setattr(sdpa_study, "metal_status", lambda: (True, "test device"))
    monkeypatch.setattr(sdpa_study, "_measure_shape", record)
    metadata = sdpa_study.measure(quick=False)
    assert sorted(shapes) == list(product((1, 16, 128, 512, 513, 2048), (64, 128), (1, 4, 8)))
    assert metadata["runtime"]["device_name"] == "test device"
    assert metadata["dtype"] == "float16" and metadata["kv_heads"] == 1
