"""Validate host geometry and the two-stage paged decode launch without a device."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi.kernels import paged_decode


def _inputs() -> dict[str, Any]:
    cache = np.zeros((33, 16, 2, 64), dtype=np.float16)
    return dict(
        query=np.zeros((3, 14, 64), dtype=np.float16),
        key=cache,
        value=cache,
        block_tables=np.zeros((3, 33), dtype=np.int32),
        context_lens=np.array([1, 512, 513], dtype=np.int32),
        max_context_len=513,
        scale=0.125,
    )


@pytest.fixture
def cpu_types(monkeypatch: pytest.MonkeyPatch) -> None:
    types = SimpleNamespace(
        float16=np.float16, bfloat16=object(), float32=np.float32, int32=np.int32
    )
    monkeypatch.setattr(paged_decode, "import_module", lambda _: types)


@pytest.mark.usefixtures("cpu_types")
def test_invalid_decode_inputs_rejected_before_dispatch() -> None:
    inputs = _inputs()
    query = inputs["query"]
    key = inputs["key"]
    tables = inputs["block_tables"]
    lengths = inputs["context_lens"]
    cases: list[tuple[dict[str, Any], str]] = [
        ({"query": query[0]}, "matching 4D"),
        ({"value": key[:-1]}, "matching 4D"),
        ({"query": query[:, :-1]}, "divisible"),
        ({"query": query[:0]}, "positive dimensions"),
        ({"query": query[:, :, :-1]}, "head dimensions"),
        ({"key": key[:, :8], "value": key[:, :8]}, "blocks"),
        ({"block_tables": tables[0]}, "per request"),
        ({"context_lens": lengths[:, None]}, "per request"),
        ({"max_context_len": 0}, "maximum context"),
        ({"max_context_len": 512.5}, "maximum context"),
        ({"sliding_window": 0}, "positive integer sliding window"),
        ({"sliding_window": 2.5}, "positive integer sliding window"),
        ({"block_tables": tables[:, :-1]}, "maximum context"),
        ({"scale": float("inf")}, "scale"),
        ({"scale": float("nan")}, "scale"),
        ({"scale": 0.0}, "scale"),
        ({"query": query.astype(np.float32)}, "dtype"),
        ({"key": key.astype(np.float32)}, "dtype"),
        ({"value": key.astype(np.float32)}, "dtype"),
        ({"block_tables": tables.astype(np.int64)}, "int32"),
        ({"context_lens": lengths.astype(np.float32)}, "int32"),
    ]
    for change, reason in cases:
        with pytest.raises(ValueError, match=reason):
            paged_decode.fixed_paged_decode(**(inputs | change))


@pytest.mark.usefixtures("cpu_types")
@pytest.mark.parametrize(
    ("bound", "window", "parts"), [(512, None, 1), (513, None, 2), (513, 512, 1)]
)
def test_partial_storage_and_merge_geometry(
    monkeypatch: pytest.MonkeyPatch, bound: int, window: int | None, parts: int
) -> None:
    inputs = _inputs()
    inputs["max_context_len"] = bound
    inputs["context_lens"][-1] = bound
    launches = []

    def dispatch(**kwargs: Any) -> list[np.ndarray]:
        launches.append(kwargs)
        return [np.empty(kwargs["output_shapes"][0], dtype=kwargs["output_dtypes"][0])]

    monkeypatch.setattr(paged_decode, "_kernels", lambda: (dispatch, dispatch))
    output = paged_decode.fixed_paged_decode(**inputs, sliding_window=window)
    produce, merge = launches
    partials, lengths, limit, visible = merge["inputs"]
    assert visible == produce["inputs"][-1] == (window or bound)
    assert lengths is inputs["context_lens"] and limit == bound
    assert partials.shape == (3, 14, parts, 64 + 2) and partials.dtype == np.float32
    threads = produce["threadgroup"][0]
    assert produce["grid"] == (14 * threads, parts, 3)
    assert merge["grid"] == (64, 14, 3)
    assert output.shape == inputs["query"].shape and output.dtype == np.float16
