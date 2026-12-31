"""Check coverage and row-independent boundaries of the kernel schedules."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from mbi.kernels import metal_ops, quantized
from mbi.kernels.plan import kv_chunks, tile_spans

lengths = st.integers(min_value=1, max_value=2048)
widths = st.integers(min_value=1, max_value=513)


@pytest.mark.parametrize("tile_rows", [16, 32])
def test_padded_matmul_uses_one_native_shape(
    tile_rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks: list[np.ndarray] = []

    def matmul(block: np.ndarray, right: np.ndarray) -> np.ndarray:
        assert block.flags.c_contiguous and right.T.flags.c_contiguous
        blocks.append(block)
        return block @ right

    api = SimpleNamespace(
        float16=np.float16,
        bfloat16=object(),
        contiguous=np.ascontiguousarray,
        matmul=matmul,
        pad=np.pad,
        concatenate=np.concatenate,
    )
    monkeypatch.setattr(metal_ops, "import_module", lambda _: api)
    inputs = np.arange(33 * 6, dtype=np.float16).reshape(33, 6)[:, ::2]
    weight = np.eye(3, dtype=np.float16)
    result = metal_ops.padded_matmul(inputs, weight, tile_rows=tile_rows)
    np.testing.assert_array_equal(result, inputs)
    assert [block.shape for block in blocks] == [(tile_rows, 3)] * (32 // tile_rows + 1)
    assert not blocks[-1][1:].any()


@given(rows=lengths, groups=st.integers(1, 128), n=widths)
def test_split_k_batch_size_only_changes_grid_height(rows: int, groups: int, n: int) -> None:
    """Inspect both real dispatch paths at the Metal boundary, without allocating a GPU buffer."""
    k = groups * 32
    api = SimpleNamespace(float16=np.float16, bfloat16=object(), uint32=np.uint32)

    def launch(**kwargs: Any) -> list[dict[str, Any]]:
        kwargs.pop("inputs")
        return [kwargs]

    with pytest.MonkeyPatch.context() as patch:
        for module in (metal_ops, quantized):
            patch.setattr(module, "import_module", lambda _: api)
        patch.setattr(metal_ops, "_kernel", lambda lanes, affine: launch)
        weight = np.broadcast_to(np.float16(0), (k, n))
        packed = np.broadcast_to(np.uint32(0), (n, k // 8))
        scales = np.broadcast_to(np.float16(1), (n, groups))
        for count in (1, rows):
            x = np.broadcast_to(np.float16(0), (count, k))
            dense = metal_ops.split_k_matmul(x, weight)
            affine = quantized.invariant_qmm(
                x, packed, scales, scales, bits=4, group_size=32, strategy="split_k"
            )
            for plan in (dense, affine):
                assert plan["grid"] == (n * 32, count, 1)
                assert plan["threadgroup"] == (32, 1, 1)
                template = dict(plan["template"])
                assert (template["K"], template["N"], template["LANES"]) == (k, n, 32)


@given(rows=lengths, width=widths)
def test_property_tiles_cover_each_row_once_and_pad_only_the_tail(rows: int, width: int) -> None:
    spans = tile_spans(rows, width)
    assert all(end - start == width for start, end in spans)
    covered = [index for start, end in spans for index in range(start, end)]
    assert covered == list(range(spans[-1][1]))
    assert rows <= len(covered) < rows + width


@given(rows=lengths, extra=lengths, width=widths)
def test_property_adding_rows_preserves_existing_tile_boundaries(
    rows: int, extra: int, width: int
) -> None:
    original = tile_spans(rows, width)
    assert tile_spans(rows + extra, width)[: len(original)] == original


@given(tokens=lengths, width=widths)
def test_property_kv_chunks_cover_only_valid_tokens(tokens: int, width: int) -> None:
    chunks = kv_chunks(tokens, width)
    covered = [index for start, end in chunks for index in range(start, end)]
    assert covered == list(range(tokens))
    assert all(end - start == width for start, end in chunks[:-1])
    start, end = chunks[-1]
    assert 0 < end - start <= width


@given(tokens=lengths, extra=lengths, width=widths)
def test_property_longer_sequences_preserve_the_shorter_rows_kv_boundaries(
    tokens: int, extra: int, width: int
) -> None:
    longer = kv_chunks(tokens + extra, width)
    clipped = tuple((start, min(end, tokens)) for start, end in longer if start < tokens)
    assert clipped == kv_chunks(tokens, width)


@pytest.mark.parametrize("plan", [tile_spans, kv_chunks])
@pytest.mark.parametrize("length,width", [(0, 1), (1, 0), (-1, 16), (16, -1)])
def test_schedules_require_positive_lengths(
    plan: Callable[[int, int], tuple[tuple[int, int], ...]], length: int, width: int
) -> None:
    with pytest.raises(ValueError, match=">= 1"):
        plan(length, width)
