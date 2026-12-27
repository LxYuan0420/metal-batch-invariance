"""Check coverage and row-independent boundaries for the two CPU reference schedules."""

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mbi.kernels.plan import kv_chunks, tile_spans

lengths = st.integers(min_value=1, max_value=2048)
widths = st.integers(min_value=1, max_value=513)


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
