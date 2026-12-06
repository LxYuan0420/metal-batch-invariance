import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mbi.kernels.plan import kv_chunks, tile_spans
from mbi.kernels.reference import (
    apply_row_tiles,
    fixed_split_decode,
    naive_decode,
    rmsnorm,
    sequential_matmul,
    softmax_last,
)


def test_every_tile_has_the_same_length() -> None:
    for rows in range(1, 40):
        spans = tile_spans(rows, 16)
        assert all(end - start == 16 for start, end in spans)
        assert spans[-1][1] >= rows
    with pytest.raises(ValueError):
        tile_spans(0, 16)


def test_kv_chunks_ignore_any_batch_dimension() -> None:
    assert kv_chunks(100, 512) == ((0, 100),)
    assert kv_chunks(512, 512) == ((0, 512),)
    assert kv_chunks(513, 512) == ((0, 512), (512, 513))
    with pytest.raises(ValueError):
        kv_chunks(4, 0)


@settings(max_examples=20, derandomize=True)
@given(
    rows=st.integers(min_value=1, max_value=5),
    k=st.integers(min_value=1, max_value=4),
    n=st.integers(min_value=1, max_value=4),
)
def test_sequential_matmul_row_matches_the_row_alone(rows: int, k: int, n: int) -> None:
    rng = np.random.default_rng(rows * 100 + k * 10 + n)
    x = rng.standard_normal((rows, k))
    weight = rng.standard_normal((k, n))
    full = sequential_matmul(x, weight)
    for index in range(rows):
        solo = sequential_matmul(x[index : index + 1], weight)
        assert full[index : index + 1] == pytest.approx(solo)


@settings(max_examples=15, derandomize=True)
@given(rows=st.integers(min_value=1, max_value=9), k=st.integers(min_value=1, max_value=4))
def test_fixed_tiles_do_not_change_a_row_separable_product(rows: int, k: int) -> None:
    rng = np.random.default_rng(rows * 17 + k)
    x = rng.standard_normal((rows, k))
    weight = rng.standard_normal((k, 3))

    def op(block: np.ndarray) -> np.ndarray:
        return sequential_matmul(block, weight)

    tiled = apply_row_tiles(x, 4, op)
    direct = sequential_matmul(x, weight)
    assert tiled == pytest.approx(direct)
    solo = apply_row_tiles(x[:1], 4, op)
    assert tiled[:1] == pytest.approx(solo)


def test_reductions_and_attention_match_the_single_row() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 5))
    weight = rng.standard_normal((5,))
    norms = rmsnorm(x, weight)
    assert norms[1:2] == pytest.approx(rmsnorm(x[1:2], weight))
    probs = softmax_last(x)
    assert probs[0:1] == pytest.approx(softmax_last(x[0:1]))
    q = rng.standard_normal((2, 2, 4))
    k = rng.standard_normal((2, 2, 20, 4))
    v = rng.standard_normal((2, 2, 20, 4))
    naive = naive_decode(q, k, v)
    split = fixed_split_decode(q, k, v, split=8)
    assert split == pytest.approx(naive, abs=1e-8)
    solo = fixed_split_decode(q[:1], k[:1], v[:1], split=8)
    assert split[:1] == pytest.approx(solo)
