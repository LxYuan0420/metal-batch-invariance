"""Check paged decode on the same logical rows under different physical batch layouts."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits
from mbi.microbench.paged_decode import SEED, Geometry, make_inputs
from mbi.microbench.paged_native import NativeDecodeUnavailable, open_native_decode
from mbi.microbench.runtime import collect_runtime

from kernel_harness import (
    assert_close_to_oracle,
    assert_row_invariant,
    paged_decode_oracle,
    stock_must_fail,
)

pytestmark = pytest.mark.metal
_LENGTHS = np.array([511, 512, 513, 1024], dtype=np.int32)
_STOCK_BATCH, _STOCK_LENGTH, _STOCK_BLOCK = 32, 513, 16
_STOCK_BINARY = "8766e8b02e0745c1157297f93a8cb432b3666bf8a501a0cf285d9b83bb45027b"


@pytest.fixture(scope="module")
def mx() -> Iterator[Any]:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    core = importlib.import_module("mlx.core")
    with core.stream(core.gpu):
        yield core


def _decode(
    mx: Any,
    query: Any,
    key: Any,
    value: Any,
    tables: np.ndarray,
    lengths: np.ndarray,
    *,
    bound: int,
    scale: float,
    canonical_tree: bool = False,
) -> Any:
    """Give each call a compact table whose row stride matches its declared upper bound."""
    block = key.shape[1]
    width = (bound + block - 1) // block
    if width > tables.shape[1]:
        tables = np.pad(tables, ((0, 0), (0, width - tables.shape[1])), mode="edge")
    output = fixed_paged_decode(
        query,
        key,
        value,
        mx.array(np.ascontiguousarray(tables[:, :width])),
        mx.array(lengths),
        max_context_len=bound,
        scale=scale,
        canonical_tree=canonical_tree,
    )
    assert output.shape == query.shape and output.dtype == key.dtype
    return output


def test_verification_rows_share_pages_but_keep_causal_lengths(mx: Any) -> None:
    """Successive accepted tokens cross the 512-token reduction boundary."""
    lengths = _LENGTHS[:3]
    dim, block = 128, 16
    query, key, value, tables = make_inputs(
        len(lengths), int(lengths[-1]), block, Geometry(4, 2, dim), SEED
    )
    tables[:] = tables[0]
    queries, keys, values = (mx.array(x, dtype=mx.bfloat16) for x in (query, key, value))

    def words(rows: slice) -> np.ndarray:
        output = _decode(
            mx,
            queries[rows],
            keys,
            values,
            tables[rows],
            lengths[rows],
            bound=int(lengths[rows][-1]),
            scale=dim**-0.5,
        )
        return np.asarray(output_bits(mx, output))

    solo = np.concatenate([words(slice(i, i + 1)) for i in range(len(lengths))])
    np.testing.assert_array_equal(words(slice(None)), solo)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_decode_reads_interleaved_cache_views(mx: Any, dtype: str) -> None:
    block, dim = 16, 128
    scalar = getattr(mx, dtype)
    query, key, value, tables = make_inputs(2, 528, block, Geometry(4, 2, dim), SEED)
    lengths = mx.array([511, 513], dtype=mx.int32)
    # The engine splits a shared [pages, block, heads, 2 * dim] pool into K and V.
    pool = np.concatenate((key, value), axis=-1)
    transposed = mx.array(pool.transpose(0, 2, 1, 3).copy(), dtype=scalar).transpose(0, 2, 1, 3)
    queries = mx.array(np.repeat(query, 2, axis=-1), dtype=scalar)[:, :, ::2]
    page_ids = mx.array(np.repeat(tables, 2, axis=1))[:, ::2]
    lens = mx.repeat(lengths, 2)[::2]

    def decode(q: Any, k: Any, v: Any, ids: Any, sizes: Any) -> np.ndarray:
        result = fixed_paged_decode(q, k, v, ids, sizes, max_context_len=513, scale=dim**-0.5)
        return np.asarray(output_bits(mx, result))

    reference = decode(
        mx.array(query, dtype=scalar),
        mx.array(key, dtype=scalar),
        mx.array(value, dtype=scalar),
        mx.array(tables),
        lengths,
    )
    for cache in (mx.array(pool, dtype=scalar), transposed):
        actual = decode(queries, cache[..., :dim], cache[..., dim:], page_ids, lens)
        np.testing.assert_array_equal(actual, reference)


def test_canonical_qk_tree_preserves_the_unit_on_every_lane(mx: Any) -> None:
    """A left fold loses 1 in 2**24 + 1 - 2**24 and gives each key equal weight."""
    query = np.zeros((1, 1, 64), dtype=np.float16)
    key = np.zeros((1, 16, 1, 64), dtype=np.float16)
    value = np.zeros_like(key)
    query[0, 0, :3] = [4096, 1, -4096]
    key[0, 0, 0, :3] = [4096, 1, 4096]
    value[0, 0] = 1
    scale = query.shape[-1] ** -0.5
    result = _decode(
        mx,
        mx.array(query),
        mx.array(key),
        mx.array(value),
        np.array([[0]], dtype=np.int32),
        np.array([2], dtype=np.int32),
        bound=2,
        scale=scale,
        canonical_tree=True,
    )
    # The descending tree combines lanes 0 and 2 before adding lane 1.
    expected = np.full_like(query, 1 / (1 + np.exp(-scale)))
    np.testing.assert_array_equal(output_bits(mx, result), expected.view(np.uint16))


@pytest.mark.parametrize("canonical_tree", [False, True])
@pytest.mark.parametrize(("dtype", "block", "dim"), [("float16", 16, 64), ("bfloat16", 32, 128)])
def test_fixed_words_across_all_batches_and_mixed_lengths(
    mx: Any, dtype: str, block: int, dim: int, canonical_tree: bool
) -> None:
    query, key, value, tables = make_inputs(
        len(_LENGTHS), int(max(_LENGTHS)), block, Geometry(4, 2, dim), SEED
    )
    scalar = getattr(mx, dtype)
    keys, values = mx.array(key, dtype=scalar), mx.array(value, dtype=scalar)

    def words(rows: np.ndarray, bound: int) -> np.ndarray:
        result = _decode(
            mx,
            mx.array(query[rows], dtype=scalar),
            keys,
            values,
            tables[rows],
            _LENGTHS[rows],
            bound=bound,
            scale=dim**-0.5,
            canonical_tree=canonical_tree,
        )
        return np.asarray(output_bits(mx, result))

    solo = np.concatenate(
        [words(np.array([row]), int(length)) for row, length in enumerate(_LENGTHS)]
    )
    for batch in range(1, 65):
        # Move the 513-token probe among first, middle and last slots in successive batches.
        rows = np.resize([0, 1, 3], batch)
        slot = (0, batch // 2, batch - 1)[batch % 3]
        rows[slot] = 2
        # A loose upper bound introduces an additional empty 512-token partition.
        bound = int(_LENGTHS[rows].max()) if batch % 2 == 0 else 1536
        np.testing.assert_array_equal(words(rows, bound), solo[rows], err_msg=f"B={batch}, {slot=}")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(("block", "dim"), [(16, 128), (32, 64)])
@pytest.mark.parametrize("canonical_tree", [False, True])
def test_paged_gqa_matches_dense_float64_oracle(
    mx: Any, dtype: str, block: int, dim: int, canonical_tree: bool
) -> None:
    lengths = np.array([1, 513, 1023], dtype=np.int32)
    scale = 0.25
    query, key, value, tables = make_inputs(
        len(lengths), 1024 + block, block, Geometry(6, 2, dim), SEED
    )
    query *= 0.125
    # Opposite signs put the dominant logit in different chunks. Small queries give both weight.
    query[:, :, 0] = [1, -1, 1 / 128, 1, -1, 1 / 128]
    for row, length in enumerate(lengths):
        tokens = np.arange(tables.shape[1] * block)
        pages, offsets = tables[row, tokens // block], tokens % block
        first_chunk = tokens < 512
        key[pages, offsets, :, 0] = np.where(first_chunk, 512, -512)[:, None] * np.array([1, -1])
        value[pages, offsets] += np.where(first_chunk, -1, 2)[:, None, None]
        inactive = tokens >= length
        for cache in (key, value):
            cache[pages[inactive], offsets[inactive]] = np.nan

    scalar = getattr(mx, dtype)
    q, k, v = (mx.array(array, dtype=scalar) for array in (query, key, value))
    result = _decode(
        mx,
        q,
        k,
        v,
        tables,
        lengths,
        bound=1024 + block,
        scale=scale,
        canonical_tree=canonical_tree,
    )
    query, key, value = (np.asarray(array.astype(mx.float32)) for array in (q, k, v))
    expected = np.stack(
        [
            paged_decode_oracle(query[row], key, value, tables[row], int(length), scale)
            for row, length in enumerate(lengths)
        ]
    )
    # Allow one rounding to the returned dtype and fp32 accumulation error near zero.
    assert_close_to_oracle(
        np.asarray(result.astype(mx.float32)),
        expected,
        rtol=0.0006 if dtype == "float16" else 0.0045,
        atol=0.00005,
    )


def test_invalid_live_pages_and_lengths_only_poison_the_affected_row(mx: Any) -> None:
    block, bound = 16, 32
    lengths = np.array([3, 3, 3, 0, bound + 1, block + 1], dtype=np.int32)
    query, key, value, tables = make_inputs(len(lengths), bound, block, Geometry(4, 2, 64), SEED)
    # The first row is valid even though its unused second table entry is a sentinel.
    # Only the last row reaches its missing page after reading a full valid page.
    tables[:, 1] = -1
    tables[1, 0] = -1
    tables[2, 0] = len(key)
    q, k, v = map(mx.array, (query, key, value))
    batch = _decode(mx, q, k, v, tables, lengths, bound=bound, scale=0.125)
    solo = _decode(mx, q[:1], k, v, tables[:1], lengths[:1], bound=3, scale=0.125)
    actual = np.asarray(batch)
    assert np.isfinite(actual[0]).all()
    np.testing.assert_array_equal(actual[:1].view(np.uint16), np.asarray(solo).view(np.uint16))
    assert np.isnan(actual[1:]).all()


@pytest.fixture(scope="module")
def stock_inputs(mx: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use the published #182 transition geometry, page layout and random streams."""
    return make_inputs(_STOCK_BATCH, _STOCK_LENGTH, _STOCK_BLOCK, Geometry(), SEED)


def test_fixed_on_stock_transition_fixture(
    mx: Any, stock_inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
) -> None:
    query, key, value, tables = stock_inputs
    keys, values = mx.array(key), mx.array(value)

    def project(rows: np.ndarray) -> np.ndarray:
        out = _decode(
            mx,
            mx.array(query[rows]),
            keys,
            values,
            tables[rows],
            np.full(len(rows), _STOCK_LENGTH, np.int32),
            bound=_STOCK_LENGTH,
            scale=query.shape[-1] ** -0.5,
        )
        return np.asarray(output_bits(mx, out))

    assert_row_invariant(project, np.arange, (_STOCK_BATCH,))


@stock_must_fail(reason="The measured native split/unsplit transition changes fp16 output words")
def test_stock_on_stock_transition_fixture(
    mx: Any, stock_inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
) -> None:
    runtime = collect_runtime(mx.device_info(mx.gpu))
    if (runtime.device_name, runtime.mlx_version, runtime.mlx_metal_version) != (
        "Apple M2 Max",
        "0.32.4",
        "0.32.4",
    ):
        pytest.skip("stock negative control requires the measured M2 Max and MLX 0.32.4")
    try:
        with open_native_decode() as native:
            if native.plugin_binary_sha256 != _STOCK_BINARY or native.detected_gpu_cores != 30:
                pytest.skip(
                    "stock negative control requires the measured native binary and 30 cores"
                )
            run = native.prepare(*stock_inputs, _STOCK_LENGTH)

            def project(rows: np.ndarray) -> np.ndarray:
                result, route = run(tuple(map(int, rows)))
                assert route.partitions == (2 if len(rows) == 1 else 1)
                return result.view(np.uint16)

            assert_row_invariant(project, np.arange, (_STOCK_BATCH,))
    except NativeDecodeUnavailable as exc:
        pytest.skip(str(exc))
