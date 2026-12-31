"""Compare fixed reduction schedules with compact suffixes and dense attention."""

from importlib import import_module, util
from typing import Any

import pytest
from examples.attention_variants import fixed_mla_plan, measure, open_metal
from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.metal_probe import metal_status
from mbi.microbench.paged_native import NativeDecodeUnavailable

pytestmark = pytest.mark.metal


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return import_module("mlx.core")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(("block", "window"), [(16, 1), (32, 256), (16, 513)])
def test_sliding_window_matches_compact_visible_suffix(
    mx: Any, dtype: str, block: int, window: int
) -> None:
    # The window starts three tokens into a page. Earlier pages may be evicted.
    dim = 64
    length = block + 3 + window
    pages = -(-length // block)
    precision = getattr(mx, dtype)
    query = mx.random.normal((1, 4, dim), key=mx.random.key(259)).astype(precision)
    tables = mx.arange(pages, dtype=mx.int32)[None, :]
    tables[0, 0] = -1
    scale = dim**-0.5

    def caches(seed: int) -> tuple[Any, Any]:
        live = mx.random.normal((window, 2, dim), key=mx.random.key(seed)).astype(precision)
        pool = mx.full((pages * block, 2, dim), float("nan"), dtype=precision)
        packed = mx.full(pool.shape, float("nan"), dtype=precision)
        pool[length - window : length] = live
        packed[:window] = live
        shape = (pages, block, 2, dim)
        return pool.reshape(shape), packed.reshape(shape)

    k, live_k = caches(260)
    v, live_v = caches(261)
    expected = fixed_paged_decode(
        query,
        live_k,
        live_v,
        mx.arange(pages, dtype=mx.int32)[None],
        mx.array([window]),
        max_context_len=window,
        scale=scale,
    )
    actual = fixed_paged_decode(
        query,
        k,
        v,
        tables,
        mx.array([length]),
        max_context_len=length,
        scale=scale,
        sliding_window=window,
    )
    assert mx.all(mx.isfinite(actual)).item()
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()

    def dense(cache: Any) -> Any:
        suffix = cache.reshape(-1, 2, dim)[length - window : length]
        return suffix.transpose(1, 0, 2)[None].astype(mx.float32)

    reference = mx.fast.scaled_dot_product_attention(
        query[:, :, None].astype(mx.float32), dense(k), dense(v), scale=scale
    ).squeeze(2)
    assert mx.max(mx.abs(actual.astype(mx.float32) - reference)).item() <= mx.finfo(precision).eps


@pytest.fixture(scope="module")
def metal(mx: Any) -> Any:
    if util.find_spec("vllm_metal") is None:
        pytest.skip("requires the vLLM-Metal MLA and GDN operators")
    try:
        return open_metal()
    except NativeDecodeUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_split_mla_matches_dense_attention(mx: Any, metal: Any, dtype: str) -> None:
    lengths = [63, 64]
    heads = 16

    def sample(shape: tuple[int, ...], seed: int) -> Any:
        return mx.random.normal(shape, key=mx.random.key(seed)).astype(getattr(mx, dtype))

    cache = sample((4, 32, 576), 254)
    qn, qp = sample((2, heads, 512), 255), sample((2, heads, 64), 256)
    tables = mx.array([[0, 1], [2, 3]])
    plan = fixed_mla_plan(metal.get_ops(), lengths, heads)
    assert plan.scratch_slots == 4
    scale = 0.125
    out = metal.metal_mla_paged_attention(qn, qp, cache, tables, plan, scale=scale)
    for row, length in enumerate(lengths):
        kv = cache.reshape(2, 64, 576)[row, :length].astype(mx.float32)
        q = mx.concatenate([qn[row], qp[row]], axis=-1).astype(mx.float32)
        weights = mx.softmax((q @ kv.T) * scale, axis=-1)
        expected = weights @ kv[:, :512]
        error = mx.sqrt(mx.mean(mx.square(out[row].astype(mx.float32) - expected)))
        assert error.item() < mx.finfo(out.dtype).eps


def test_native_state_and_fixed_attention_match_solo(metal: Any) -> None:
    results = measure()
    assert {row["operator"] for row in results} == {
        "full",
        "sliding",
        "mla",
        "conv",
        "conv_state",
        "recurrent",
        "recurrent_state",
    }
    for row in results:
        assert row.get("fixed", row["native"]) == 0, row
