"""Verify compressed page selection on CPU and fused cache writes on Apple Silicon."""

from importlib import import_module, util
from typing import Any

import pytest
from examples.turboquant import _write, measure
from mbi.kernels.turboquant import compact_slots, fixed_turboquant_decode
from mbi.metal_probe import metal_status


def test_compact_slots_respects_mapping_and_ignores_unused_pages() -> None:
    slots, tables = compact_slots([[3, 0], [1, -1]], [17, 16], pages=4, block=16)
    assert slots == [*range(48, 64), *([0] * 16), *range(16, 32)]
    assert tables == [[0, 1], [2, -1]]
    for invalid in (-1, 4):
        with pytest.raises(ValueError, match="invalid live"):
            compact_slots([[invalid]], [1], pages=4, block=16)
    with pytest.raises(ValueError, match="missing live"):
        compact_slots([[0]], [17], pages=1, block=16)


def _require_turboquant() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    if util.find_spec("vllm_metal") is None:
        pytest.skip("requires vLLM-Metal with TurboQuant")
    if util.find_spec("vllm_metal.attention.caches.turboquant_materialize") is None:
        pytest.skip("requires the native TurboQuant page materializer")


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_quantized_cache_neighbors(dtype: str) -> None:
    _require_turboquant()
    mx = import_module("mlx.core")
    epsilon = mx.finfo(getattr(mx, dtype)).eps
    tq = import_module("vllm_metal.attention.caches.turboquant")
    for mode in tq.QUANT_PARAMS:
        for value in tq.V_QUANT_PARAMS.values():
            row = measure(dtype, mode, value["bits"])
            # Unit-normal inputs. Quantization error is common to both decoders.
            assert row["fixed_vs_native_rmse"] <= epsilon, row
            for name in ("control", "first", "last"):
                assert row[name]["fixed"] == 0, (name, row)
    # A second partition in the fixed decoder must not change the shorter row.
    row = measure(dtype, "q5_0", 5, target=512)
    assert row["first"]["fixed"] == row["last"]["fixed"] == 0


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(("block", "dim"), [(16, 128), (32, 64)])
def test_remapped_pages_match_full_cache_unpack(dtype: str, block: int, dim: int) -> None:
    _require_turboquant()
    mx = import_module("mlx.core")
    tq = import_module("vllm_metal.attention.caches.turboquant")
    ops = import_module("vllm_metal.metal").get_ops()
    precision = getattr(mx, dtype)
    shape = (4 * block, 2, dim)
    key = mx.random.normal(shape, key=mx.random.key(123)).astype(precision)
    value = mx.random.normal(shape, key=mx.random.key(124)).astype(precision)
    query = mx.random.normal((2, 16, dim), key=mx.random.key(125)).astype(precision)
    cache = _write(mx, ops, tq, key, value, "q5_0", 5, block=block)
    k, v = tq.turbo_quant_decode(
        (cache.keys, cache.key_scales, cache.key_zeros),
        (cache.values, cache.value_scales),
        output_dtype=precision,
        key_quant_type="q5_0",
        value_bits=5,
    )

    def gather(pool: Any) -> Any:
        live = mx.stack([mx.concatenate([pool[3], pool[page, :1]]) for page in (0, 2)])
        return live.transpose(0, 2, 1, 3).astype(mx.float32)

    scale = dim**-0.5
    tables = [[3, 0], [3, 2]]
    lengths = [block + 1, block + 1]
    expected = mx.fast.scaled_dot_product_attention(
        query[:, :, None].astype(mx.float32), gather(k), gather(v), scale=scale
    ).squeeze(2)
    actual = fixed_turboquant_decode(cache, "q5_0", 5, query, tables, lengths, scale=scale)
    # Compare to FP32 within one unit of output precision. Batch comparisons are exact.
    assert mx.max(mx.abs(actual - expected)).item() <= mx.finfo(precision).eps
    with pytest.raises(ValueError, match="cache layout"):
        fixed_turboquant_decode(cache, "q5_0", 3, query, tables, lengths, scale=scale)
