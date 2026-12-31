# SPDX-License-Identifier: MIT
# Provenance: Project adapter for vLLM-Metal's TurboQuant page materializer.

"""Fixed-split attention over the live slots of a compressed page pool."""

from __future__ import annotations

from importlib import import_module
from typing import Any, NamedTuple

from mbi.kernels.paged_decode import fixed_paged_decode


class TurboQuantCache(NamedTuple):
    """Fresh outputs of one fused write, in the order returned by tq_encode."""

    keys: Any
    values: Any
    key_scales: Any
    value_scales: Any
    key_zeros: Any


def compact_slots(
    tables: list[list[int]], lengths: list[int], pages: int, block: int
) -> tuple[list[int], list[list[int]]]:
    """Gather live slots only. Pad the last block by repeating its last live slot."""
    slots = []
    compact = []
    width = -(-max(lengths) // block)
    for row, length in zip(tables, lengths, strict=True):
        blocks = -(-length // block)
        if length <= 0 or len(row) < blocks:
            raise ValueError("missing live cache blocks")
        first = len(slots) // block
        for start in range(0, length, block):
            page = row[start // block]
            if not 0 <= page < pages:
                raise ValueError("invalid live cache page")
            offset = page * block
            count = min(length - start, block)
            slots.extend(range(offset, offset + count))
            slots.extend([slots[-1]] * (block - count))
        compact.append([*range(first, first + blocks), *[-1] * (width - blocks)])
    return slots, compact


def fixed_turboquant_decode(
    cache: TurboQuantCache,
    mode: str,
    bits: int,
    query: Any,
    tables: list[list[int]],
    lengths: list[int],
    *,
    scale: float,
) -> Any:
    """Decode one query per request with host block tables and visible lengths.

    Use the handles returned by tq_encode, its key mode and value bit width.
    Temporary K and V storage scales with the live blocks across requests.
    """
    mx = import_module("mlx.core")
    tq = import_module("vllm_metal.attention.caches.turboquant")
    materialize = import_module("vllm_metal.attention.caches.turboquant_materialize")
    pages, block, heads, _ = cache.keys.shape
    dim = query.shape[-1]
    params = tq.QUANT_PARAMS[mode]
    if block not in (16, 32) or dim not in (64, 128) or not lengths:
        raise ValueError("expected nonempty decode with blocks 16/32 and heads 64/128")
    # The native gather indexes all five handles using the same logical coordinates.
    widths = (
        tq.packed_dim(dim, params["bits"]),
        tq.packed_dim(dim, bits),
        *([dim // params["block_size"]] * 3),
    )
    dtypes = (params["dtype"], mx.uint8, mx.float16, mx.float16, mx.float16)
    for data, width, dtype in zip(cache, widths, dtypes, strict=True):
        if data.shape != (pages, block, heads, width) or data.dtype != dtype:
            raise ValueError("cache layout does not match TurboQuant format and head dimension")
    slots, compact = compact_slots(tables, lengths, pages, block)
    index = mx.array(slots, dtype=mx.int32)
    k, v = materialize.materialize_turboquant_pages(
        cache.keys,
        cache.values,
        cache.key_scales,
        cache.key_zeros,
        cache.value_scales,
        index // block,
        index % block,
        tq.get_v_centroids(bits),
        head_dim=dim,
        key_quant_type=mode,
        value_bits=bits,
        output_dtype=query.dtype,
    )
    layout = (-1, block, heads, dim)
    return fixed_paged_decode(
        query,
        k.reshape(layout),
        v.reshape(layout),
        mx.array(compact),
        mx.array(lengths),
        max_context_len=max(lengths),
        scale=scale,
    )
