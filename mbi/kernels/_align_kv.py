# SPDX-License-Identifier: MIT
# Provenance: Project alignment of left-padded MLX-LM cache views for vector attention.

"""Move left padding to the end of each decode row without modifying the cache."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any

# MLX vector attention can switch to two passes at 1024 keys. A padded
# batch and the individual rows can then get different reduction schedules.
_TWO_PASS = 1024
_VECTOR_WIDTHS = (64, 96, 128, 256)
_MAX_GQA = 32
_ELEMENTS = 4  # Share the source position across adjacent channels in every supported width.
_THREADS = 128

_SOURCE = """
    const uint b = thread_position_in_grid.z;
    const uint h = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.x / (D / C);
    const uint i = (thread_position_in_grid.x % (D / C)) * C;
    const uint length = k_shape[2];
    const size_t head = size_t(b) * k_shape[1] + h;
    const size_t offset = (head * length + t) * D + i;
    uint src = t + uint(left[b * left_strides[0]]);
    if (src >= length) src -= length;

    for (uint j = 0; j < C; ++j) {
        kk[offset+j] = k[b*k_strides[0] + h*k_strides[1] + src*k_strides[2] + (i+j)*k_strides[3]];
        vv[offset+j] = v[b*v_strides[0] + h*v_strides[1] + src*v_strides[2] + (i+j)*v_strides[3]];
    }
    if (i == 0 && h == 0)
        mm[b * length + t] = mask[b*mask_strides[0] + src*mask_strides[3]];
"""


@cache
def _kernel() -> Callable[..., list[Any]]:
    """Use the cache and mask strides directly, including spare capacity after the last key."""
    return import_module("mlx.core").fast.metal_kernel(
        name="mbi_align_decode",
        input_names=["k", "v", "mask", "left"],
        output_names=["kk", "vv", "mm"],
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def supports(q: Any, k: Any, v: Any, mask: Any) -> bool:
    """Require one decode query and MLX's single-pass vector attention for every row."""
    batch, heads, length, width = k.shape
    return (
        length < _TWO_PASS
        and width in _VECTOR_WIDTHS
        and q.shape[2:] == (1, width)
        and q.shape[1] <= heads * _MAX_GQA
        and v.shape == k.shape
        and mask.shape == (batch, 1, 1, length)
    )


def align(k: Any, v: Any, mask: Any, left: Any) -> tuple[Any, Any, Any]:
    """Restore solo key indices for the native attention call, keeping physical slots intact."""
    batch, heads, length, width = k.shape
    keys, values, rotated = _kernel()(
        inputs=[k, v, mask, left],
        template=[("D", width), ("C", _ELEMENTS)],
        grid=(length * width // _ELEMENTS, heads, batch),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[k.shape, v.shape, mask.shape],
        output_dtypes=[k.dtype, v.dtype, mask.dtype],
    )
    return keys, values, rotated
