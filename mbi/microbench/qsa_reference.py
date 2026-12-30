"""Single-row CPU reference for Qwen sparse attention on logical K/V rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def reference_row(
    query: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    selected: np.ndarray,
    *,
    group_size: int,
    scale: float,
) -> np.ndarray:
    """Attend to selected complete groups and the unfinished tail in float64.

    Supply the same rounded inputs as the kernel, with query [heads, width]
    and logical K/V [tokens, kv_heads, width] ending at this query. Group IDs
    increase from left to right after any leading -1 padding.
    """
    import numpy as np

    tokens, kv_heads, width = keys.shape
    heads, query_width = query.shape
    if keys.shape != values.shape or query_width != width or not kv_heads or heads % kv_heads:
        raise ValueError("incompatible grouped query and K/V shapes")
    if group_size < 1 or selected.ndim != 1 or selected.dtype.kind != "i":
        raise ValueError("expected a positive group size and a vector of integer group IDs")

    complete, tail = divmod(tokens, group_size)
    groups = selected[selected != -1].astype(np.intp)
    if (
        np.any(selected[: selected.size - groups.size] != -1)
        or np.any(groups < 0)
        or np.any(groups >= complete)
        or np.any(groups[1:] <= groups[:-1])
    ):
        raise ValueError("expected increasing complete group IDs after left padding")
    picked = (groups[:, None] * group_size + np.arange(group_size)).ravel()
    positions = np.concatenate((picked, np.arange(tokens - tail, tokens)))
    if not positions.size:
        raise ValueError("no visible tokens for sparse attention")

    # Keep each head's reductions independent of the batch and physical pages.
    result = np.empty(query.shape, dtype=np.float64)
    for head, q in enumerate(query):
        kv = head // (heads // kv_heads)
        scores = np.einsum("td,d->t", keys[positions, kv], q, dtype=np.float64) * scale
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        result[head] = np.einsum("t,td->d", weights, values[positions, kv])
    return result
