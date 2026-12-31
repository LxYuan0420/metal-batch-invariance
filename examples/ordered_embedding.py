"""Order repeated token contributions in an MLX embedding backward pass.

This experiment uses dense FP32 embedding tables and nonnegative token IDs.
Import it in an MLX environment. No global operations are replaced.
"""

from importlib import import_module
from typing import Any

mx = import_module("mlx.core")
nn = import_module("mlx.nn")


@mx.custom_function
def lookup(weight: Any, ids: Any) -> Any:
    return weight[ids]


@lookup.vjp
def _backward(primals: tuple[Any, Any], cotangent: Any, output: Any) -> tuple[Any, Any]:
    weight, ids = primals
    flat = ids.reshape(-1)
    if not flat.size:
        return mx.zeros_like(weight), mx.zeros_like(ids)

    # Stable sorting preserves input order within a token. One dot product
    # per token sums its rows without competing writes to the same gradient.
    order = mx.argsort(flat)
    offsets = mx.searchsorted(flat[order], mx.arange(weight.shape[0] + 1))
    spans = mx.stack([offsets[:-1], offsets[1:]], axis=1)
    rows = cotangent.reshape(flat.size, -1)[order]
    sums = mx.segmented_mm(mx.ones((1, flat.size), dtype=rows.dtype), rows, segments=spans)
    return sums[:, 0, :], mx.zeros_like(ids)


class OrderedEmbedding(nn.Embedding):
    """Keep MLX's native tied readout and change only the lookup gradient."""

    def __call__(self, ids: Any) -> Any:
        return lookup(self.weight, ids)
