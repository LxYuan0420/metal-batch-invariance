# SPDX-License-Identifier: MIT
# Provenance: Project fixed-order NumPy oracle from caa262d and 3835bdd.

"""CPU float64 reference for a fixed reduction order along K."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["sequential_matmul"]

if TYPE_CHECKING:
    import numpy as np


def sequential_matmul(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Multiply x[M, K] by weight[K, N], accumulating each dot product in K order."""
    import numpy as np

    rows, k = x.shape
    weight_k, n = weight.shape
    if weight_k != k:
        raise ValueError("weight K does not match x")
    out = np.zeros((rows, n), dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    # Each output lane accumulates one rounded product per iteration.
    for t in range(k):
        out += x64[:, t, None] * w64[t, :]
    return out
