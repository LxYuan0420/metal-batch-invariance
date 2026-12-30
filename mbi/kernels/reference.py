# SPDX-License-Identifier: MIT
# Provenance: Project NumPy oracle from caa262d and 3835bdd, plus original fp32 emulation.

"""CPU references for a fixed reduction order along K."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["sequential_fma32", "sequential_matmul"]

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


# In units of 2**-149 every finite binary32 is an integer. Multiplication
# doubles this scale, so the exact sum needs one rounding step per FMA.
_FRACTION_BITS = 23
_SCALE = 149
_SIGN = 1 << 31
_INFINITY = 0xFF << _FRACTION_BITS


def _units(word: int) -> int:
    """Return the signed coefficient of a finite binary32 word."""
    exponent, fraction = divmod(word & ~_SIGN, 1 << _FRACTION_BITS)
    magnitude = ((1 << _FRACTION_BITS) + fraction) << (exponent - 1) if exponent else fraction
    return -magnitude if word & _SIGN else magnitude


def _round_product(value: int) -> int:
    """Round an exact sum in units of 2**-298 to binary32, nearest even."""
    magnitude = abs(value)
    shift = max(_SCALE, magnitude.bit_length() - (_FRACTION_BITS + 1))
    significand, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and significand & 1):
        significand += 1
    # Adding the implicit bit also carries a rounded-up significand into the
    # next exponent, including at the subnormal to normal boundary.
    word = ((shift - _SCALE) << _FRACTION_BITS) + significand
    return (0 if value >= 0 else _SIGN) | min(word, _INFINITY)


def _dot32(left: list[int], right: list[int]) -> int:
    """Reduce finite binary32 words with one rounding per fused multiply-add."""
    acc = 0
    for a, b in zip(left, right, strict=True):
        total = _units(a) * _units(b) + (_units(acc) << _SCALE)
        if total == 0 and acc == _SIGN and (a ^ b) & _SIGN:
            # The exact sum of two negative zeros keeps its sign.
            continue
        acc = _round_product(total)
        if acc & ~_SIGN == _INFINITY:
            break  # Adding a finite exact product cannot change an infinity.
    return acc


def sequential_fma32(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Emulate sequential-K fp32 FMA on small finite matrices, before output casting.

    Convert operands to binary32, then round only after each exact product
    plus the previous accumulator. Preserve subnormals and signed zeros.
    """
    import numpy as np

    a, b = np.asarray(x, dtype=np.float32), np.asarray(weight, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices")
    if a.shape[1] != b.shape[0]:
        raise ValueError("weight K does not match x")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("expected finite binary32 inputs")
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.uint32)
    columns = b.T.view(np.uint32).tolist()
    for i, row in enumerate(a.view(np.uint32).tolist()):
        for j, column in enumerate(columns):
            out[i, j] = _dot32(row, column)
    return out.view(np.float32)
