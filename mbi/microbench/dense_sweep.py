"""Compare every row of stock dense MLX matmul with the same input projected alone."""

from __future__ import annotations

import importlib
import operator
from collections.abc import Callable, Sequence
from dataclasses import asdict
from itertools import product
from typing import Any

import numpy as np

from mbi import invariant
from mbi.metal_probe import metal_status
from mbi.microbench.dense_dispatch import predict_path
from mbi.microbench.mlx_eval import output_bits
from mbi.microbench.runtime import MlxRuntime, collect_runtime

_INPUT_WIDTHS = (512, 2048, 4096, 14336)
_OUTPUT_WIDTHS = (512, 2048, 4096, 32000)
_DTYPES = ("float16", "bfloat16")
_INPUT_SEED = 180
_WEIGHT_SEED = 181


def _compare_rows(
    inputs: Any, rows: Sequence[int], n: int, project: Callable[[Any], np.ndarray]
) -> dict[int, tuple[int, int]]:
    """Count unequal output words and affected rows against independent one-row calls."""
    if not rows:
        return {}
    # Advanced indexing gathers a standalone row at offset zero, as in inputs[:m].
    first = project(inputs[[0]])[0]
    reference = np.empty((max(rows), n), dtype=first.dtype)
    reference[0] = first
    for i in range(1, len(reference)):
        reference[i] = project(inputs[[i]])[0]
    result = {}
    for m in rows:
        unequal = project(inputs[:m]) != reference[:m]
        result[m] = int(np.count_nonzero(unequal)), int(np.count_nonzero(unequal.any(axis=1)))
    return result


def _series(
    mx: Any,
    rows: range,
    k: int,
    n: int,
    dtype: str,
    runtime: MlxRuntime,
    compare_locked: bool,
    locked: invariant.OpReplacement | None,
) -> dict[str, object]:
    scalar = getattr(mx, dtype)
    # NumPy's stream keeps each input row independent of the requested M range.
    rng = np.random.default_rng(_INPUT_SEED)
    inputs = mx.array(2 * rng.random((max(rows), k), dtype=np.float32) - 1, dtype=scalar)
    weights = mx.random.uniform(-1, 1, shape=(n, k), dtype=scalar, key=mx.random.key(_WEIGHT_SEED))
    mx.eval(inputs, weights)
    right = weights.T

    def compare(sizes: Sequence[int], op: Callable[[Any, Any], Any]) -> dict[int, tuple[int, int]]:
        def project(batch: Any) -> np.ndarray:
            out = op(batch, right)
            if out.shape != (batch.shape[0], n) or out.dtype != scalar:
                raise ValueError(
                    f"dense matmul must return shape ({batch.shape[0]}, {n}) in {dtype}"
                )
            return np.asarray(output_bits(mx, out))

        return _compare_rows(inputs, sizes, n, project)

    # MLX's native array @ binding calls stock matmul even if mx.matmul was patched.
    stock = compare(rows, operator.matmul)
    locked_counts = {}
    if locked is not None and locked.supports((1, n, k), dtype, None):
        supported = [m for m in rows if locked.supports((m, n, k), dtype, None)]
        locked_counts = compare(supported, locked.replacement)

    return {
        "k": k,
        "n": n,
        "dtype": dtype,
        "measurements": [
            _measurement(
                m,
                predict_path(m, n, k, runtime=runtime, dtype=dtype),
                counts,
                compare_locked,
                locked_counts.get(m),
            )
            for m, counts in stock.items()
        ],
    }


def _measurement(
    m: int,
    path: str,
    stock: tuple[int, int],
    compare_locked: bool,
    locked: tuple[int, int] | None,
) -> dict[str, object]:
    """Report unequal words and rows for each independent comparison arm."""
    words, affected = stock
    row: dict[str, object] = {
        "m": m,
        "predicted_path": path,
        "bitwise_equal": words == 0,
        "mismatches": words,
        "mismatching_rows": affected,
    }
    if compare_locked:
        row.update(
            locked_bitwise_equal=locked[0] == 0 if locked is not None else None,
            locked_mismatches=locked[0] if locked is not None else None,
            locked_mismatching_rows=locked[1] if locked is not None else None,
        )
    return row


def measure(rows: range, *, quick: bool, compare_locked: bool = False) -> dict[str, object]:
    """Measure X[M,K] @ W[N,K].T for each M and optionally a registered matmul."""
    if not rows or rows.start < 1 or rows.step < 1:
        raise ValueError("dense rows must be a nonempty increasing range of positive batch sizes")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"dense sweep requires Metal: {reason}")
    mx = importlib.import_module("mlx.core")
    runtime = collect_runtime(mx.device_info(mx.gpu))
    locked = invariant.get("matmul") if compare_locked else None
    k_values = _INPUT_WIDTHS[:1] if quick else _INPUT_WIDTHS
    n_values = _OUTPUT_WIDTHS[:1] if quick else _OUTPUT_WIDTHS
    with mx.stream(mx.gpu):
        series = [
            _series(mx, rows, k, n, dtype, runtime, compare_locked, locked)
            for k, n, dtype in product(k_values, n_values, _DTYPES)
        ]
    return {
        "op": "matmul",
        "reference_M": 1,
        "input_seed": _INPUT_SEED,
        "weight_seed": _WEIGHT_SEED,
        "runtime": asdict(runtime),
        "compare_locked": ("registered" if locked else "unregistered")
        if compare_locked
        else "not_requested",
        "series": series,
    }
