"""Compare every row of stock dense MLX matmul with the same input projected alone."""

from __future__ import annotations

import importlib
import operator
from collections.abc import Callable, Sequence
from dataclasses import asdict
from itertools import product
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np

from mbi import invariant
from mbi.kernels.metal_ops import locked_matmul, supports_matmul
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


def _paired_timings(
    evaluate: Callable[[Any], Any],
    x: Any,
    right: Any,
    locked: Callable[[Any, Any], Any],
    repeats: int,
) -> dict[str, float | int]:
    """Time resident inputs, synchronizing each call and alternating which arm runs first."""
    arms = (operator.matmul, locked)
    samples: tuple[list[int], list[int]] = ([], [])
    for op in arms:
        evaluate(op(x, right))
    for pair in range(repeats):
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            evaluate(arms[index](x, right))
            samples[index].append(perf_counter_ns() - start)
    stock_ns, locked_ns = map(median, samples)
    return {
        "repeats": repeats,
        "stock_median_ms": stock_ns / 1e6,
        "locked_median_ms": locked_ns / 1e6,
    }


def _series(
    mx: Any,
    rows: Sequence[int],
    k: int,
    n: int,
    dtype: str,
    runtime: MlxRuntime,
    compare_locked: bool,
    locked: invariant.OpReplacement | None,
    repeats: int | None = None,
) -> dict[str, object]:
    scalar = getattr(mx, dtype)
    # NumPy's stream keeps each input row independent of the requested M range.
    rng = np.random.default_rng(_INPUT_SEED)
    inputs = mx.array(2 * rng.random((max(rows), k), dtype=np.float32) - 1, dtype=scalar)
    weights = mx.random.uniform(-1, 1, shape=(n, k), dtype=scalar, key=mx.random.key(_WEIGHT_SEED))
    right = weights.T
    mx.eval(inputs, right)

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
    timings = {}
    if locked is not None and locked.supports((1, n, k), dtype, None):
        supported = [m for m in rows if locked.supports((m, n, k), dtype, None)]
        locked_counts = compare(supported, locked.replacement)
        if repeats is not None:
            for m in supported:
                batch = inputs[:m]
                mx.eval(batch)
                timings[m] = _paired_timings(mx.eval, batch, right, locked.replacement, repeats)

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
                timings.get(m),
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
    timing: dict[str, float | int] | None = None,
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
    if timing is not None:
        row["timing"] = timing
    return row


def measure(
    rows: range, *, quick: bool, compare_locked: bool = False, repeats: int | None = None
) -> dict[str, object]:
    """Measure stock X[M,K] @ W[N,K].T and optionally the selected fixed-order projection."""
    if not rows or rows.start < 1 or rows.step < 1:
        raise ValueError("dense rows must be a nonempty increasing range of positive batch sizes")
    if repeats is not None and (not compare_locked or repeats < 1):
        raise ValueError("dense timing requires --compare-locked and --repeats >= 1")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"dense sweep requires Metal: {reason}")
    mx = importlib.import_module("mlx.core")
    runtime = collect_runtime(mx.device_info(mx.gpu))
    locked = None
    source = "not_requested"
    if compare_locked:
        locked = invariant.get("matmul")
        if locked is None:
            locked = invariant.OpReplacement("matmul", mx, "matmul", locked_matmul, supports_matmul)
            source = "builtin"
        else:
            source = "registered"
    k_values = _INPUT_WIDTHS[:1] if quick else _INPUT_WIDTHS
    n_values = _OUTPUT_WIDTHS[:1] if quick else _OUTPUT_WIDTHS
    with mx.stream(mx.gpu):
        series = [
            _series(mx, rows, k, n, dtype, runtime, compare_locked, locked, repeats)
            for k, n, dtype in product(k_values, n_values, _DTYPES)
        ]
    return {
        "op": "matmul",
        "reference_M": 1,
        "input_seed": _INPUT_SEED,
        "weight_seed": _WEIGHT_SEED,
        "runtime": asdict(runtime),
        "compare_locked": source,
        "series": series,
    }
