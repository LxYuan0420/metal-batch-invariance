"""Measure the output bits of stock affine MLX quantized matmul on Metal."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from itertools import product
from typing import Any

import numpy as np

from mbi.batch import slots_for
from mbi.metal_probe import metal_status
from mbi.microbench.qmm_compare import QmmCase, QmmSeries, QmmStudy, compare_probe
from mbi.microbench.qmm_dispatch import collect_runtime, vector_limit

# Square projections and a transformer feed-forward expansion, in (K, N) order.
_PROJECTIONS = ((2048, 2048), (4096, 4096), (4096, 11008))
_INPUT_SEED = 179
_WEIGHT_SEED = 180


def _cases(quick: bool) -> Iterator[QmmCase]:
    projections = ((256, 256),) if quick else _PROJECTIONS
    bits = (4,) if quick else (4, 8)
    groups = (64,) if quick else (32, 64, 128)
    for (k, n), width, group, dtype in product(projections, bits, groups, ("float16", "bfloat16")):
        yield QmmCase(k=k, n=n, bits=width, group_size=group, dtype=dtype)


def _output_bits(mx: Any, output: Any) -> Any:
    # Materialize the whole requested M-row projection before reading the probe row.
    mx.eval(output)
    words = {mx.float16: mx.uint16, mx.bfloat16: mx.uint16, mx.float32: mx.uint32}
    return output.view(words[output.dtype])


def _measure_case(mx: Any, rows: range, case: QmmCase, limit: int | None) -> QmmSeries:
    dtype = getattr(mx, case.dtype)
    weights = mx.random.normal((case.n, case.k), key=mx.random.key(_WEIGHT_SEED)).astype(dtype)
    options = {"bits": case.bits, "group_size": case.group_size, "mode": "affine"}
    packed = mx.quantize(weights, **options)
    mx.eval(*packed)
    del weights

    # Row zero is the probe. NumPy's seeded stream preserves the input prefix when
    # the requested M range changes. Each other source row is a distinct filler.
    values = np.random.default_rng(_INPUT_SEED).standard_normal(
        (max(rows), case.k), dtype=np.float32
    )
    pool = mx.array(values, dtype=dtype)

    def project_probe(batch: Any, slot: int) -> np.ndarray:
        output = mx.quantized_matmul(batch, *packed, transpose=True, **options)
        return np.asarray(_output_bits(mx, output)[slot])

    expected = project_probe(pool[:1], 0)
    observations = []
    for m in rows:
        slots = slots_for("0,mid,last", m)
        fillers = np.arange(1, m, dtype=np.int32)
        actual = []
        for slot in slots:
            sources = np.insert(fillers, slot, 0)
            batch = mx.take(pool, mx.array(sources), axis=0)
            actual.append(project_probe(batch, slot))
        observations.append(compare_probe(m, slots, expected, np.stack(actual)))
    return QmmSeries(case=case, vector_limit=limit, rows=tuple(observations))


def measure(rows: range, *, quick: bool) -> QmmStudy:
    """Compare the same input vector alone and in each requested positive M-row batch."""
    if not rows or rows.start < 1 or rows.step < 1:
        raise ValueError("QMM rows must be a nonempty increasing range of positive batch sizes")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"QMM sweep requires Metal: {reason}")
    mx = importlib.import_module("mlx.core")
    runtime = collect_runtime(mx.device_info(mx.gpu))
    with mx.stream(mx.gpu):
        series = tuple(
            _measure_case(mx, rows, case, vector_limit(runtime, case.k, case.n))
            for case in _cases(quick)
        )
    return QmmStudy(
        runtime=runtime, series=series, input_seed=_INPUT_SEED, weight_seed=_WEIGHT_SEED
    )
