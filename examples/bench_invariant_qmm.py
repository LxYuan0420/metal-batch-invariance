"""Compare warm, synchronized affine projections on the same resident Metal arrays."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from importlib import import_module
from statistics import median
from time import perf_counter_ns
from typing import Any

from mbi.kernels.quantized import invariant_qmm
from mbi.microbench.qmm_dispatch import collect_runtime, vector_limit

# This projection crosses the measured M2 Max dispatch boundary at M=14.
WIDTH = 2048
BATCHES = (1, 8, 32, 64)
ROTATIONS = 3


def compare(
    mx: Any, x: Any, packed: tuple[Any, ...], bits: int, comparison: Callable[..., Any] | None
) -> dict[str, Any]:
    options: dict[str, Any] = {"group_size": 64, "bits": bits}
    arms: dict[str, Callable[[Any], Any]] = {
        "stock": lambda rows: mx.quantized_matmul(rows, *packed, transpose=True, **options),
        "padded": lambda rows: invariant_qmm(rows, *packed, strategy="padded", **options),
        "dequant_locked": lambda rows: invariant_qmm(
            rows, *packed, strategy="dequant_locked", **options
        ),
    }
    if comparison is not None:
        arms["mlx_batch_invariant"] = lambda rows: comparison(rows, *packed, **options)
    names = list(arms)
    samples: dict[str, list[float]] = {name: [] for name in names}
    changed_words = {}
    peaks = {}
    for name, operation in arms.items():
        solo = operation(x[:1])
        batch = operation(x)
        mx.eval(solo, batch)
        changed_words[name] = mx.sum(solo[0].view(mx.uint16) != batch[0].view(mx.uint16)).item()
        del solo, batch
        mx.synchronize()
        mx.clear_cache()
        resident = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(operation(x))
        peaks[name] = mx.get_peak_memory() - resident
    for operation in arms.values():
        mx.eval(operation(x))
    for trial in range(ROTATIONS * len(names)):
        start = trial % len(names)
        for name in names[start:] + names[:start]:
            before = perf_counter_ns()
            mx.eval(arms[name](x))
            samples[name].append((perf_counter_ns() - before) / 1e6)
    return {
        "m": x.shape[0],
        "bits": bits,
        "group_size": 64,
        "samples_ms": samples,
        "median_ms": {name: median(times) for name, times in samples.items()},
        "peak_extra_bytes": peaks,
        "probe_changed_words": changed_words,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-mlx-batch-invariant", action="store_true")
    args = parser.parse_args()
    other = import_module("mlx_batch_invariant") if args.compare_mlx_batch_invariant else None
    mx = import_module("mlx.core")
    runtime = collect_runtime(mx.device_info(mx.gpu))
    results = []
    with mx.stream(mx.gpu):
        weight = mx.random.normal((WIDTH, WIDTH), key=mx.random.key(193)).astype(mx.float16)
        pool = mx.random.normal((max(BATCHES), WIDTH), key=mx.random.key(194)).astype(mx.float16)
        for bits in (4, 8):
            packed = mx.quantize(weight, group_size=64, bits=bits)
            mx.eval(pool, *packed)
            for m in BATCHES:
                x = pool[:m]
                mx.eval(x)
                results.append(
                    compare(mx, x, packed, bits, other.quantized_linear if other else None)
                )
    print(
        json.dumps(
            {
                "runtime": asdict(runtime),
                "mlx_batch_invariant_version": other.__version__ if other else None,
                "k": WIDTH,
                "n": WIDTH,
                "dtype": "float16",
                "vector_limit": vector_limit(runtime, WIDTH, WIDTH),
                "results": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
