"""Time paired stock and fixed paged decode on Metal with resident FP16 inputs.

Run from the checkout with the optional vllm-metal engine installed:
    python -m examples.bench_fixed_paged_decode > paged-decode-timings.json

Each sample measures a fresh host dispatch through GPU completion. Page construction,
input transfer, native routing setup, compilation and output comparison run outside it.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from itertools import product
from statistics import median
from time import perf_counter_ns
from typing import Any

from mbi.microbench.paged_decode import SEED, Geometry, make_inputs
from mbi.microbench.paged_native import NativeDecode, NativeDecodeUnavailable, open_native_decode
from mbi.microbench.runtime import collect_runtime

_BATCHES = (1, 8, 32, 64)
_LENGTHS = (512, 2048, 4096)
_BLOCK_SIZE = 16
_DEFAULT_PAIRS = 12


def _time_pair_series(
    mx: Any, stock: Callable[[], Any], fixed: Callable[[], Any], pairs: int
) -> tuple[list[int], list[int]]:
    """Return aligned host-to-completion samples in ns, alternating the leading arm."""
    samples: tuple[list[int], list[int]] = ([], [])
    arms = (stock, fixed)
    for pair in range(pairs):
        for arm in (0, 1) if pair % 2 == 0 else (1, 0):
            mx.synchronize(mx.gpu)
            start = perf_counter_ns()
            mx.eval(arms[arm]())
            mx.synchronize(mx.gpu)
            samples[arm].append(perf_counter_ns() - start)
    return samples


def _cell(
    adapter: NativeDecode, geometry: Geometry, batch: int, length: int, pairs: int
) -> dict[str, object]:
    import numpy as np
    from mbi.kernels.paged_decode import fixed_paged_decode

    mx = adapter.mx
    query, key, value, tables = (
        mx.array(host) for host in make_inputs(batch, length, _BLOCK_SIZE, geometry, SEED)
    )
    lengths = mx.full((batch,), length, dtype=mx.int32)
    scale = 1 / math.sqrt(geometry.head_dim)
    stock = adapter.bind_uniform(
        query, key, value, tables, lengths, sequence_length=length, scale=scale
    )
    fixed = partial(
        fixed_paged_decode, query, key, value, tables, lengths, max_context_len=length, scale=scale
    )

    # Evaluate both kernels once, check their output, then warm again in reverse order.
    stock_out = stock()
    mx.eval(stock_out)
    fixed_out = fixed()
    mx.eval(fixed_out)
    for out in (stock_out, fixed_out):
        if out.shape != query.shape or out.dtype != mx.float16:
            raise ValueError(f"invalid output {out.shape} {out.dtype} at {batch=}, {length=}")
    np.testing.assert_allclose(
        np.asarray(fixed_out),
        np.asarray(stock_out),
        rtol=3e-3,
        atol=2e-3,
        equal_nan=False,
        err_msg=f"FP16 decode mismatch at {batch=}, {length=}",
    )
    mx.eval(fixed())
    mx.eval(stock())
    stock_ns, fixed_ns = _time_pair_series(mx, stock, fixed, pairs)
    return {
        "batch_size": batch,
        "sequence_length": length,
        "stock_ns": stock_ns,
        "fixed_ns": fixed_ns,
        "stock_median_ns": median(stock_ns),
        "fixed_median_ns": median(fixed_ns),
        "median_paired_fixed_over_stock": median(
            f / s for f, s in zip(fixed_ns, stock_ns, strict=True)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=int,
        default=_DEFAULT_PAIRS,
        help="even number of timed pairs per shape (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be a positive even integer")
    geometry = Geometry()
    try:
        with open_native_decode() as adapter:
            report = {
                "runtime": asdict(collect_runtime(adapter.mx.device_info(adapter.mx.gpu))),
                "macos_version": platform.mac_ver()[0],
                "plugin_version": version("vllm-metal"),
                "plugin_binary_sha256": adapter.plugin_binary_sha256,
                "detected_gpu_cores": adapter.detected_gpu_cores,
                "min_decode_grid": adapter.min_decode_grid,
                "numpy_version": version("numpy"),
                "geometry": asdict(geometry),
                "seed": SEED,
                "dtype": "float16",
                "block_size": _BLOCK_SIZE,
                "warmups_per_arm": 2,
                "pairs_per_shape": args.pairs,
                "pair_order": "stock first on even zero-based pairs, fixed first on odd pairs",
                "cells": [
                    _cell(adapter, geometry, b, length, args.pairs)
                    for b, length in product(_BATCHES, _LENGTHS)
                ],
            }
    except NativeDecodeUnavailable as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
