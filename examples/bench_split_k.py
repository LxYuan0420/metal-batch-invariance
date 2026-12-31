"""Time resident FP16 and affine 4-bit projections against split-K or fixed tiles on Metal."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from importlib import import_module
from statistics import median
from typing import Any

from mbi.kernels.metal_ops import locked_matmul, padded_matmul, split_k_matmul
from mbi.kernels.quantized import invariant_qmm
from mbi.metal_probe import metal_status
from mbi.microbench.paired import measure_group

K = 4096
WIDTHS = (1024, 4096)
BATCHES = (1, 2, 4, 8, 32)
INPUT_SEED, WEIGHT_SEED = 242, 243


def compare(
    mx: Any,
    kind: str,
    x: Any,
    n: int,
    projections: dict[str, Callable[[Any], Any]],
    target: str,
    repeats: int,
) -> None:
    """Count changed FP16 words in first, middle and last rows against each solo call."""
    m = x.shape[0]
    mx.eval(x)
    candidate = projections[target]
    names = ("stock", "tile16") if target == "tile32" else ("stock", "locked")
    if target == "split_k" and kind == "q4":
        names += ("tile16",)
    baselines = {name: projections[name] for name in names}
    slots = sorted({0, m // 2, m - 1})
    changed = {}
    for name, project in (*baselines.items(), (target, candidate)):
        batch = project(x)
        if batch.shape != (m, n) or batch.dtype != x.dtype:
            raise ValueError(f"invalid {kind} {name} output at {m=} {n=}")
        solo = mx.concatenate([project(x[i : i + 1]) for i in slots])
        mx.eval(batch, solo)
        if not mx.all(mx.isfinite(batch)).item() or not mx.all(mx.isfinite(solo)).item():
            raise ValueError(f"non-finite {kind} {name} at {m=} {n=}")
        selected = mx.stack([batch[i] for i in slots])
        changed[name] = mx.sum(selected.view(mx.uint16) != solo.view(mx.uint16)).item()
        # Stock dispatch may change with M. Each fixed schedule must match its own solo call.
        if name != "stock" and changed[name]:
            raise ValueError(f"{kind} {name} changed at {m=} {n=}")

    for name, baseline in baselines.items():
        samples = measure_group(
            [partial(baseline, x)],
            [partial(candidate, x)],
            evaluate=mx.eval,
            synchronize=mx.synchronize,
            repeats=repeats,
        )
        pairs = zip(samples.stock_ms, samples.fixed_ms, strict=True)
        speedup = median(base / fixed for base, fixed in pairs)
        print(
            f"{kind:6} {m:2} {n:4} {name:6} {median(samples.stock_ms):10.4f} "
            f"{median(samples.fixed_ms):9.4f} {speedup:8.2f}x {changed[name]:10}",
            flush=True,
        )


def bench_width(mx: Any, n: int, target: str, repeats: int) -> None:
    """Pack the weights once. The locked QMM baseline includes dequantization per call."""
    pool = mx.random.normal((max(BATCHES), K), key=mx.random.key(INPUT_SEED)).astype(mx.float16)
    weight = mx.random.normal((n, K), key=mx.random.key(WEIGHT_SEED)).astype(mx.float16)
    right = weight.T
    options: dict[str, Any] = {"bits": 4, "group_size": 64}
    packed = mx.quantize(weight, **options)
    mx.eval(pool, right, *packed)
    for m in BATCHES:
        x = pool[:m]
        compare(
            mx,
            "dense",
            x,
            n,
            {
                "stock": lambda a: a @ right,
                "locked": lambda a: locked_matmul(a, right),
                "split_k": lambda a: split_k_matmul(a, right),
                "tile16": lambda a: padded_matmul(a, right, tile_rows=16),
                "tile32": lambda a: padded_matmul(a, right, tile_rows=32),
            },
            target,
            repeats,
        )
        compare(
            mx,
            "q4",
            x,
            n,
            {
                "stock": lambda a: mx.quantized_matmul(a, *packed, transpose=True, **options),
                "locked": lambda a: invariant_qmm(a, *packed, strategy="dequant_locked", **options),
                "split_k": lambda a: invariant_qmm(a, *packed, strategy="split_k", **options),
                "tile16": lambda a: invariant_qmm(a, *packed, tile_rows=16, **options),
                "tile32": lambda a: invariant_qmm(a, *packed, tile_rows=32, **options),
            },
            target,
            repeats,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9, help="timed pairs per baseline")
    parser.add_argument("--tiles", action="store_true", help="compare 32 rows to stock and 16 rows")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    available, reason = metal_status()
    if not available:
        parser.error(reason)
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu):
        device = mx.device_info(mx.gpu)["device_name"]
        print(f"{device} MLX {mx.__version__} K={K} pairs={args.repeats}")
        target = "tile32" if args.tiles else "split_k"
        print(f"kind    M    N base      base_ms  {target}_ms   speedup base_diffs")
        for n in WIDTHS:
            bench_width(mx, n, target, args.repeats)


if __name__ == "__main__":
    main()
