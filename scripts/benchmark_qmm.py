"""Time the 32-row worker schedule on resident Qwen2.5-0.5B projection shapes."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

from mbi.kernels.quantized import invariant_qmm
from mbi.metal_probe import metal_status
from mbi.microbench.paired import PairedLatency, measure_group
from mbi.perf_budget import Budget, assess, exit_code
from mbi.perf_stats import paired_slowdown

_ROWS = 32
_HIDDEN = 896
_LAYERS = 24
_SEED = 245
_REPEATS = 25  # The exact 95% interval can discard the seven most extreme pairs on either side.
# Two bias-free gate/up projections and one attention output per layer.
_GROUPS = ((4864, 2 * _LAYERS), (_HIDDEN, _LAYERS))


def _measure(mx: Any, width: int, calls: int, repeats: int) -> PairedLatency:
    """Pack distinct layer weights once and share each operand pair between arms."""
    stock: list[Callable[[], Any]] = []
    fixed: list[Callable[[], Any]] = []
    options: dict[str, Any] = {"bits": 4, "group_size": 64, "mode": "affine"}
    for key in mx.random.split(mx.random.key(_SEED), calls):
        x_key, w_key = mx.random.split(key)
        x = mx.random.uniform(-1, 1, (_ROWS, _HIDDEN), dtype=mx.float16, key=x_key)
        weight = mx.random.uniform(-1, 1, (width, _HIDDEN), dtype=mx.float16, key=w_key)
        packed = mx.quantize(weight, **options)
        mx.eval(x, *packed)
        stock.append(partial(mx.quantized_matmul, x, *packed, transpose=True, **options))
        fixed.append(partial(invariant_qmm, x, *packed, tile_rows=_ROWS, **options))

    # A full tile submits the same physical matrix to MLX in both arms.
    for native, tiled in zip(stock, fixed, strict=True):
        left, right = native(), tiled()
        mx.eval(left, right)
        if (
            left.shape != (_ROWS, width)
            or right.shape != left.shape
            or left.dtype != mx.float16
            or right.dtype != left.dtype
            or not mx.all(mx.isfinite(left)).item()
            or not mx.array_equal(left.view(mx.uint16), right.view(mx.uint16)).item()
        ):
            raise RuntimeError(f"invalid or unequal QMM outputs for {_HIDDEN}x{width}")

    return measure_group(
        stock, fixed, evaluate=mx.eval, synchronize=mx.synchronize, repeats=repeats
    )


def measure_qmm(*, repeats: int) -> dict[str, PairedLatency]:
    """Measure alternating stock and tiled Q4 calls in milliseconds per projection."""
    available, reason = metal_status()
    if not available:
        raise RuntimeError(reason)
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu):
        return {
            f"qmm_{_HIDDEN}x{width}": _measure(mx, width, calls, repeats)
            for width, calls in _GROUPS
        }


def report(groups: dict[str, PairedLatency], limit: float) -> int:
    """Write paired estimates to stdout for the local terminal or CI job summary."""
    print("## Worker projections at batch 32\n")
    print("| Shape | Pairs | Tiled / stock | 95% median CI | Limit | Result |")
    print("| --- | ---: | ---: | --- | ---: | --- |")
    verdicts = []
    for name, pairs in groups.items():
        result = paired_slowdown(pairs.stock_ms, pairs.fixed_ms)
        verdict = assess(result, limit)
        verdicts.append(verdict)
        print(
            f"| {name} | {result.repeats} | {result.ratio:.3f} | "
            f"{result.ci_low:.3f} to {result.ci_high:.3f} | {limit:g} | {verdict} |"
        )
    return exit_code(verdicts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=Path, default=Path("configs/perf-budget.toml"))
    args = parser.parse_args()
    budget = Budget.read(args.budget)
    return report(measure_qmm(repeats=_REPEATS), budget.qmm_tile32)


if __name__ == "__main__":
    raise SystemExit(main())
