"""Time 32-row Q4 projections on resident Qwen2.5-0.5B shapes."""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import median
from typing import Any

from mbi.kernels.quantized import invariant_qmm
from mbi.kernels.solo_qmv import solo_qmv
from mbi.metal_probe import metal_status
from mbi.microbench.paired import PairedLatency, measure_group
from mbi.microbench.runtime import collect_runtime
from mbi.perf_budget import Budget, assess, exit_code
from mbi.perf_stats import paired_slowdown

_ROWS = 32
_HIDDEN = 896
_INTERMEDIATE = 4864
_LAYERS = 24
_SEED = 245
_REPEATS = 25  # The exact 95% interval can discard the seven most extreme pairs on either side.
_OPTIONS: dict[str, Any] = {"bits": 4, "group_size": 64, "mode": "affine"}
# Two bias-free gate/up projections and one attention output per layer.
_GROUPS = ((_INTERMEDIATE, 2 * _LAYERS), (_HIDDEN, _LAYERS))
# Count Q/O, K/V, gate/up, down and the vocabulary readout. Exclude output bias adds.
_SOLO_GROUPS = (
    (_HIDDEN, _HIDDEN, 2 * _LAYERS),
    (_HIDDEN, 128, 2 * _LAYERS),
    (_HIDDEN, _INTERMEDIATE, 2 * _LAYERS),
    (_INTERMEDIATE, _HIDDEN, _LAYERS),
    (_HIDDEN, 151936, 1),
)


def _measure(mx: Any, k: int, n: int, calls: int, repeats: int, *, solo: bool) -> PairedLatency:
    """Pack distinct layer weights once and share each operand pair between arms."""
    stock: list[Callable[[], Any]] = []
    fixed: list[Callable[[], Any]] = []
    shape = (_ROWS, 1, k) if solo else (_ROWS, k)
    native = partial(mx.quantized_matmul, transpose=True, **_OPTIONS)
    for key in mx.random.split(mx.random.key(_SEED), calls):
        x_key, w_key = mx.random.split(key)
        x = mx.random.uniform(-1, 1, shape, dtype=mx.float16, key=x_key)
        weight = mx.random.uniform(-1, 1, (n, k), dtype=mx.float16, key=w_key)
        packed = mx.quantize(weight, **_OPTIONS)
        mx.eval(x, *packed)
        del weight
        stock.append(partial(native, x, *packed))
        if solo:
            # The batch call is the timing baseline. Each singleton is the bit reference.
            left = mx.concatenate([native(x[i : i + 1], *packed) for i in range(_ROWS)])
            candidate = partial(solo_qmv, x, *packed, group_size=_OPTIONS["group_size"])
        else:
            left = stock[-1]()
            candidate = partial(invariant_qmm, x, *packed, tile_rows=_ROWS, **_OPTIONS)
        fixed.append(candidate)
        right = candidate()
        mx.eval(left, right)
        if (
            left.shape != (*shape[:-1], n)
            or right.shape != left.shape
            or left.dtype != mx.float16
            or right.dtype != left.dtype
            or not mx.all(mx.isfinite(left)).item()
            or not mx.array_equal(left.view(mx.uint16), right.view(mx.uint16)).item()
        ):
            raise RuntimeError(f"invalid or unequal QMM outputs for {k}x{n}")

    return measure_group(
        stock, fixed, evaluate=mx.eval, synchronize=mx.synchronize, repeats=repeats
    )


def _metal() -> Any:
    available, reason = metal_status()
    if not available:
        raise RuntimeError(reason)
    return import_module("mlx.core")


def measure_qmm(*, repeats: int) -> dict[str, PairedLatency]:
    """Measure alternating stock and tiled Q4 calls in milliseconds per projection."""
    mx = _metal()
    with mx.stream(mx.gpu):
        return {
            f"qmm_{_HIDDEN}x{width}": _measure(mx, _HIDDEN, width, calls, repeats, solo=False)
            for width, calls in _GROUPS
        }


def _solo_profile(path: Path) -> None:
    """Save paired milliseconds per call for the synthetic decode projection mix."""
    mx = _metal()
    runtime = asdict(collect_runtime(mx.device_info(mx.gpu)))
    runtime.update(macos=platform.mac_ver()[0], python=platform.python_version())
    groups = []
    print("Shape          Calls   Stock ms   Solo ms   Paired ratio")
    with mx.stream(mx.gpu):
        for k, n, calls in _SOLO_GROUPS:
            pairs = _measure(mx, k, n, calls, _REPEATS, solo=True)
            groups.append(dict(k=k, n=n, calls=calls, timing=asdict(pairs)))
            print(
                f"{k:4d}x{n:<8d} {calls:5d}   {median(pairs.stock_ms):8.4f}  "
                f"{median(pairs.fixed_ms):8.4f}   {pairs.median_ratio:.3f}x"
            )
    profile = dict(
        runtime=runtime, seed=_SEED, batch_size=_ROWS, dtype="float16", groups=groups, **_OPTIONS
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(profile, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--budget", type=Path, default=Path("configs/perf-budget.toml"))
    mode.add_argument(
        "--solo-profile", type=Path, metavar="PATH", help="save stock vs solo_qmv timings as JSON"
    )
    args = parser.parse_args()
    if args.solo_profile is not None:
        if args.solo_profile.exists():
            parser.error("choose a new output file")
        _solo_profile(args.solo_profile)
        return 0
    budget = Budget.read(args.budget)
    return report(measure_qmm(repeats=_REPEATS), budget.qmm_tile32)


if __name__ == "__main__":
    raise SystemExit(main())
