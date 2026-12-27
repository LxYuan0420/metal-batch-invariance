"""Entry point for the operator bench."""

from __future__ import annotations

import importlib.util

from mbi.microbench.results import BenchRow


def run_bench(*, quick: bool, repeats: int | None = None) -> tuple[BenchRow, ...]:
    count = 3 if quick else 5
    if repeats is not None:
        count = repeats
    if count < 1:
        raise ValueError("repeats must be >= 1")
    if importlib.util.find_spec("mlx") is None:
        raise RuntimeError("MLX is not installed; the op bench runs on Apple Silicon")
    from mbi.microbench.mlx_eval import evaluate

    return evaluate(quick=quick, repeats=count)
