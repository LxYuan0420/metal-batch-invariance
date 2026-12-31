"""Compare MLX ring reductions with one ordered sum of four logical shards."""

from __future__ import annotations

import os
from collections.abc import Callable
from importlib import import_module, metadata
from typing import Any

import numpy as np

from mbi.metal_probe import metal_status
from mbi.microbench.paired import measure_group

_SHARDS = 4  # Keep the same leaves and pairings at world sizes 1, 2 and 4.
_ROWS, _WIDTH = 32, 256


def pairwise(parts: Any) -> Any:
    """Sum adjacent rank pairs without changing the input precision."""
    if len(parts) not in (1, 2, 4):
        raise ValueError("expected one, two or four contiguous shards")
    while len(parts) > 1:
        parts = parts[::2] + parts[1::2]
    return parts[0]


def ring(mx: Any) -> Any:
    """Allow a standalone control, but never substitute one rank for a launched ring."""
    launched = "MLX_HOSTFILE" in os.environ or "MLX_RANK" in os.environ
    group = mx.distributed.init(strict=launched, backend="ring")
    if group.size() not in (1, 2, 4):
        raise ValueError("the ring study supports 1, 2 or 4 ranks")
    if launched and (group.size() == 1 or str(group.rank()) != os.environ.get("MLX_RANK")):
        raise RuntimeError("invalid MLX ring membership. Run the single-rank control directly")
    return group


def fixed_sum(mx: Any, group: Any, local: Any) -> Any:
    """Gather rank-major partials and apply the same tree at each batch position."""
    if group.size() == 1:
        return local
    gathered = mx.distributed.all_gather(local, group=group)
    return pairwise(gathered.reshape(group.size(), *local.shape))


def _differences(actual: Any, expected: Any) -> int:
    x, y = np.asarray(actual), np.asarray(expected)
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("reduction output shape or precision changed")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite reduction")
    words = np.uint16 if x.dtype == np.float16 else np.uint32
    return int(np.count_nonzero(x.view(words) != y.view(words)))


def require_all(mx: Any, group: Any, valid: bool, reason: str) -> None:
    """Fail together before any rank advances to a different collective."""
    flag = mx.array(int(not valid), dtype=mx.int32)
    failed = mx.distributed.all_sum(flag, group=group).item()
    if failed:
        raise RuntimeError(f"{reason} on {failed} rank(s)")


def _observe(local: Any, reduce: Callable[[Any], Any]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Finish every lazy reduction before validating any one rank's results."""
    batch = np.asarray(reduce(local))
    rows = (0, len(local) // 2, len(local) - 1)
    return batch, {i: np.asarray(reduce(local[i : i + 1])) for i in rows}


def compare(batch: np.ndarray, solo: dict[int, np.ndarray], expected: np.ndarray) -> dict[str, int]:
    reference = _differences(batch, expected)
    changes = sum(_differences(batch[i : i + 1], row) for i, row in solo.items())
    return {"changed_vs_solo": changes, "changed_vs_four_shards": reference}


def inputs(rank: int, size: int, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate the same partial products on every host without exchanging model data."""
    rng = np.random.default_rng(255)
    parts = rng.standard_normal((_SHARDS, _ROWS, _WIDTH)).astype(dtype)
    a, b, c, d = parts
    local = pairwise(parts.reshape(size, -1, _ROWS, _WIDTH)[rank])
    return local, (a + b) + (c + d)


def measure(*, repeats: int) -> dict[str, Any] | None:
    """Time just the collective on resident inputs. Only rank zero publishes results."""
    if repeats < 1:
        raise ValueError("--repeats must be >= 1")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"the MLX ring study requires Metal: {reason}")
    mx = import_module("mlx.core")
    group = ring(mx)
    rows = run_rank(mx, group, repeats)
    if group.rank():
        return None
    return {
        "op": "all_sum",
        "mlx": metadata.version("mlx"),
        "device": mx.device_info(mx.gpu)["device_name"],
        "world_size": group.size(),
        "rows": _ROWS,
        "width": _WIDTH,
        "solo_words": 3 * _WIDTH,
        "cases": rows,
    }


def run_rank(mx: Any, group: Any, repeats: int) -> list[dict[str, Any]]:
    """Run identical collectives on every rank and propagate any fixed-tree mismatch."""

    def stock(x: Any) -> Any:
        return mx.distributed.all_sum(x, group=group)

    def fixed(x: Any) -> Any:
        return fixed_sum(mx, group, x)

    rows = []
    for dtype in ("float16", "float32"):
        values, expected = inputs(group.rank(), group.size(), dtype)
        local = mx.array(values)
        baseline = _observe(local, stock)
        candidate = _observe(local, fixed)
        try:
            native = compare(*baseline, expected)
            ordered = compare(*candidate, expected)
        except ValueError as exc:
            require_all(mx, group, False, str(exc))
            raise
        require_all(mx, group, not any(ordered.values()), f"fixed {dtype} reduction differed")
        timing = measure_group(
            [lambda x=local: stock(x)],
            [lambda x=local: fixed(x)],
            evaluate=mx.eval,
            synchronize=mx.synchronize,
            repeats=repeats,
        )
        rows.append(
            {
                "dtype": dtype,
                "native": native,
                "fixed": ordered,
                "native_ms": timing.stock_ms,
                "fixed_ms": timing.fixed_ms,
                "median_ratio": timing.median_ratio,
            }
        )
    return rows
