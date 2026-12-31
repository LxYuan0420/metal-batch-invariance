"""Compare grouped and one-row LoRA projections with the base output held fixed."""

from __future__ import annotations

import argparse
import json
import random
from importlib import import_module, metadata
from pathlib import Path
from statistics import median
from typing import Any

from mbi.microbench.paired import measure_group

_WIDTH = 896  # Qwen2.5-0.5B output projection.
_ROWS = 64
_RANKS = (16, 8)
_PAIRS = 30


def fixed_linear(
    y: Any,
    x: Any,
    a: Any,
    b: Any,
    slots: Any,
    scale: float,
    ranks: list[int] | None,
) -> Any:
    """Apply one zero-padded MLX adapter per token. Slot -1 leaves the base row alone."""
    if slots.shape != (len(x),) or len(y) != len(x):
        raise ValueError("LoRA routing requires one slot per input and output row")
    mx = import_module("mlx.core")
    # Every product has one input row regardless of the adapter's popularity.
    indices = mx.maximum(slots, 0)
    hidden = mx.gather_mm(x[:, None, :], a.swapaxes(1, 2), rhs_indices=indices)
    delta = mx.gather_mm(hidden, b.swapaxes(1, 2), rhs_indices=indices)[:, 0, :]
    active = slots >= 0
    if ranks is not None:
        active = active & (mx.array(ranks)[indices] > 0)
    # Adding zero would change the sign bit of an unadapted negative zero.
    return mx.where(active[:, None], y + (delta * scale).astype(y.dtype), y)


def fixed_mapping(max_loras: int) -> Any:
    """Use the plugin's ID mapping and adapters, changing only text linear projections."""
    lora = import_module("vllm_metal.v1.lora")
    if not hasattr(lora.PunicaWrapperMLX, "token_slots"):
        raise ImportError("requires PunicaWrapperMLX.token_slots (tested on 31d4205a)")

    class RowMapping(lora.PunicaWrapperMLX):
        def add_lora_linear(
            self,
            y: Any,
            x: Any,
            lora_a_stacked: Any,
            lora_b_stacked: Any,
            scale: float,
            lora_ranks: list[int] | None = None,
        ) -> Any:
            if self.no_lora:
                return y
            return fixed_linear(
                y, x, lora_a_stacked, lora_b_stacked, self.token_slots, scale, lora_ranks
            )

    return RowMapping(max_loras=max_loras)


def measure(dtype: str) -> list[dict[str, Any]]:
    """Compare every token to its own solo projection, including unadapted tokens."""
    mx = import_module("mlx.core")
    lora = import_module("vllm_metal.v1.lora")
    fixed = fixed_mapping(len(_RANKS))
    native = lora.PunicaWrapperMLX(max_loras=len(_RANKS))
    precision = getattr(mx, dtype)
    rank = max(_RANKS)
    ranks = list(_RANKS)

    def sample(seed: int, shape: tuple[int, ...], scale: float = 1.0) -> Any:
        values = mx.random.normal(shape, key=mx.random.key(seed))
        return (values * scale).astype(precision)

    x = sample(0, (_ROWS, _WIDTH))
    a = sample(1, (len(ranks), rank, _WIDTH), _WIDTH**-0.5)
    b = sample(2, (len(ranks), _WIDTH, rank), rank**-0.5)
    y = sample(3, x.shape)
    for slot, size in enumerate(ranks):
        a[slot, size:] = 0
        b[slot, :, size:] = 0
    mx.eval(x, y, a, b)

    def route(ids: tuple[int, ...]) -> None:
        mapping = lora.LoRAMapping(ids, ids)
        for wrapper in (native, fixed):
            wrapper.update_metadata(mapping, [1, 2])

    def apply(wrapper: Any, start: int = 0, end: int = _ROWS) -> Any:
        return wrapper.add_lora_linear(y[start:end], x[start:end], a, b, 1.0, ranks)

    def changes(out: Any, expected: Any) -> int:
        if not mx.all(mx.isfinite(out) & mx.isfinite(expected)).item():
            raise ValueError("non-finite projection")
        return mx.sum(out.view(mx.uint16) != expected.view(mx.uint16)).item()

    rng = random.Random(252)
    layouts = {
        "same": (1,) * _ROWS,
        "unique_target": (1,) + (2,) * (_ROWS - 1),
        "grouped": (1,) * (_ROWS // 2) + (2,) * (_ROWS // 2),
        "alternating": (1, 2) * (_ROWS // 2),
        "mixed": (1, *(rng.randrange(3) for _ in range(_ROWS - 1))),
    }
    rows = []
    for layout, ids in layouts.items():
        solo = ([], [])
        for i, adapter in enumerate(ids):
            route((adapter,))
            for results, wrapper in zip(solo, (native, fixed), strict=True):
                results.append(apply(wrapper, i, i + 1))
        stock_ref, fixed_ref = (mx.concatenate(outputs) for outputs in solo)
        route(ids)
        stock_out, fixed_out = apply(native), apply(fixed)
        mx.eval(stock_ref, fixed_ref, stock_out, fixed_out)
        cost = measure_group(
            [lambda: apply(native)],
            [lambda: apply(fixed)],
            evaluate=mx.eval,
            synchronize=mx.synchronize,
            repeats=_PAIRS,
        )
        rows.append(
            {
                "dtype": dtype,
                "layout": layout,
                "adapter_ids": ids,
                "native": changes(stock_out, stock_ref),
                "fixed": changes(fixed_out, fixed_ref),
                "target_native": changes(stock_out[0], stock_ref[0]),
                "solo_change": changes(fixed_ref, stock_ref),
                "native_ms": median(cost.stock_ms),
                "fixed_ms": median(cost.fixed_ms),
                "paired_ratio": cost.median_ratio,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/lora.json"))
    args = parser.parse_args()
    try:
        rows = [row for dtype in ("float16", "bfloat16") for row in measure(dtype)]
    except ImportError as exc:
        parser.error(f"{exc}. Run in a vLLM-Metal environment.")
    mx = import_module("mlx.core")
    data = {
        "device": mx.device_info(mx.gpu)["device_name"],
        "mlx": metadata.version("mlx"),
        "installed_vllm_metal": import_module("vllm_metal").__version__,
        "width": _WIDTH,
        "ranks": _RANKS,
        "cases": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        print(
            f"{row['dtype']} {row['layout']}  changed words: native {row['native']}, "
            f"fixed {row['fixed']}, solo change {row['solo_change']}  "
            f"fixed/native time {row['paired_ratio']:.2f}x"
        )
    if any(row["fixed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
