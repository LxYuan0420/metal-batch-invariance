"""Compare stock, fixed-row and solo-width projections across MLX weight formats."""

from __future__ import annotations

import argparse
import json
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

from mbi.backends.mlx_unpad import SoloQMM
from mbi.invariant.ops import project
from mbi.kernels.quantized import QMM_FORMATS
from mbi.manifest import apple_chip
from mbi.metal_probe import metal_status

# One full 32-row tile plus a tail. All group sizes divide the input width.
ROWS, INPUTS, OUTPUTS = 33, 256, 128
DTYPES = ("float16", "bfloat16")


def measure(mode: str, bits: int, group: int, dtype: str) -> dict[str, int]:
    """Count unequal 16-bit words across every row of one decode batch."""
    mx = import_module("mlx.core")
    nn = import_module("mlx.nn")
    precision = getattr(mx, dtype)
    x = mx.random.normal((ROWS, 1, INPUTS), key=mx.random.key(2)).astype(precision)
    w = mx.random.normal((OUTPUTS, INPUTS), key=mx.random.key(3)).astype(precision)
    high, low = mx.random.state[0].tolist()
    try:
        dense = nn.Linear(INPUTS, OUTPUTS, bias=False)
        dense.weight = w
        layer = nn.QuantizedLinear.from_linear(dense, group_size=group, bits=bits, mode=mode)
    finally:
        mx.random.seed((high << 32) | low)

    def words(values: Any) -> Any:
        if values.dtype != precision or values.shape != (ROWS, 1, OUTPUTS):
            raise ValueError("unexpected projection dtype or shape")
        if not mx.all(mx.isfinite(values)).item():
            raise ValueError("non-finite projection")
        return values.view(mx.uint16)

    native = words(mx.concatenate([layer(row[None]) for row in x]))
    fixed = words(mx.concatenate([project(layer, "qmm", row[None]) for row in x]))
    return {
        "stock": mx.sum(words(layer(x)) != native).item(),
        "qmm": mx.sum(words(project(layer, "qmm", x)) != fixed).item(),
        "solo_qmm": mx.sum(words(SoloQMM()(layer, x)) != native).item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/quant-formats.json"))
    args = parser.parse_args()
    available, reason = metal_status()
    if not available:
        parser.error(reason)
    rows: list[dict[str, Any]] = [
        {
            "mode": mode,
            "bits": bits,
            "group": group,
            **{dtype: measure(mode, bits, group, dtype) for dtype in DTYPES},
        }
        for mode, bits, group in QMM_FORMATS
    ]
    results = {
        "chip": apple_chip(),
        "mlx": metadata.version("mlx"),
        "shape": [ROWS, INPUTS, OUTPUTS],
        "formats": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} formats, {len(DTYPES)} activation types. Results in {args.out}")
    for op in ("stock", "qmm", "solo_qmm"):
        count = sum(row[dtype][op] for row in rows for dtype in DTYPES)
        print(f"{op}  {count} differing output words")
        if op != "stock" and count:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
