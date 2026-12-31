"""Repeat the paired timing grids for the two MLX Metal dispatch proposals."""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from importlib import import_module
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from mbi.kernels.metal_ops import locked_matmul
from mbi.microbench.paired import measure_pair

SOURCE = "7666ea5718970a65111a454d6d8319868af4b0ea"
FLAGS = {"qmm": "MLX_METAL_INVARIANT_QMM", "dense": "MLX_METAL_INVARIANT_MATMUL"}
ROWS = (1, 14, 32, 256)
QUANT = ((2048, 2048), (4096, 4096), (4096, 11008))
DENSE = ((512, 512), (2048, 2048), (4096, 4096), (513, 127))
INPUT_SEED, WEIGHT_SEED = 179, 180
REPEATS = 7


def _series(
    mx: Any, flag: str, k: int, n: int, dtype: Any, bits: int | None, group: int | None
) -> Iterator[dict[str, Any]]:
    """Reuse resident inputs and compare each sampled slot to its own one-row call."""
    x = mx.random.normal((max(ROWS), k), key=mx.random.key(INPUT_SEED)).astype(dtype)
    w = mx.random.normal((n, k), key=mx.random.key(WEIGHT_SEED)).astype(dtype)
    if bits is not None:
        packed = mx.quantize(w, bits=bits, group_size=group)
        mx.eval(x, *packed)
        del w

        def project(t: Any) -> Any:
            return mx.quantized_matmul(t, *packed, bits=bits, group_size=group)

    else:
        weight = w.T
        mx.eval(x, weight)

        def project(t: Any) -> Any:
            return t @ weight

    def words(t: Any) -> np.ndarray:
        return np.asarray(project(t).view(mx.uint16)).copy()

    def time_call(batch: Any, reference: Callable[[Any], Any]) -> dict[str, Any]:
        @contextmanager
        def prepare(enabled: bool) -> Generator[Callable[[], None]]:
            with mx.config.scoped_update(**{flag: int(enabled)}):
                yield lambda: mx.eval((project if enabled else reference)(batch))

        pair = measure_pair(prepare, repeats=REPEATS, synchronize=mx.synchronize)
        return {
            "stock_ms" if reference is project else "locked_ms": pair.stock_ms,
            "fixed_ms": pair.fixed_ms,
            "median_ratio": pair.median_ratio,
        }

    slots = {m: sorted({0, m // 2, m - 1}) for m in ROWS}
    indices = sorted({i for group_slots in slots.values() for i in group_slots})
    with mx.config.scoped_update(**{flag: 1}):
        solo = {i: words(x[i : i + 1])[0] for i in indices}
    with mx.config.scoped_update(**{flag: 0}):
        default = {i: words(x[i : i + 1])[0] for i in indices}

    for m, sampled in slots.items():
        batch = x[:m]
        mx.eval(batch)
        with mx.config.scoped_update(**{flag: 1}):
            result = words(batch)
            if any(not np.array_equal(result[i], solo[i]) for i in sampled):
                raise ValueError(f"fixed row changed at {k=} {n=} {m=} {bits=} {group=} {dtype=}")
        with mx.config.scoped_update(**{flag: 0}):
            stock = words(batch)
        row = dict(
            k=k,
            n=n,
            m=m,
            dtype=str(dtype).split(".")[-1],
            bits=bits,
            group=group,
            slots=sampled,
            stock_changed=sum(int(np.count_nonzero(stock[i] != default[i])) for i in sampled),
            fixed_changed=0,
            **time_call(batch, project),
        )
        if bits is None:
            row["against_locked"] = time_call(batch, lambda t: locked_matmul(t, weight))
        yield row


def dispatch_setup(description: str | None) -> tuple[argparse.Namespace, Any, dict[str, Any]]:
    """Check the requested dispatch build and record its timing environment."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("kind", choices=FLAGS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    mx = import_module("mlx.core")
    flag = FLAGS[args.kind]
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        parser.error("the timing grid requires Metal as the default device")
    if SOURCE[:7] not in mx.__version__ or mx.config.get(flag, 0) != 0:
        parser.error(f"load the patched MLX build at {SOURCE} and unset {flag}")
    info = mx.device_info()
    runtime = dict(
        source=SOURCE,
        mlx=mx.__version__,
        numpy=np.__version__,
        chip=info["device_name"],
        arch=info["architecture"],
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
        flag=flag,
        repeats=REPEATS,
    )
    return args, mx, runtime


def main() -> None:
    args, mx, runtime = dispatch_setup(__doc__)
    flag = FLAGS[args.kind]
    quant = args.kind == "qmm"
    formats = list(product((4, 8), (32, 64, 128))) if quant else [(None, None)]
    rows = []
    for (k, n), dtype, (bits, group) in product(
        QUANT if quant else DENSE, (mx.float16, mx.bfloat16), formats
    ):
        rows.extend(_series(mx, flag, k, n, dtype, bits, group))
        mx.clear_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(dict(runtime=runtime, rows=rows), out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
