"""Time one SGD step with the matching MLX Metal dispatch patch off and on."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from statistics import median
from typing import Any

from examples.bench_mlx_dispatch import FLAGS, INPUT_SEED, REPEATS, WEIGHT_SEED, dispatch_setup
from mbi.microbench.paired import measure_pair

ROWS = (1, 32, 256)
WIDTH, RANK = 4096, 16
BITS, GROUP = 4, 64
LEARNING_RATE = 0.1
DOWN_SEED, UP_SEED, TARGET_SEED = 181, 182, 183


def _measure(mx: Any, kind: str, m: int) -> dict[str, Any]:
    """Start every step from the same resident inputs and trainable parameters."""
    flag = FLAGS[kind]
    x = mx.random.normal((m, WIDTH), key=mx.random.key(INPUT_SEED)).astype(mx.float16)
    target = mx.random.normal((m, WIDTH), dtype=mx.float32, key=mx.random.key(TARGET_SEED))

    def weight(inputs: int, outputs: int, seed: int) -> Any:
        w = mx.random.normal((outputs, inputs), key=mx.random.key(seed))
        return (w / math.sqrt(inputs)).astype(mx.float16)

    base = weight(WIDTH, WIDTH, WEIGHT_SEED)
    params: tuple[Any, ...]
    if kind == "qmm":
        packed = mx.quantize(base, bits=BITS, group_size=GROUP)
        mx.eval(*packed)
        del base
        params = (weight(WIDTH, RANK, DOWN_SEED), weight(RANK, WIDTH, UP_SEED))
    else:
        params = (base,)
    mx.eval(x, target, *params)

    def loss(weights: tuple[Any, ...]) -> Any:
        if kind == "qmm":
            # Train the input adapter so backprop goes through the frozen projection.
            down, up = weights
            adapted = x + (x @ down.T) @ up.T
            pred = mx.quantized_matmul(adapted, *packed, bits=BITS, group_size=GROUP)
        else:
            pred = x @ weights[0].T
        return mx.mean(mx.square(pred.astype(mx.float32) - target))

    loss_and_grad = mx.value_and_grad(loss)

    def step() -> tuple[Any, ...]:
        value, grads = loss_and_grad(params)
        updated = (w - LEARNING_RATE * g for w, g in zip(params, grads, strict=True))
        return value, *updated

    def check(enabled: bool) -> tuple[float, list[Any]]:
        with mx.config.scoped_update(**{flag: int(enabled)}):
            value, *updated = step()
            mx.eval(value, *updated)
            initial_loss = value.item()
            if not math.isfinite(initial_loss):
                raise ValueError(f"non-finite loss at {kind=} {m=} {enabled=}")
            for before, after in zip(params, updated, strict=True):
                if not mx.all(mx.isfinite(after)).item() or not mx.any(before != after).item():
                    raise ValueError(f"invalid SGD update at {kind=} {m=} {enabled=}")
            return initial_loss, updated

    @contextmanager
    def prepare(enabled: bool) -> Generator[Callable[[], None]]:
        with mx.config.scoped_update(**{flag: int(enabled)}):
            yield lambda: mx.eval(*step())

    stock_loss, stock_weights = check(False)
    fixed_loss, fixed_weights = check(True)
    update_changed = any(
        mx.any(a != b).item() for a, b in zip(stock_weights, fixed_weights, strict=True)
    )
    del stock_weights, fixed_weights
    pair = measure_pair(prepare, repeats=REPEATS, synchronize=mx.synchronize)
    print(
        f"{kind} M={m:3d}  off {median(pair.stock_ms):.3f} ms  "
        f"on {median(pair.fixed_ms):.3f} ms  paired ratio {pair.median_ratio:.3f}x"
    )
    return dict(
        m=m,
        stock_loss=stock_loss,
        fixed_loss=fixed_loss,
        update_changed=update_changed,
        stock_ms=pair.stock_ms,
        fixed_ms=pair.fixed_ms,
        median_ratio=pair.median_ratio,
    )


def main() -> None:
    args, mx, runtime = dispatch_setup(__doc__)
    workload = dict(
        kind=args.kind, width=WIDTH, dtype="float16", loss="float32 MSE", lr=LEARNING_RATE
    )
    if args.kind == "qmm":
        workload.update(bits=BITS, group=GROUP, input_adapter_rank=RANK)
    rows = [_measure(mx, args.kind, m) for m in ROWS]
    # Both patches share a version and MLX accepts unknown configuration keys.
    if not any(r["update_changed"] or r["stock_loss"] != r["fixed_loss"] for r in rows):
        raise SystemExit(
            f"No loss or update changed. Cannot verify {FLAGS[args.kind]}. "
            "Check the loaded MLX patch before reporting timings."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(
            dict(runtime=runtime, workload=workload, rows=rows), out, indent=2, allow_nan=False
        )
        out.write("\n")


if __name__ == "__main__":
    main()
