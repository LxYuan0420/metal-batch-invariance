"""Compare MLA, paged attention and recurrent decode across physical batch layouts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from importlib import import_module, metadata
from itertools import product
from pathlib import Path
from typing import Any

from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.microbench.paged_native import NativeDecodeUnavailable
from mbi.microbench.paired import measure_group

_HEADS, _KV_HEADS, _DIM = 16, 2, 128
_BLOCK = 16
_BATCH = 8
# The native MLA planner rounds each span up to at least four 8-token tiles.
_MLA_SPAN = 32
_MLA_RANK, _ROPE = 512, 64
# Use the original QK geometry for scaling before the latent projection.
_MLA_SCALE = (128 + _ROPE) ** -0.5
_TIMING_PAIRS = 30
_EXPANDED_HEAD_GROUP = 8  # Separate GDN projections with more value heads than key heads.
_Run = Callable[[], Any]


def fixed_mla_plan(ops: Any, lengths: list[int], heads: int) -> Any:
    """Keep a 32-token split span for one decode token per request.

    The native override specifies a split count for the longest request.
    Leave allocation limits to the planner and verify the compact schedule.
    """
    if not lengths or min(lengths) < 1:
        raise ValueError("MLA decode requires positive visible lengths")
    parts = [(length + _MLA_SPAN - 1) // _MLA_SPAN for length in lengths]
    splits = max(parts)
    plan = ops.mla_decode_plan(lengths, list(range(len(lengths) + 1)), heads, splits)
    if plan.scratch_slots != (sum(parts) if splits > 1 else 0):
        raise RuntimeError("unexpected MLA split layout")
    return plan


def _changes(mx: Any, x: Any, reference: Any) -> int:
    if x.shape != reference.shape or x.dtype != reference.dtype:
        raise ValueError("output layout changed with batch size")
    if not mx.all(mx.isfinite(x) & mx.isfinite(reference)).item():
        raise ValueError("non-finite output")
    words = mx.uint32 if x.dtype == mx.float32 else mx.uint16
    return mx.sum(x.view(words) != reference.view(words)).item()


def _sample(mx: Any, shape: tuple[int, ...], dtype: Any, seed: int) -> Any:
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def _orders() -> Iterator[tuple[int, list[int]]]:
    """Put the same request in the first and last slot of each batch."""
    for batch in (2, _BATCH):
        yield 0, list(range(batch))
        yield batch - 1, list(reversed(range(batch)))


def _attention(mx: Any, metal: Any, dtype: Any, *, mla: bool) -> Iterator[dict[str, Any]]:
    """Keep the target data fixed while changing its neighbors and physical slot."""
    ops = metal.get_ops()
    capacity = 8192 if mla else 16384
    width = capacity // _BLOCK
    pages = _BATCH * width
    tables = mx.arange(pages, dtype=mx.int32).reshape(_BATCH, width)
    if mla:
        latent = _sample(mx, (pages, _BLOCK, _MLA_RANK + _ROPE), dtype, 254)
        q = _sample(mx, (_BATCH, _HEADS, _MLA_RANK), dtype, 255)
        rope = _sample(mx, (_BATCH, _HEADS, _ROPE), dtype, 256)
    else:
        q = _sample(mx, (_BATCH, _HEADS, _DIM), dtype, 255)
        k = _sample(mx, (pages, _BLOCK, _KV_HEADS, _DIM), dtype, 256)
        v = _sample(mx, k.shape, dtype, 257)

    def calls(order: list[int], lengths: list[int], window: int | None) -> tuple[_Run, _Run]:
        index = mx.array(order)
        query, ids = mx.contiguous(q[index]), mx.contiguous(tables[index])
        offsets = list(range(len(order) + 1))
        if mla:
            pe = mx.contiguous(rope[index])
            native = ops.mla_decode_plan(lengths, offsets, _HEADS)
            fixed = fixed_mla_plan(ops, lengths, _HEADS)

            def run(plan: Any) -> Any:
                return metal.metal_mla_paged_attention(
                    query, pe, latent, ids, plan, scale=_MLA_SCALE
                )

            return lambda: run(native), lambda: run(fixed)

        bound = max(lengths)
        lens, cu = mx.array(lengths), mx.array(offsets)
        plan = ops.gqa_decode_length_plan(lengths)
        scale = _DIM**-0.5

        def stock() -> Any:
            return ops.paged_attention_primitive(
                query,
                k,
                v,
                _KV_HEADS,
                scale,
                0.0,
                ids,
                lens,
                cu,
                _BLOCK,
                bound,
                window if window is not None else -1,
                num_decode_requests=len(order),
                num_decode_tokens=len(order),
                max_decode_context_len=bound,
                gqa_length_plan=plan,
            )

        return stock, lambda: fixed_paged_decode(
            query, k, v, ids, lens, max_context_len=bound, scale=scale, sliding_window=window
        )

    targets = (31, 32, 33, 63, 64, 128, 129, 512, 513, 2048, capacity)
    windows = (None,) if mla else (None, 256, 4096)
    for window, target in product(windows, targets):
        solo, locked = calls([0], [target], window)
        native_ref, fixed_ref = solo()[0], locked()[0]
        solo_change = _changes(mx, fixed_ref, native_ref)
        neighbors = sorted({target, min(capacity, target + 1), capacity})
        for neighbor, (slot, order) in product(neighbors, _orders()):
            batch = len(order)
            lengths = [target if i == 0 else neighbor for i in order]
            native, fixed = calls(order, lengths, window)
            row = {
                "operator": "mla" if mla else ("sliding" if window else "full"),
                "dtype": str(dtype),
                "window": window,
                "target": target,
                "neighbor": neighbor,
                "batch": batch,
                "slot": slot,
                "native": _changes(mx, native()[slot], native_ref),
                "fixed": _changes(mx, fixed()[slot], fixed_ref),
                "solo_change": solo_change,
            }
            if target == capacity and batch == 2 and slot == 0:
                timing = measure_group(
                    [native],
                    [fixed],
                    evaluate=mx.eval,
                    synchronize=mx.synchronize,
                    repeats=_TIMING_PAIRS,
                )
                row["paired_ratio"] = timing.median_ratio
            yield row


def _state(mx: Any, ops: Any, dtype: Any, steps: int) -> Iterator[dict[str, Any]]:
    """Follow both GDN state handles through a sequence of in-place updates."""
    heads, values, dim = 2, 4, 128
    channels = (2 * heads + values) * dim
    x = _sample(mx, (steps, _BATCH, channels), dtype, 261)
    weights = _sample(mx, (channels, 4), dtype, 262)
    q = _sample(mx, (steps, _BATCH, heads, dim), dtype, 263) / dim**0.5
    k = _sample(mx, q.shape, dtype, 264) / dim**0.5
    v = _sample(mx, (steps, _BATCH, values, dim), dtype, 265)
    g = mx.sigmoid(_sample(mx, (steps, _BATCH, values), mx.float32, 266))
    beta = mx.sigmoid(_sample(mx, g.shape, dtype, 267))

    def run(order: list[int]) -> tuple[Any, ...]:
        # Independent pools for every run. The final slot stays idle.
        conv = mx.zeros((_BATCH + 1, 3, channels), dtype=dtype)
        state = mx.zeros((_BATCH + 1, values, dim, dim), dtype=mx.float32)
        slots = mx.arange(len(order), dtype=mx.int32)
        indices = mx.array(order)
        mx.eval(conv, state)
        slot = order.index(0)
        convolutions, outputs = [], []
        for t in range(steps):
            y, conv = ops.gdn_conv1d_update(x[t, indices], conv, weights, slots)
            z, state = ops.gdn_recurrent_decode_update(
                q[t, indices],
                k[t, indices],
                v[t, indices],
                g[t, indices],
                beta[t, indices],
                state,
                slots,
                _EXPANDED_HEAD_GROUP,
            )
            convolutions.append(y[slot])
            outputs.append(z[slot])
        mx.eval(conv, state)
        if mx.any(conv[-1] != 0).item() or mx.any(state[-1] != 0).item():
            raise ValueError("GDN modified an idle slot")
        if not mx.any(conv[slot] != 0).item() or not mx.any(state[slot] != 0).item():
            raise ValueError("GDN did not update the target state")
        return mx.stack(convolutions), conv[slot], mx.stack(outputs), state[slot]

    solo = run([0])
    for slot, order in _orders():
        current = run(order)
        for name, actual, expected in zip(
            ("conv", "conv_state", "recurrent", "recurrent_state"), current, solo, strict=True
        ):
            yield {
                "operator": name,
                "dtype": str(dtype),
                "steps": steps,
                "batch": len(order),
                "slot": slot,
                "native": _changes(mx, actual, expected),
            }


def open_metal() -> Any:
    """Require the compact MLA plan API, absent from the 0.34.0 extension."""
    metal = import_module("vllm_metal.metal")
    ops = metal.get_ops()
    for name in ("mla_decode_plan", "gdn_conv1d_update", "gdn_recurrent_decode_update"):
        if not callable(getattr(ops, name, None)):
            raise NativeDecodeUnavailable(
                f"vLLM-Metal lacks {name}. See docs/reference/backend-support.md"
            )
    return metal


def measure() -> list[dict[str, Any]]:
    """Report native and fixed changes relative to the solo output for each schedule."""
    mx = import_module("mlx.core")
    metal = open_metal()
    rows = []
    for dtype in (mx.float16, mx.bfloat16):
        for mla in (True, False):
            rows.extend(_attention(mx, metal, dtype, mla=mla))
        for steps in (1, 16):
            rows.extend(_state(mx, metal.get_ops(), dtype, steps))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/attention-variants.json"))
    args = parser.parse_args()
    try:
        rows = measure()
    except (ModuleNotFoundError, NativeDecodeUnavailable) as exc:
        parser.error(f"{exc}. Use a vLLM-Metal environment with native MLA and GDN support.")
    mx = import_module("mlx.core")
    data = {
        "device": mx.device_info(mx.gpu)["device_name"],
        "mlx": metadata.version("mlx"),
        "installed_vllm_metal": import_module("vllm_metal").__version__,
        "cases": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name in sorted({r["operator"] for r in rows}):
        cases = [r for r in rows if r["operator"] == name]
        native = sum(r["native"] != 0 for r in cases)
        verdict = f"native {native}/{len(cases)} changed"
        if "fixed" in cases[0]:
            fixed = sum(r["fixed"] != 0 for r in cases)
            verdict += f", fixed {fixed}/{len(cases)} changed"
        print(name, verdict)
    if any(r.get("fixed", r["native"]) for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
