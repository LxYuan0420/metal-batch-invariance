"""Compare native and fixed-partition attention on the same compressed cache."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import partial
from importlib import import_module, metadata
from pathlib import Path
from statistics import median
from typing import Any

from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.kernels.turboquant import TurboQuantCache, fixed_turboquant_decode
from mbi.microbench.paired import measure_group

_HEADS, _KV_HEADS, _DIM, _BLOCK = 16, 2, 128, 16
_SCALE = _DIM**-0.5
_TARGET = 128  # Last token before the native single-partition boundary on M2 Max.
_TIMED_PAIRS = 30


def _write(
    mx: Any, ops: Any, tq: Any, k: Any, v: Any, mode: str, bits: int, *, block: int = _BLOCK
) -> TurboQuantCache:
    """Write the target first, with or without the second request."""
    params = tq.QUANT_PARAMS[mode]
    slots = mx.arange(len(k), dtype=mx.int64)
    _, heads, dim = k.shape
    pages = -(-len(k) // block)

    def cache(width: int, dtype: Any) -> Any:
        return mx.zeros((pages, block, heads, width), dtype=dtype)

    return TurboQuantCache(
        *ops.tq_encode(
            k,
            v,
            cache(tq.packed_dim(dim, params["bits"]), params["dtype"]),
            cache(tq.packed_dim(dim, bits), mx.uint8),
            *(cache(dim // params["block_size"], mx.float16) for _ in range(3)),
            slots,
            tq.get_v_centroids(bits),
            bits,
            params["bits"],
            params["signed"],
        )
    )


def _native(
    cache: TurboQuantCache,
    mode: str,
    bits: int,
    q: Any,
    tables: list[list[int]],
    lengths: list[int],
) -> Any:
    """Use the production TurboQuant primitive and its batch length plan."""
    mx = import_module("mlx.core")
    tq = import_module("vllm_metal.attention.caches.turboquant")
    ops = import_module("vllm_metal.metal").get_ops()
    count = len(lengths)
    # vLLM-Metal 0.34.0 routes compressed caches through the shared operator.
    decode = getattr(ops, "turboquant_paged_attention_primitive", None)
    if decode is None:
        decode = partial(ops.paged_attention_primitive, use_turboquant=True)
    return decode(
        q,
        cache.keys,
        cache.values,
        _KV_HEADS,
        _SCALE,
        0.0,
        mx.array(tables),
        mx.array(lengths),
        mx.arange(count + 1, dtype=mx.int32),
        _BLOCK,
        max(lengths),
        -1,
        cache.key_scales,
        cache.value_scales,
        cache.key_zeros,
        tq.get_v_centroids(bits),
        quant_type=mode,
        v_bits=bits,
        num_decode_requests=count,
        num_decode_tokens=count,
        max_decode_context_len=max(lengths),
        gqa_length_plan=ops.gqa_decode_length_plan(lengths),
    )


def measure(
    dtype: str, mode: str, bits: int, *, target: int = _TARGET, pairs: int = 0
) -> dict[str, Any]:
    """Move one request between slots and change only the neighbor's visible length."""
    mx = import_module("mlx.core")
    tq = import_module("vllm_metal.attention.caches.turboquant")
    ops = import_module("vllm_metal.metal").get_ops()
    if target <= 0 or target % _BLOCK:
        raise ValueError("the target must fill a positive number of pages")
    split = target // _BLOCK
    shape = (2 * target + 1, _KV_HEADS, _DIM)

    def sample(shape: tuple[int, ...], seed: int) -> Any:
        return mx.random.normal(shape, key=mx.random.key(seed)).astype(getattr(mx, dtype))

    k, v = sample(shape, 214), sample(shape, 215)
    query = sample((2, _HEADS, _DIM), 216)
    solo = _write(mx, ops, tq, k[:target], v[:target], mode, bits)
    cache = _write(mx, ops, tq, k, v, mode, bits)
    mx.eval(*solo, *cache, query)
    for name, one, both in zip(TurboQuantCache._fields, solo, cache, strict=True):
        if not mx.array_equal(one.view(mx.uint8), both[:split].view(mx.uint8)).item():
            raise ValueError(f"packed {name} changed with a neighbor")

    def calls(order: list[int], extra: int) -> tuple[Any, Any]:
        lengths = [target + i * extra for i in order]
        width = split + extra
        tables = [list(range(i * split, i * split + width)) for i in order]
        q = mx.contiguous(query[mx.array(order)])
        mx.eval(q)
        args = cache, mode, bits, q, tables, lengths
        return partial(_native, *args), partial(fixed_turboquant_decode, *args, scale=_SCALE)

    native, fixed = calls([0], 0)
    reference = native()[0], fixed()[0]
    _, long_fixed = calls([1], 1)
    long_reference = long_fixed()[0]
    layout = (split, _BLOCK, _KV_HEADS, _DIM)
    uncompressed = fixed_paged_decode(
        query[:1],
        k[:target].reshape(layout),
        v[:target].reshape(layout),
        mx.arange(split, dtype=mx.int32)[None],
        mx.array([target]),
        max_context_len=target,
        scale=_SCALE,
    )[0]

    def rmse(output: Any, expected: Any) -> float:
        error = output.astype(mx.float32) - expected.astype(mx.float32)
        return mx.sqrt(mx.mean(error * error)).item()

    def differences(output: Any, expected: Any) -> int:
        if not mx.all(mx.isfinite(output)).item():
            raise ValueError("non-finite attention output")
        return mx.sum(output.view(mx.uint16) != expected.view(mx.uint16)).item()

    results = {
        "dtype": dtype,
        "keys": mode,
        "value_bits": bits,
        "native_rmse": rmse(reference[0], uncompressed),
        "fixed_rmse": rmse(reference[1], uncompressed),
        "fixed_vs_native_rmse": rmse(reference[1], reference[0]),
    }
    for name, order, extra in (("control", [0, 1], 0), ("first", [0, 1], 1), ("last", [1, 0], 1)):
        native, fixed = calls(order, extra)
        slot = order.index(0)
        decoded = fixed()
        if extra and differences(decoded[order.index(1)], long_reference):
            raise ValueError(f"long request changed in {name} batch")
        results[name] = {
            "native": differences(native()[slot], reference[0]),
            "fixed": differences(decoded[slot], reference[1]),
        }
    if pairs:
        native, fixed = calls([0, 1], 1)
        timing = measure_group(
            [native], [fixed], evaluate=mx.eval, synchronize=mx.synchronize, repeats=pairs
        )
        results["timing"] = asdict(timing)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/turboquant.json"))
    args = parser.parse_args()
    try:
        mx = import_module("mlx.core")
        tq = import_module("vllm_metal.attention.caches.turboquant")
        import_module("vllm_metal.attention.caches.turboquant_materialize")
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Use a vLLM-Metal environment with native TurboQuant support.")
    rows = []
    for dtype in ("float16", "bfloat16"):
        for mode in tq.QUANT_PARAMS:
            for value in tq.V_QUANT_PARAMS.values():
                bits = value["bits"]
                pairs = _TIMED_PAIRS if mode == "q8_0" and bits == 3 else 0
                row = measure(dtype, mode, bits, pairs=pairs)
                rows.append(row)
                if pairs:
                    timing = row["timing"]
                    print(
                        f"{dtype} q8_0/3 median ms  native {median(timing['stock_ms']):.3f}, "
                        f"fixed {median(timing['fixed_ms']):.3f}"
                    )
    data = {
        "device": mx.device_info(mx.gpu)["device_name"],
        "mlx": metadata.version("mlx"),
        "installed_vllm_metal": import_module("vllm_metal").__version__,
        "target": _TARGET,
        "cases": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} cache cases in {args.out}")
    for key in ("control", "first", "last"):
        native = sum(row[key]["native"] != 0 for row in rows)
        fixed = sum(row[key]["fixed"] != 0 for row in rows)
        print(f"{key}  native {native}, fixed {fixed} changed")
        if fixed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
