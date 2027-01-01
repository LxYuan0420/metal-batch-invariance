"""Compare dense, quantized and paged decode outputs across Metal devices."""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
import platform
import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from mbi.batch import slots_for
from mbi.kernels.metal_ops import locked_matmul, split_k_matmul
from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.kernels.solo_qmv import solo_qmv
from mbi.manifest import apple_chip
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits
from mbi.microbench.paged_decode import SEED, Geometry, make_inputs
from mbi.microbench.paired import measure_group
from mbi.microbench.runtime import collect_runtime
from mbi.spec_inputs import probe_batch

_DENSE = (32, 896, 896)  # M, K, N for a Qwen2.5-0.5B projection.
_DENSE_SEED = 262
_DECODE = (4, 513, 4, 2, 128, 16)  # B, tokens, query heads, KV heads, dim, page size.
_PROJECTIONS = {
    "dense.stock": operator.matmul,
    "dense.locked": locked_matmul,
    "dense.split_k": split_k_matmul,
}
_FIXED = "paged_decode.fixed"
_CANONICAL = "paged_decode.canonical"
_ATTENTION = (_FIXED, _CANONICAL)
_DENSE_PAIR = ("dense.stock", "dense.split_k")
_Calls = dict[str, Callable[[], Any]]
_VERSION = 3
_Q4 = ("q4.stock", "q4.solo_qmm")
_Q4_GROUP = 64
_PAIRS = 12  # Alternate the leading operation equally often.
_SLOTS = "0,mid,last"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _digest(*arrays: np.ndarray) -> str:
    """Hash logical C-order bytes in little-endian order, including the sign of zero."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return digest.hexdigest()


def _placements(
    mx: Any,
    op: str,
    shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    input_digest: str,
    run: Callable[[list[int]], Any],
) -> Iterator[dict[str, object]]:
    """Compare a single fixed probe against itself at each default slot."""

    def words(rows: list[int]) -> np.ndarray:
        output = run(rows)
        if output.shape != (len(rows), *output_shape) or output.dtype != mx.float16:
            raise ValueError(f"{op} returned unexpected shape or dtype")
        bits = np.asarray(output_bits(mx, output))
        if not np.isfinite(bits.view(np.float16)).all():
            raise ValueError(f"{op} returned non-finite values")
        return bits

    batch = shape[0]
    probe = batch - 1
    solo = words([probe])[0]
    for slot in slots_for(_SLOTS, batch):
        placed = words(probe_batch(probe, batch, slot))[slot]
        yield {
            "op": op,
            "dtype": "float16",
            "shape": shape,
            "slot": slot,
            "input_sha256": input_digest,
            "solo_sha256": _digest(solo),
            "batch_sha256": _digest(placed),
            "changed_words": int(np.count_nonzero(placed != solo)),
            "output_words": solo.size,
        }


def _dense(mx: Any, calls: _Calls | None) -> Iterator[dict[str, object]]:
    m, k, n = _DENSE
    rng = np.random.default_rng(_DENSE_SEED)
    x = rng.standard_normal((m, k), dtype=np.float32).astype(np.float16)
    weight = rng.standard_normal((n, k), dtype=np.float32).astype(np.float16)
    inputs = _digest(x, weight)
    right = mx.array(weight).T

    def project(op: Callable[[Any, Any], Any], rows: list[int]) -> Any:
        return op(mx.array(x[rows]), right)

    for name, op in _PROJECTIONS.items():
        yield from _placements(mx, name, _DENSE, (n,), inputs, partial(project, op))
    if calls is not None:
        left = mx.array(x)
        for name in _DENSE_PAIR:
            calls[name] = partial(_PROJECTIONS[name], left, right)


def _quantized(mx: Any) -> Iterator[dict[str, object]]:
    """Keep the packed Q4 weights identical even if the device quantizer changes."""
    m, k, n = _DENSE
    rng = np.random.default_rng(_DENSE_SEED)
    x = rng.standard_normal((m, k), dtype=np.float32).astype(np.float16)
    weight = rng.integers(0, 2**32, (n, k // 8), dtype=np.uint32)
    # FP16 affine groups centered near zero with different scales per group.
    scales = rng.uniform(0.01, 0.05, (n, k // _Q4_GROUP)).astype(np.float16)
    biases = -8 * scales
    digest = _digest(x, weight, scales, biases)
    packed = tuple(map(mx.array, (weight, scales, biases)))

    def project(control: bool, rows: list[int]) -> Any:
        inputs = mx.array(x[rows])
        # Both controls use the actual native singleton as the reference.
        if control and len(rows) > 1:
            return solo_qmv(inputs[:, None], *packed, group_size=_Q4_GROUP)[:, 0]
        return mx.quantized_matmul(inputs, *packed, bits=4, group_size=_Q4_GROUP)

    for name in _Q4:
        run = partial(project, name == _Q4[1])
        yield from _placements(mx, name, _DENSE, (n,), digest, run)


def _decode(mx: Any, calls: _Calls | None) -> Iterator[dict[str, object]]:
    batch, length, heads, kv_heads, dim, block = _DECODE
    query, key, value, tables = make_inputs(
        batch, length, block, Geometry(heads, kv_heads, dim), SEED
    )
    lengths = np.full(batch, length, dtype=np.int32)
    inputs = _digest(query, key, value, tables, lengths)
    keys, values = mx.array(key), mx.array(value)

    def prepare(rows: list[int]) -> partial[Any]:
        return partial(
            fixed_paged_decode,
            mx.array(query[rows]),
            keys,
            values,
            mx.array(tables[rows]),
            mx.array(lengths[rows]),
            max_context_len=length,
            scale=dim**-0.5,
        )

    def decode(canonical: bool, rows: list[int]) -> Any:
        return prepare(rows)(canonical_tree=canonical)

    for op in _ATTENTION:
        yield from _placements(
            mx, op, _DECODE, (heads, dim), inputs, partial(decode, op == _CANONICAL)
        )
    if calls is not None:
        fixed = prepare(list(range(batch)))
        calls[_FIXED] = fixed
        calls[_CANONICAL] = partial(fixed, canonical_tree=True)


def _print_timings(mx: Any, calls: _Calls) -> None:
    """Time only the full-batch operator calls after saving the deterministic capture."""
    print(f"\nMedian latency over {_PAIRS} alternating pairs with resident inputs.\n")
    print("| Baseline | Candidate | Batch | Baseline ms | Candidate ms | Paired candidate/base |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for (baseline, candidate), batch in ((_DENSE_PAIR, _DENSE[0]), (_ATTENTION, _DECODE[0])):
        samples = measure_group(
            [calls[baseline]],
            [calls[candidate]],
            evaluate=mx.eval,
            synchronize=mx.synchronize,
            repeats=_PAIRS,
        )
        print(
            f"| `{baseline}` | `{candidate}` | {batch} | {median(samples.stock_ms):.4f} | "
            f"{median(samples.fixed_ms):.4f} | {samples.median_ratio:.3f}\u00d7 |"
        )


@dataclass(frozen=True)
class Probe:
    """The same solo output is reused for three placements in slot order."""

    inputs: str
    solo: str
    batch: tuple[str, ...]
    changed: tuple[int, ...]
    words: int

    def matches(self, other: Probe) -> tuple[bool, ...]:
        """Compare solo, first, middle and last in that order."""
        if self.inputs != other.inputs:
            raise ValueError("input digests differ, cannot compare outputs")
        return tuple(
            x == y
            for x, y in zip((self.solo, *self.batch), (other.solo, *other.batch), strict=True)
        )


def probes(data: dict[str, Any]) -> dict[str, Probe]:
    """Check every expected placement before comparing output fingerprints."""
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] not in (1, 2, _VERSION)
    ):
        raise ValueError("expected a version 1, 2 or 3 chip capture")
    rows = data.get("probes")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected a list of probes")
    grouped: dict[str, Probe] = {}
    attention = (_FIXED,) if data["schema_version"] == 1 else _ATTENTION
    quantized = _Q4 if data["schema_version"] >= 3 else ()
    for op in (*_PROJECTIONS, *attention, *quantized):
        shape = _DECODE if op in _ATTENTION else _DENSE
        words = _DECODE[2] * _DECODE[4] if op in _ATTENTION else _DENSE[2]
        slots = slots_for(_SLOTS, shape[0])
        placements = [r for r in rows if r.get("op") == op]
        if any(type(r.get("slot")) is not int for r in placements):
            raise ValueError(f"{op} requires slots {slots}")
        placements.sort(key=lambda r: r["slot"])
        if tuple(r["slot"] for r in placements) != slots:
            raise ValueError(f"{op} requires slots {slots}")
        for row in placements:
            if (
                row.get("shape") != list(shape)
                or row.get("dtype") != "float16"
                or row.get("output_words") != words
            ):
                raise ValueError(f"{op} geometry or dtype differs")
            for field in ("input_sha256", "solo_sha256", "batch_sha256"):
                if not isinstance(row.get(field), str) or not _SHA256.fullmatch(row[field]):
                    raise ValueError(f"invalid {op} {field}")
            changed = row.get("changed_words")
            equal = row["solo_sha256"] == row["batch_sha256"]
            if type(changed) is not int or not 0 <= changed <= words or (changed == 0) != equal:
                raise ValueError(f"inconsistent {op} changed word count")
        if len({(r["input_sha256"], r["solo_sha256"]) for r in placements}) != 1:
            raise ValueError(f"{op} placements must share inputs and a solo reference")
        grouped[op] = Probe(
            placements[0]["input_sha256"],
            placements[0]["solo_sha256"],
            tuple(r["batch_sha256"] for r in placements),
            tuple(r["changed_words"] for r in placements),
            words,
        )
    if len(rows) != sum(len(p.batch) for p in grouped.values()):
        raise ValueError("unexpected operator")
    if _CANONICAL in grouped and grouped[_CANONICAL].inputs != grouped[_FIXED].inputs:
        raise ValueError("paged decode input digests differ between operators")
    if quantized:
        stock, control = (grouped[name] for name in quantized)
        if (stock.inputs, stock.solo) != (control.inputs, control.solo):
            raise ValueError("Q4 operators must share inputs and the native solo reference")
    return grouped


def _label(capture: dict[str, Any]) -> str:
    """Use the recorded hardware, even when comparing the files on another machine."""
    runtime = capture.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("expected a runtime object")
    chip = capture.get("chip") or runtime.get("device_name") or "unknown chip"
    system = capture.get("macos_version") or "unknown"
    version = runtime.get("mlx_version") or "unknown"
    if not all(isinstance(field, str) and field.isprintable() for field in (chip, system, version)):
        raise ValueError("invalid chip, macOS or MLX label")
    return f"{chip}  macOS {system}  MLX {version}"


def compare(left: Path, right: Path) -> None:
    """Show cross-run equality separately from each run's own batch drift."""
    captures = [json.loads(path.read_bytes()) for path in (left, right)]
    first, second = map(probes, captures)
    agreement = {op: a.matches(second[op]) for op, a in first.items() if op in second}
    a_label, b_label = map(_label, captures)
    print(f"A  {a_label}\nB  {b_label}")
    print("Across captures                             Changes vs own solo (words)")
    print("Operator               Solo    First / middle / last      A         B")
    for op, matches in agreement.items():
        a, b = first[op], second[op]
        verdicts = ["same" if match else "changed" for match in matches]
        slots = " / ".join(verdicts[1:])
        print(f"{op:22} {verdicts[0]:7} {slots:27} {sum(a.changed):5} {sum(b.changed):9}")
    for op in sorted(first.keys() ^ second.keys()):
        missing = "A" if op not in first else "B"
        version = captures[0 if missing == "A" else 1]["schema_version"]
        print(f"{op:22} missing in {missing} (v{version})")


def main(argv: list[str] | None = None) -> None:
    """Capture the same rows on the current Metal device without downloading weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="capture local Metal outputs")
    action.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="compare on CPU")
    parser.add_argument("--timings", action="store_true", help="print paired costs with --out")
    args = parser.parse_args(argv)
    if args.compare:
        if args.timings:
            parser.error("--timings requires --out")
        try:
            compare(*args.compare)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    available, reason = metal_status()
    if not available:
        raise SystemExit(reason)
    mx = import_module("mlx.core")
    calls: _Calls | None = {} if args.timings else None
    with mx.stream(mx.gpu):
        result = {
            "schema_version": _VERSION,
            "chip": apple_chip(),
            "macos_version": platform.mac_ver()[0],
            "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
            "probes": [*_dense(mx, calls), *_decode(mx, calls), *_quantized(mx)],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    if calls is not None:
        with mx.stream(mx.gpu):
            _print_timings(mx, calls)


if __name__ == "__main__":
    main()
