"""Record comparable Metal output words for a fixed dense and paged decode workload."""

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
from typing import Any

import numpy as np
from mbi.batch import slots_for
from mbi.kernels.metal_ops import locked_matmul, split_k_matmul
from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.manifest import apple_chip
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits
from mbi.microbench.paged_decode import SEED, Geometry, make_inputs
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
_ATTENTION = "paged_decode.fixed"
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


def _dense(mx: Any) -> Iterator[dict[str, object]]:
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


def _decode(mx: Any) -> Iterator[dict[str, object]]:
    batch, length, heads, kv_heads, dim, block = _DECODE
    query, key, value, tables = make_inputs(
        batch, length, block, Geometry(heads, kv_heads, dim), SEED
    )
    lengths = np.full(batch, length, dtype=np.int32)
    inputs = _digest(query, key, value, tables, lengths)
    keys, values = mx.array(key), mx.array(value)

    def decode(rows: list[int]) -> Any:
        return fixed_paged_decode(
            mx.array(query[rows]),
            keys,
            values,
            mx.array(tables[rows]),
            mx.array(lengths[rows]),
            max_context_len=length,
            scale=dim**-0.5,
        )

    yield from _placements(mx, _ATTENTION, _DECODE, (heads, dim), inputs, decode)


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
        or data["schema_version"] != 1
    ):
        raise ValueError("expected a version 1 chip capture")
    rows = data.get("probes")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected a list of probes")
    grouped: dict[str, Probe] = {}
    for op in (*_PROJECTIONS, _ATTENTION):
        shape = _DECODE if op == _ATTENTION else _DENSE
        words = _DECODE[2] * _DECODE[4] if op == _ATTENTION else _DENSE[2]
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
    agreement = {op: a.matches(second[op]) for op, a in first.items()}
    a_label, b_label = map(_label, captures)
    print(f"A  {a_label}\nB  {b_label}")
    print("Across captures                             Changes vs own solo (words)")
    print("Operator              Solo    First / middle / last      A         B")
    for op, a in first.items():
        b = second[op]
        verdicts = ["same" if match else "changed" for match in agreement[op]]
        slots = " / ".join(verdicts[1:])
        print(f"{op:21} {verdicts[0]:7} {slots:27} {sum(a.changed):5} {sum(b.changed):9}")


def main(argv: list[str] | None = None) -> None:
    """Capture the same rows on the current Metal device without downloading weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="capture local Metal outputs")
    action.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="compare on CPU")
    args = parser.parse_args(argv)
    if args.compare:
        try:
            compare(*args.compare)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    available, reason = metal_status()
    if not available:
        raise SystemExit(reason)
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu):
        result = {
            "schema_version": 1,
            "chip": apple_chip(),
            "macos_version": platform.mac_ver()[0],
            "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
            "probes": [*_dense(mx), *_decode(mx)],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
