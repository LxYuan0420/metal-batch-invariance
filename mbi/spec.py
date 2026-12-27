"""Generate and check the version 1 hardware-independent dense reference files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from mbi.batch import slots_for
from mbi.prompts import repo_data_dir
from mbi.spec_inputs import KernelShape, lcg, probe_batch

_REFERENCE_DIR = repo_data_dir() / "invariance-v1"
_CASES = (
    (KernelShape.aligned(rows=3, group_size=32, groups=1, output_blocks=1), 191),
    (KernelShape.aligned(rows=4, group_size=64, groups=1, output_blocks=2), 266),
)
# Each operand is an integer in [-8, 7] divided by eight.
_DENOMINATOR = 8
_HIGH_NIBBLE_SHIFT = 28


def _numerators(stream: Iterator[int], rows: int, columns: int) -> list[list[int]]:
    return [
        [(next(stream) >> _HIGH_NIBBLE_SHIFT) - _DENOMINATOR for _ in range(columns)]
        for _ in range(rows)
    ]


def _vector(shape: KernelShape, seed: int) -> bytes:
    stream = lcg(seed)
    inputs = _numerators(stream, shape.m, shape.k)
    weights = _numerators(stream, shape.k, shape.n)
    columns = tuple(zip(*weights, strict=True))
    outputs = [
        [sum(a * b for a, b in zip(row, column, strict=True)) for column in columns]
        for row in inputs
    ]
    batches = [
        {"probe": probe, "rows": probe_batch(probe, size, slot), "slot": slot}
        for probe in range(shape.m)
        for size in (1, 2, shape.m)
        for slot in slots_for("0,mid,last", size)
    ]
    case = {
        "version": 1,
        "shape": asdict(shape),
        "seed": seed,
        "operand_denominator": _DENOMINATOR,
        "input_numerators": inputs,
        "weight_numerators": weights,
        "output_denominator": _DENOMINATOR**2,
        "output_numerators": outputs,
        "batches": batches,
    }
    return (json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def _reference_files() -> dict[str, bytes]:
    files = {
        f"dense-{shape.m}x{shape.k}x{shape.n}.json": _vector(shape, seed) for shape, seed in _CASES
    }
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode("ascii")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    generate = parser.add_subparsers(dest="command", required=True).add_parser("generate")
    generate.add_argument("--out", type=Path, help="reference directory to write or check")
    generate.add_argument("--check", action="store_true", help="compare bytes without writing")
    args = parser.parse_args(argv)
    if not args.check and args.out is None:
        generate.error("supply --out DIRECTORY to write reference files")
    directory = args.out or _REFERENCE_DIR
    files = _reference_files()
    try:
        if args.check:
            for name, expected in files.items():
                path = directory / name
                if path.read_bytes() != expected:
                    print(f"reference bytes differ: {path}", file=sys.stderr)
                    return 1
        else:
            directory.mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                (directory / name).write_bytes(content)
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(files["SHA256SUMS"].decode("ascii"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
