"""Argument handling and output rendering for mbi bench."""

from __future__ import annotations

import argparse
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from mbi import invariant
from mbi.batch import parse_batch_sizes
from mbi.microbench.results import write_rows
from mbi.microbench.run import run_bench
from mbi.outputs import (
    check_output_files,
    plot_import,
    publish_json,
    publish_summary,
    same_path,
    staged_outputs,
    write_json,
)


def configure(bench: argparse.ArgumentParser) -> None:
    """Add operator sweep and timing options."""
    bench.add_argument(
        "--op",
        choices=("matmul", "quantized_matmul", "sdpa", "paged_decode", "row_ops", "all_sum"),
        help="run a targeted operator sweep",
    )
    bench.add_argument("--m-range", metavar="START:END", help="inclusive row-count range (1..256)")
    bench.add_argument(
        "--compare-locked",
        action="store_true",
        help="compare fixed-order dense matmul, using a registered override when present",
    )
    bench.add_argument(
        "--compare-invariant",
        action="store_true",
        help="time stock and fixed MLX-LM projections and a complete cached decode step",
    )
    bench.add_argument("--model", help="MLX-LM checkpoint for --compare-invariant")
    bench.add_argument(
        "--batch-sizes", help="comma-separated decode batches for --compare-invariant"
    )
    bench.add_argument("--quick", action="store_true")
    bench.add_argument("--repeats", type=int, default=None)
    bench.add_argument("--out", type=Path, required=True)


def _bench_row_range(args: argparse.Namespace) -> range:
    if args.repeats is not None:
        if args.op != "matmul" or not args.compare_locked:
            raise ValueError(
                "--repeats applies to the timed operator benchmark or --compare-locked matmul"
            )
        if args.repeats < 1:
            raise ValueError("--repeats must be >= 1")
    spec = args.m_range if args.m_range is not None else ("1:4" if args.quick else "1:256")
    bounds = re.fullmatch(r"([0-9]{1,3}):([0-9]{1,3})", spec)
    if bounds is None:
        raise ValueError("--m-range expects START:END (inclusive, 1..256)")
    first, last = map(int, bounds.groups())
    if not 1 <= first <= last <= 256:
        raise ValueError("--m-range must satisfy 1 <= START <= END <= 256")
    return range(first, last + 1)


@contextmanager
def _bench_import(operator: str) -> Generator[None, None, None]:
    """Report the optional numeric dependency after validating the requested outputs."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise RuntimeError(
            f"{operator} sweep requires NumPy and Metal (uv sync --group dev --extra metal)"
        ) from exc


def _bench_figure_path(path: Path, name: str) -> Path:
    figure = path.with_suffix(".png")
    if path.suffix.lower() != ".json" or same_path(path, figure):
        raise ValueError(f"the {name} sweep needs a distinct .json output and sibling .png")
    check_output_files([figure])
    return figure


def _cmd_qmm_bench(args: argparse.Namespace) -> int:
    rows = _bench_row_range(args)
    path = Path(args.out)
    figure = _bench_figure_path(path, "quantized matmul")
    if "qmm" in invariant.snapshot()[1]:
        raise ValueError("the quantized matmul dispatch sweep requires the stock MLX operator")
    with _bench_import("QMM"):
        from mbi.microbench.qmm_sweep import measure
    with plot_import("the quantized matmul figure"):
        from mbi.plot import plot_qmm
    study = measure(rows, quick=args.quick)
    with staged_outputs([path, figure]) as staged:
        write_json(staged[path], study.summary())
        plot_qmm(study, staged[figure])
    print(f"Measured {len(study.series)} quantized matmul cases -> {path}, {figure}")
    return 0


def _cmd_dense_bench(args: argparse.Namespace) -> int:
    rows = _bench_row_range(args)
    path = Path(args.out)
    if path.suffix.lower() != ".json":
        raise ValueError("the dense matmul sweep needs a .json output")
    with _bench_import("dense matmul"):
        from mbi.microbench.dense_sweep import measure
    study = measure(
        rows, quick=args.quick, compare_locked=args.compare_locked, repeats=args.repeats
    )
    publish_json(path, study)
    print(f"Measured dense matmul -> {path}")
    return 0


def _cmd_table_bench(args: argparse.Namespace) -> int:
    if args.repeats is not None:
        raise ValueError("--repeats applies to the timed operator benchmark")
    path = Path(args.out)
    table = path.with_suffix(".md")
    if path.suffix.lower() != ".json" or same_path(path, table):
        raise ValueError(f"the {args.op} study needs a distinct .json output and sibling .md")

    check_output_files([table])
    if args.op == "sdpa":
        from mbi.microbench.sdpa_report import render_table
        from mbi.microbench.sdpa_study import measure as measure_sdpa

        attention = measure_sdpa(quick=args.quick)
        payload: object = attention
        markdown = render_table(attention)
        summary = f"{len(attention['cases'])} SDPA cases"
    else:
        from mbi.microbench.row_ops import measure as measure_rows
        from mbi.microbench.row_report import render_row_report

        rows = measure_rows(quick=args.quick)
        payload = rows
        markdown = render_row_report(rows)
        summary = f"{len(rows['series'])} operator series"
    publish_summary(path, markdown, payload)
    print(f"Measured {summary} -> {path}, {table}")
    return 0


def _cmd_paged_bench(args: argparse.Namespace) -> int:
    if args.repeats is not None or args.m_range is not None:
        raise ValueError("the paged decode sweep takes neither --repeats nor --m-range")
    if "paged_decode" in invariant.snapshot()[1]:
        raise ValueError("the paged decode sweep requires the stock engine operator")
    path = Path(args.out)
    figure = _bench_figure_path(path, "paged decode")
    from mbi.microbench.paged_decode import measure

    with plot_import("the paged decode heatmap"):
        from mbi.microbench.paged_plot import plot_paged_decode
    study = measure(quick=args.quick)
    with staged_outputs([path, figure]) as staged:
        write_json(staged[path], {"op": "paged_decode", **asdict(study)})
        plot_paged_decode(study.cells, staged[figure])
    print(f"Measured {len(study.cells)} native paged decode cells -> {path}, {figure}")
    return 0


def _cmd_projection_cost(args: argparse.Namespace) -> int:
    if not args.model or args.op is not None or args.m_range is not None or args.compare_locked:
        raise ValueError(
            "--compare-invariant needs --model and cannot be combined with an op sweep"
        )
    defaults = "1,2" if args.quick else "1,2,4,8,16,32"
    sizes = parse_batch_sizes(defaults if args.batch_sizes is None else args.batch_sizes)
    repeats = args.repeats if args.repeats is not None else (3 if args.quick else 7)
    if repeats < 1:
        raise ValueError("--repeats must be positive")
    path = args.out
    figure = _bench_figure_path(path, "projection cost")
    table = path.with_suffix(".md")
    outputs = [path, table, figure]
    if same_path(path, table) or same_path(table, figure):
        raise ValueError("projection cost output files must be distinct")
    check_output_files([table])

    from mbi.microbench.cost_report import plot_cost, render_cost
    from mbi.microbench.decode_cost import measure

    with plot_import("the projection cost comparison"):
        import matplotlib.figure  # noqa: F401

    info, cells = measure(args.model, sizes, repeats)
    payload = {"op": "projection_cost", **info, "cells": [cell.report() for cell in cells]}
    with staged_outputs(outputs) as staged:
        write_json(staged[path], payload)
        staged[table].write_text(render_cost(cells), encoding="utf-8")
        plot_cost(cells, staged[figure])
    print(f"Measured {len(cells)} cached decode batches -> {path}, {table}, {figure}")
    return 0


def run(args: argparse.Namespace) -> int:
    """Run a targeted study or the default timed operator suite."""
    check_output_files([args.out])
    if args.compare_invariant:
        return _cmd_projection_cost(args)
    if args.model is not None or args.batch_sizes is not None:
        raise ValueError("bench --model and --batch-sizes require --compare-invariant")
    if args.op == "matmul":
        return _cmd_dense_bench(args)
    if args.compare_locked:
        raise ValueError("--compare-locked requires --op matmul")
    if args.op == "paged_decode":
        return _cmd_paged_bench(args)
    if args.op == "quantized_matmul":
        return _cmd_qmm_bench(args)
    if args.m_range is not None:
        raise ValueError("--m-range requires --op matmul or quantized_matmul")
    if args.op in {"sdpa", "row_ops"}:
        return _cmd_table_bench(args)
    if args.op == "all_sum":
        path = Path(args.out)
        if path.suffix.lower() != ".json":
            raise ValueError("the ring study needs a .json output")
        with _bench_import("all_sum"):
            from mbi.microbench.collectives import measure
        repeats = args.repeats if args.repeats is not None else (3 if args.quick else 30)
        result = measure(repeats=repeats)
        if result is not None:
            publish_json(path, result)
            print(f"all_sum at {result['world_size']} ranks -> {path}")
        return 0
    repeats = None if args.repeats is None else int(args.repeats)
    rows = run_bench(quick=bool(args.quick), repeats=repeats)
    write_rows(Path(args.out), rows)
    matched = sum(1 for row in rows if row.bitwise_equal)
    print(f"bitwise {matched}/{len(rows)} -> {args.out}")
    return 0
