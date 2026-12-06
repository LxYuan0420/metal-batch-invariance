"""Command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mbi.backends.open import open_backend
from mbi.batch import parse_batch_sizes
from mbi.manifest import RunManifest
from mbi.metrics import PairMetric, Summary, compare_runs, compare_to_reference, summarize
from mbi.microbench.results import write_rows
from mbi.microbench.run import run_bench
from mbi.plot import write_plots
from mbi.prompts import repo_prompts_path
from mbi.report import render_json, render_markdown
from mbi.runner import run_to_path
from mbi.store import read_run
from mbi.types import Sampling


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mbi")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="sweep batch size and write JSONL")
    run.add_argument("--backend", default="fake", choices=("fake", "mlx-lm", "vllm-metal"))
    run.add_argument("--model", default=None)
    run.add_argument("--quantization", default=None)
    run.add_argument("--prompts", type=Path, default=None)
    run.add_argument("--batch-sizes", default="1,2,4,8,16,32,64")
    run.add_argument("--slots", default="0,mid,last")
    run.add_argument("--max-tokens", type=int, default=64)
    run.add_argument("--top-logprobs", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--diverge-at", type=int, default=None)
    run.add_argument("--out", type=Path, required=True)
    report = sub.add_parser("report", help="compare batch sizes inside one run")
    report.add_argument("run", type=Path)
    report.add_argument("--report", type=Path, required=True)
    report.add_argument("--json", type=Path, default=None)
    report.add_argument("--plots", type=Path, default=None)
    compare = sub.add_parser("compare", help="compare two run files")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--report", type=Path, required=True)
    compare.add_argument("--json", type=Path, default=None)
    compare.add_argument("--plots", type=Path, default=None)
    bench = sub.add_parser("bench", help="compare MLX ops to batch size 1")
    bench.add_argument("--quick", action="store_true")
    bench.add_argument("--repeats", type=int, default=None)
    bench.add_argument("--out", type=Path, required=True)
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    command = str(args.command)
    if command == "run":
        return _cmd_run(args)
    if command == "report":
        return _cmd_report(args)
    if command == "compare":
        return _cmd_compare(args)
    if command == "bench":
        return _cmd_bench(args)
    raise ValueError(f"unknown command {command}")


def _cmd_run(args: argparse.Namespace) -> int:
    prompts = repo_prompts_path() if args.prompts is None else Path(args.prompts)
    out = Path(args.out)
    sampling = Sampling(
        max_tokens=int(args.max_tokens),
        top_logprobs=int(args.top_logprobs),
        seed=int(args.seed),
    )
    diverge_at = None if args.diverge_at is None else int(args.diverge_at)
    model = None if args.model is None else str(args.model)
    backend = open_backend(str(args.backend), model=model, diverge_at=diverge_at)
    _manifest, records = run_to_path(
        backend,
        prompts_path=prompts,
        out=out,
        model=None if args.model is None else str(args.model),
        quantization=None if args.quantization is None else str(args.quantization),
        batch_sizes=parse_batch_sizes(str(args.batch_sizes)),
        slot_spec=str(args.slots),
        sampling=sampling,
        limit=None if args.limit is None else int(args.limit),
    )
    backend.close()
    print(f"wrote {len(records)} generations to {out}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    repeats = None if args.repeats is None else int(args.repeats)
    rows = run_bench(quick=bool(args.quick), repeats=repeats)
    write_rows(Path(args.out), rows)
    matched = sum(1 for row in rows if row.bitwise_equal)
    print(f"bitwise {matched}/{len(rows)} -> {args.out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    manifest, records = read_run(Path(args.run))
    pairs = compare_to_reference(records)
    summary = summarize(pairs)
    _emit(args, summary, pairs, manifest)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    ref_manifest, reference = read_run(Path(args.reference))
    _cand_manifest, candidate = read_run(Path(args.candidate))
    pairs = compare_runs(reference, candidate)
    summary = summarize(pairs)
    _emit(args, summary, pairs, ref_manifest)
    return 0


def _emit(
    args: argparse.Namespace,
    summary: Summary,
    pairs: tuple[PairMetric, ...],
    manifest: RunManifest,
) -> None:
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_markdown(summary, pairs, manifest=manifest), encoding="utf-8")
    if args.json is not None:
        document = Path(args.json)
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(render_json(summary, pairs), encoding="utf-8")
    if args.plots is not None:
        write_plots(Path(args.plots), pairs)
    identical = summary.n_identical
    total = summary.n_pairs
    print(f"identical {identical}/{total} ({summary.pct_identical:.2f}%)")
