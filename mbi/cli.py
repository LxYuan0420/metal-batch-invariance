"""Command line."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager, nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from mbi import invariant, perf_budget
from mbi.ablate import ablate
from mbi.backends.base import Backend
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.open import open_backend, resolve_checkpoint
from mbi.backends.vllm_metal import DEFAULT_MAX_NUM_SEQS
from mbi.batch import (
    assemble_batch,
    complete_placements,
    parse_batch_sizes,
    plan_batches,
    slots_for,
)
from mbi.bisect import FakeLayerSource, LayerActivation, compare_ops, first_diverging_layer
from mbi.hooks import capture_mlx_prefill
from mbi.invariant.ops import parse_ops
from mbi.manifest import RunManifest, apple_chip, installed_packages
from mbi.metrics import (
    AnswerChanges,
    PairMetric,
    Summary,
    compare_runs,
    compare_to_reference,
    format_rate_ci,
    summarize,
    summarize_answer_changes,
)
from mbi.microbench.results import write_rows
from mbi.microbench.run import run_bench
from mbi.perf import mlx_peak_memory, run_perf
from mbi.prompts import PromptCorpus, load_prompts, repo_prompts_path
from mbi.replay import replay_run
from mbi.report import (
    comparison_warnings,
    render_perf_markdown,
    score_agreement,
    write_report_files,
)
from mbi.runner import run_to_path
from mbi.store import read_run, same_path
from mbi.sweep import run_config
from mbi.sweep_report import write_sweep_report
from mbi.types import Generation, Sampling

_SEQUENCE_CHECK_FAILED = 3


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        use_env = (
            args.command in ("run", "check", "sweep", "bench", "bisect")
            and invariant.env_requested()
        )
        with invariant.use_invariant() if use_env else nullcontext():
            return _dispatch(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mbi")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="sweep batch size and write JSONL")
    run.add_argument("--backend", default="fake", choices=("fake", "mlx-lm", "vllm-metal", "http"))
    run.add_argument("--base-url", help="HTTP completions API root, e.g. http://localhost:8000/v1")
    run.add_argument(
        "--http-mode", choices=("standard", "token-ids", "text"), help="HTTP response capabilities"
    )
    run.add_argument("--model", default=None)
    run.add_argument("--quantization", default=None)
    run.add_argument("--prompts", type=Path, default=None)
    run.add_argument("--batch-sizes", default="1,2,4,8,16,32,64")
    run.add_argument("--max-num-seqs", type=int, help="vllm-metal engine sequence capacity")
    run.add_argument("--slots", default="0,mid,last")
    run.add_argument("--max-tokens", type=int, default=64)
    run.add_argument("--top-logprobs", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--limit",
        type=int,
        help="positive cap on target prompts. Other prompts may still be sent as fillers.",
    )
    run.add_argument(
        "--target",
        help="measure one prompt ID with its original batch neighbors instead of --limit",
    )
    run.add_argument(
        "--repeat-control",
        type=int,
        default=0,
        metavar="K",
        help="repeat each identical batch K additional times",
    )
    run.add_argument("--diverge-at", type=int, default=None)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--ops",
        help="Try solo_qmm,unpad on MLX-LM or solo_qmm,solo_paged on vLLM-Metal.",
    )
    run.add_argument("--report", type=Path, help="also compare against batch size 1 in Markdown")
    check = sub.add_parser("check", help="check solo answers, batched answers and exact repeats")
    check.add_argument("--backend", choices=("fake", "mlx-lm", "vllm-metal"), default="mlx-lm")
    check.add_argument("--model")
    check.add_argument("--ops", help="apply the same operator selection as mbi run")
    widths = check.add_mutually_exclusive_group()
    widths.add_argument("--batch-size", type=int, default=8)
    widths.add_argument("--batch-sizes", help="comma-separated widths above 1. Solo is automatic.")
    check.add_argument("--slots", default="0", help="positions to test, e.g. 0,mid,last")
    check.add_argument("--prompts", type=Path, help="use a local prompt JSONL file")
    check.add_argument("--target", help="check one prompt ID with its original neighbors")
    check.add_argument("--limit", type=int, help="number of target prompts (default 10)")
    check.add_argument("--repeat-control", type=int, default=1, help="additional calls per batch")
    check.add_argument("--json", type=Path, help="save the CI verdict, including failures")
    check.add_argument("--max-tokens", type=int, default=16)
    check.add_argument("--reference", type=Path, help="also require the saved solo answers")
    check.add_argument("--out", type=Path, help="optionally save the run for replay")
    check.add_argument("--diverge-at", type=int, help="inject a mismatch on the fake backend")
    check.set_defaults(
        top_logprobs=5,
        seed=0,
        quantization=None,
        max_num_seqs=None,
        base_url=None,
        http_mode=None,
        report=None,
    )
    experiment = sub.add_parser("ablate", help="compare subsets of invariant operators")
    experiment.add_argument("--backend", choices=("mlx-lm", "vllm-metal"), default="mlx-lm")
    experiment.add_argument("--model", required=True)
    experiment.add_argument(
        "--ops",
        default="all",
        help=(
            "all (default swaps) or a list of qmm, matmul, paged_decode (vllm-metal), "
            "moe (MLX-LM Qwen3 MoE), matmul_tile32 (MLX-LM), solo_qmm, "
            "unpad (MLX-LM) or solo_paged (vllm-metal)"
        ),
    )
    experiment.add_argument("--prompts", type=Path, default=repo_prompts_path())
    experiment.add_argument("--batch-size", type=int, default=32)
    experiment.add_argument("--slot", type=int, default=0)
    experiment.add_argument("--max-tokens", type=int, default=64)
    experiment.add_argument("--limit", type=int)
    experiment.add_argument("--out", type=Path, required=True)
    replay = sub.add_parser("replay", help="replay a run from its manifest")
    replay.add_argument("run", type=Path)
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--prompts", type=Path)
    replay.add_argument("--base-url", help="destination for HTTP replay")
    matrix = sub.add_parser("sweep", help="run or resume a TOML measurement matrix")
    matrix.add_argument("config", type=Path)
    matrix.add_argument("--out", type=Path, required=True)
    heatmap = sub.add_parser("sweep-report", help="summarize completed measurement cells")
    heatmap.add_argument("directory", type=Path)
    report = sub.add_parser("report", help="compare batch sizes inside one run")
    report.add_argument("run", type=Path)
    report.add_argument(
        "--require-repeatable",
        choices=("target", "batch"),
        help=f"exit {_SEQUENCE_CHECK_FAILED} for missing or unequal repeats in the chosen scope",
    )
    compare = sub.add_parser("compare", help="compare two run files")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument(
        "--text",
        action="store_true",
        help="compare exact decoded answers across tokenizers and text-only servers",
    )
    compare.add_argument(
        "--against-solo",
        action="store_true",
        help="compare every candidate batch larger than one to the reference solo answers",
    )
    for command in (report, compare):
        command.add_argument("--report", type=Path, required=True)
        command.add_argument("--json", type=Path)
        command.add_argument("--plots", type=Path)
        command.add_argument(
            "--require-identical",
            action="store_true",
            help=f"exit {_SEQUENCE_CHECK_FAILED} on different answers, unmatched rows or no pairs",
        )
        command.add_argument(
            "--require-identical-scores",
            action="store_true",
            help="require identical answers and complete, equal chosen logprobs on every token",
        )
    ratios = sub.add_parser("rl-check", help="compare scores on the sampler's emitted tokens")
    ratios.add_argument("sampler", type=Path, help="sampled token IDs and logprobs (JSONL)")
    ratios.add_argument("trainer", type=Path, help="trainer scores on the same token IDs (JSONL)")
    ratios.add_argument("--plot", type=Path, help="save a histogram of token probability ratios")
    perf = sub.add_parser("perf", help="measure warm batch latency, throughput and peak memory")
    perf.add_argument("--backend", choices=("fake", "mlx-lm", "vllm-metal"), default="fake")
    perf.add_argument("--model")
    perf.add_argument("--prompts", type=Path)
    perf.add_argument("--batch-sizes", default="1,8,32")
    perf.add_argument("--max-tokens", type=int, default=16)
    perf.add_argument("--warmups", type=int, default=2)
    perf.add_argument("--repeats", type=int, default=7)
    modes = perf.add_mutually_exclusive_group()
    modes.add_argument("--mode", choices=("off", "on"))
    modes.add_argument("--compare", action="store_true", help="measure matched on/off repeats")
    perf.add_argument(
        "--budget", type=Path, help="check paired generation slowdown against a TOML budget"
    )
    perf.add_argument(
        "--ops",
        help="time selected operations (e.g. solo_qmm,solo_paged on vLLM-Metal)",
    )
    perf.add_argument(
        "--out", type=Path, required=True, help="JSON summaries and raw paired trials"
    )
    perf.add_argument("--report", type=Path, help="also save the Markdown table")
    perf.add_argument("--plot", type=Path, help="save the comparison figure")
    qsa = sub.add_parser("qsa", help="check Qwen sparse attention on Metal without a model")
    qsa.add_argument(
        "--qkv-shard", type=Path, help="Qwen4-35B-A3B Q4 text layer 3 safetensors shard"
    )
    qsa.add_argument("--out", type=Path, help="save the full measurements as JSON")
    qsa.add_argument("--timing-pairs", type=int, default=0, help="time paired launches per layout")
    qsa.add_argument("--require-invariant", action="store_true", help="also fail on native drift")
    bench = sub.add_parser("bench", help="compare MLX ops to batch size 1")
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
    bisect = sub.add_parser("bisect", help="find the first diverging block or operation")
    bisect.add_argument("--backend", default="fake", choices=("fake", "mlx-lm", "vllm-metal"))
    bisect.add_argument("--model", default=None)
    bisect.add_argument("--granularity", choices=("block", "op"), default="block")
    bisect.add_argument("--prompts", type=Path, default=None)
    bisect.add_argument("--prompt-index", type=int, default=0)
    bisect.add_argument("--batch-size", type=int, default=4)
    bisect.add_argument("--slot", type=int, default=0)
    bisect.add_argument("--diverge-at", type=int, default=1)
    bisect.add_argument("--tol", type=float, default=1e-5)
    bisect.add_argument("--out", type=Path, required=True)
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    command = str(args.command)
    if command in ("run", "check"):
        return _cmd_run(args)
    if command == "ablate":
        report = ablate(
            backend=args.backend,
            model=args.model,
            ops=args.ops,
            prompts=args.prompts,
            batch_size=args.batch_size,
            slot=args.slot,
            sampling=Sampling(max_tokens=args.max_tokens),
            limit=args.limit,
            out=args.out,
        )
        print(report.read_text(encoding="utf-8"))
        print(f"wrote ablation report to {report}")
        return 0
    if command == "replay":
        result = replay_run(
            args.run,
            out=args.out,
            prompts_path=args.prompts,
            base_url=args.base_url,
            report_drift=lambda message: print(f"warning: {message}", file=sys.stderr),
        )
        print(f"replayed {len(result.records)} generations to {args.out}")
        return 0
    if command == "sweep":
        print(run_config(args.config, args.out))
        return 0
    if command == "sweep-report":
        count = write_sweep_report(args.directory)
        print(f"wrote reports for {count} cells in {args.directory}")
        return 0
    if command == "report":
        return _cmd_report(args)
    if command == "compare":
        return _cmd_compare(args)
    if command == "rl-check":
        return _cmd_rl_check(args)
    if command == "qsa":
        if args.qkv_shard and not args.qkv_shard.is_file():
            raise ValueError("--qkv-shard requires a local file")
        if args.out is not None:
            _check_destinations([args.qkv_shard] if args.qkv_shard else [], [args.out])
        if args.timing_pairs < 0:
            raise ValueError("--timing-pairs must be nonnegative")
        try:
            from mbi.microbench.qsa import check

            return check(
                out=args.out,
                timing_pairs=args.timing_pairs,
                require_invariant=args.require_invariant,
                qkv_shard=args.qkv_shard,
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"mbi qsa requires a QSA-enabled vllm-metal environment (missing {exc.name}). "
                "Run python -m mbi qsa from that environment on Apple Silicon."
            ) from exc
    if command == "bench":
        return _cmd_bench(args)
    if command == "perf":
        return _cmd_perf(args)
    if command == "bisect":
        return _cmd_bisect(args)
    raise ValueError(f"unknown command {command}")


def _requested_ops(args: argparse.Namespace) -> tuple[str, ...] | None:
    if args.ops is None:
        return None
    if args.backend not in ("mlx-lm", "vllm-metal"):
        raise ValueError(f"{args.command} --ops requires --backend mlx-lm or vllm-metal")
    if invariant.is_enabled() or invariant.env_requested():
        raise ValueError("--ops requires stock sampling, unset VLLM_BATCH_INVARIANT")
    return parse_ops(args.ops, backend=args.backend)


def _mlx_ops_context(backend: Backend, requested: tuple[str, ...]) -> AbstractContextManager[None]:
    """Resolve 'all' on the loaded model. Binding validates explicit operations."""
    mlx = cast(MlxLmBackend, backend)
    return mlx.use_ops(requested or mlx.select_ops(()))


def _cmd_run(args: argparse.Namespace) -> int:
    prompts = repo_prompts_path() if args.prompts is None else Path(args.prompts)
    check = args.command == "check"
    inputs = [prompts]
    if check and args.reference is not None:
        inputs.append(args.reference)
    outputs = (args.out, args.json if check else args.report)
    _check_destinations(inputs, [p for p in outputs if p is not None])
    sampling = Sampling(
        max_tokens=int(args.max_tokens),
        top_logprobs=int(args.top_logprobs),
        seed=int(args.seed),
    )
    diverge_at = None if args.diverge_at is None else int(args.diverge_at)
    model = None if args.model is None else resolve_checkpoint(args.backend, args.model)
    limit = args.limit
    if check:
        widths = (
            (args.batch_size,) if args.batch_sizes is None else parse_batch_sizes(args.batch_sizes)
        )
        if min(widths) < 2:
            raise ValueError("check batch sizes must be at least 2. Solo is automatic.")
        if args.repeat_control < 1:
            raise ValueError("--repeat-control must be at least 1 for check")
        if limit is None and args.target is None:
            limit = 10
        sizes = (1, *widths)
    else:
        sizes = parse_batch_sizes(str(args.batch_sizes))
    capacity = args.max_num_seqs
    if args.backend == "vllm-metal":
        largest = max(sizes)
        if capacity is None:
            capacity = max(DEFAULT_MAX_NUM_SEQS, largest)
        elif largest > capacity:
            raise ValueError(f"batch size {largest} exceeds max_num_seqs={capacity}")
    requested = _requested_ops(args)
    corpus = PromptCorpus.read(prompts)
    targets, placements = plan_batches(
        corpus.rows, sizes, args.slots, limit, args.repeat_control, args.target
    )
    reference = None
    if check and args.reference is not None:
        reference = _check_baseline(args.reference, corpus, sampling, args.backend, model)
        missing = {p.prompt_id for p in targets} - {row.prompt_id for row in reference}
        if missing:
            raise ValueError(f"--reference missing solo result for {min(missing)}")
    backend = open_backend(
        args.backend,
        model=model,
        diverge_at=diverge_at,
        max_num_seqs=capacity,
        base_url=args.base_url,
        http_mode=args.http_mode,
        worker_ops=requested or () if args.backend == "vllm-metal" else (),
    )
    with ExitStack() as stack:
        stack.callback(backend.close)
        if requested is not None:
            if args.backend == "vllm-metal":
                stack.enter_context(invariant.use_invariant())
            else:
                stack.enter_context(_mlx_ops_context(backend, requested))
        manifest, records = run_to_path(
            backend,
            prompts_path=corpus,
            out=args.out,
            model=model,
            quantization=args.quantization,
            batch_sizes=sizes,
            slot_spec=str(args.slots),
            sampling=sampling,
            limit=limit,
            target_id=args.target,
            repeat_control=args.repeat_control,
        )
    if args.out is not None:
        print(f"wrote {len(records)} generations to {args.out}")
    if check:
        expected = len(targets) * sum(len(slots) for size, slots in placements if size > 1)
        return _check_results(manifest, records, reference, expected, args.json)
    if args.report is not None:
        _emit(args.report, compare_to_reference(records), manifest, controls={"run": records})
    return 0


def _check_baseline(
    path: Path, corpus: PromptCorpus, sampling: Sampling, backend: str, model: str | None
) -> tuple[Generation, ...]:
    """Reject incomparable recordings before loading model weights."""
    manifest, rows = read_run(path)
    if manifest.backend != backend or manifest.model != model:
        raise ValueError("--reference must use the same backend and model")
    if manifest.prompts_sha256 != corpus.sha256 or manifest.sampling != sampling:
        raise ValueError("--reference must use the same prompts and sampling settings")
    if 1 not in manifest.batch_sizes or _placement_mismatch(manifest, rows) is not None:
        raise ValueError("--reference requires a complete run with batch size 1")
    return tuple(row for row in rows if row.batch_size == 1)


def _check_pairs(label: str, pairs: tuple[PairMetric, ...], count: int) -> int:
    """Report both token and chosen-score agreement without displaying prompts."""
    summary = summarize(pairs)
    print(
        f"{label}: {summary.n_identical}/{count} token sequences, "
        f"{summary.n_identical_scores}/{count} with identical chosen scores."
    )
    # Prefer an answer change over a score-only change on an earlier prompt.
    first = next((p for p in pairs if not p.identical), None)
    if first is None:
        first = next((p for p in pairs if not p.scores_identical), None)
    if first is not None:
        detail = (
            f"token index {first.first_divergence}"
            if not first.identical
            else "chosen scores differ or are missing"
        )
        print(
            f"{label} mismatch for {json.dumps(first.prompt_id)}, "
            f"batch {first.batch_size_cand}, slot {first.slot}: {detail}.",
            file=sys.stderr,
        )
    return _agreement_status(summary, count, require_scores=True)


def _check_results(
    manifest: RunManifest,
    rows: tuple[Generation, ...],
    reference: tuple[Generation, ...] | None,
    expected: int,
    document: Path | None,
) -> int:
    """Check all placements and write the same verdict that the process returns."""
    repeats = _repeat_status(manifest, rows, "batch")
    pairs = compare_to_reference(rows)
    within = _check_pairs("Solo vs batch", pairs, expected)
    saved = None
    baseline = 0
    if reference is not None:
        saved = compare_runs(reference, rows)
        baseline = _check_pairs("Saved solo vs current", saved, expected + manifest.prompt_count)
    status = repeats or within or baseline
    if document is not None:
        result = {
            "passed": status == 0,
            "checks": {
                "repeats": repeats == 0,
                "solo_vs_batch": within == 0,
                "saved_solo_vs_current": None if saved is None else baseline == 0,
            },
            "expected_batch_pairs": expected,
            "solo_vs_batch": [asdict(p) for p in pairs],
            "saved_solo_vs_current": None if saved is None else [asdict(p) for p in saved],
            "repeats": [
                {
                    "prompt_id": row.prompt_id,
                    "batch_size": row.batch_size,
                    "slot": row.slot,
                    "matches": row.repeat_control.matches if row.repeat_control else None,
                    "target_matches": row.repeat_control.target_matches
                    if row.repeat_control
                    else None,
                    "trials": manifest.repeat_control,
                }
                for row in rows
            ],
        }
        with _staged_outputs([document]) as staged:
            staged[document].write_text(
                json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
    return status


def _cmd_rl_check(args: argparse.Namespace) -> int:
    from mbi.rl.ratios import check_ratios

    if args.plot:
        _check_destinations([args.sampler, args.trainer], [args.plot])
    result = check_ratios(args.sampler, args.trainer)
    if args.plot:
        with _plot_import("--plot"):
            from mbi.plot import plot_ratios
        with _staged_outputs([args.plot]) as staged:
            plot_ratios(result.deviations, staged[args.plot])
    print(result.summary())
    return 0


def _cmd_perf(args: argparse.Namespace) -> int:
    requested = _requested_ops(args)
    if requested is not None and args.mode == "off":
        raise ValueError("--ops cannot be used with --mode off")
    mode = args.mode or ("on" if requested is not None else "off")
    prompts_path = args.prompts or repo_prompts_path()
    outputs = [p for p in (args.out, args.report, args.plot) if p is not None]
    budget = None
    inputs = [prompts_path]
    if args.budget:
        if not args.compare or args.backend == "fake":
            raise ValueError("--budget requires --compare with mlx-lm or vllm-metal")
        inputs.append(args.budget)
        budget = perf_budget.Budget.read(args.budget)
    _check_destinations(inputs, outputs)
    if args.plot and not args.compare:
        raise ValueError("--plot requires --compare")
    if args.plot:
        with _plot_import("--plot"):
            from mbi.plot import plot_slowdown
    sizes = parse_batch_sizes(args.batch_sizes)
    corpus = PromptCorpus.read(prompts_path)
    sampling = Sampling(max_tokens=args.max_tokens)
    capacity = max(DEFAULT_MAX_NUM_SEQS, max(sizes)) if args.backend == "vllm-metal" else None
    with closing(
        open_backend(
            args.backend,
            model=args.model,
            diverge_at=None,
            max_num_seqs=capacity,
            worker_ops=requested or () if args.backend == "vllm-metal" else (),
        )
    ) as backend:
        activate = invariant.use_invariant
        if requested is not None and args.backend == "mlx-lm":
            activate = partial(_mlx_ops_context, backend, requested)
        run = run_perf(
            backend,
            corpus.rows,
            model=args.model,
            batch_sizes=sizes,
            sampling=sampling,
            mode="compare" if args.compare else mode,
            activate=activate,
            warmups=args.warmups,
            repeats=args.repeats,
            peak=mlx_peak_memory() if args.backend == "mlx-lm" else None,
        )
    payload = {
        **asdict(run),
        "prompts_sha256": corpus.sha256,
        "chip": apple_chip(),
        "packages": {name: asdict(revision) for name, revision in installed_packages().items()},
    }
    table = render_perf_markdown(run)
    status = 0
    if budget is not None:
        checks = budget.generation_checks(run)
        payload["budget"] = {"generation": budget.generation, "verdicts": checks}
        table += f"\n## Generation budget ({budget.generation:g}\u00d7 stock)\n\n"
        table += "".join(f"- Batch {size} — {verdict}\n" for size, verdict in checks.items())
        status = perf_budget.exit_code(checks.values())
    with _staged_outputs(outputs) as staged:
        staged[args.out].write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if args.report is not None:
            staged[args.report].write_text(table, encoding="utf-8")
        if args.plot is not None:
            plot_slowdown(run, staged[args.plot])
    print(table)
    return status


def _check_destinations(inputs: Sequence[Path], outputs: Sequence[Path]) -> None:
    """Inputs may repeat, but each output must have its own file."""
    _check_output_files(outputs)
    seen = list(inputs)
    for path in outputs:
        if any(same_path(path, previous) for previous in seen):
            raise ValueError("input and output files must be distinct")
        seen.append(path)
    files = {path.resolve() for path in outputs}
    if any(files.intersection(path.parents) for path in files):
        raise ValueError("an output file cannot also be an output directory")


def _check_output_files(outputs: Sequence[Path]) -> None:
    """Reject directories before opening a backend or touching the filesystem."""
    for path in outputs:
        if path.is_dir():
            raise ValueError(f"output path is a directory: {path}")


@contextmanager
def _staged_outputs(outputs: Sequence[Path]) -> Generator[dict[Path, Path], None, None]:
    """Publish each output only after all requested files have rendered."""
    with ExitStack() as stack:
        staged = {}
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_dir = stack.enter_context(TemporaryDirectory(dir=path.parent))
            staged[path] = Path(temp_dir) / path.name
        yield staged
        _check_output_files(outputs)
        for path, temp_path in staged.items():
            temp_path.replace(path)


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
def _plot_import(feature: str) -> Generator[None, None, None]:
    """Report the optional plotting dependency before any output is written."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ValueError(f"{feature} requires matplotlib (uv sync --group dev)") from exc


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
    return figure


def _cmd_qmm_bench(args: argparse.Namespace) -> int:
    rows = _bench_row_range(args)
    path = Path(args.out)
    figure = _bench_figure_path(path, "quantized matmul")
    if "qmm" in invariant.snapshot()[1]:
        raise ValueError("the quantized matmul dispatch sweep requires the stock MLX operator")
    with _bench_import("QMM"):
        from mbi.microbench.qmm_sweep import measure
    with _plot_import("the quantized matmul figure"):
        from mbi.plot import plot_qmm
    study = measure(rows, quick=args.quick)
    with _staged_outputs([path, figure]) as staged:
        staged[path].write_text(
            json.dumps(study.summary(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_qmm(study, staged[figure])
    print(f"Measured {len(study.series)} quantized matmul cases -> {path}, {figure}")
    return 0


def _cmd_dense_bench(args: argparse.Namespace) -> int:
    rows = _bench_row_range(args)
    path = Path(args.out)
    if path.suffix.lower() != ".json":
        raise ValueError("the dense matmul sweep needs a .json output")
    _check_output_files([path])
    with _bench_import("dense matmul"):
        from mbi.microbench.dense_sweep import measure
    study = measure(
        rows, quick=args.quick, compare_locked=args.compare_locked, repeats=args.repeats
    )
    with _staged_outputs([path]) as staged:
        staged[path].write_text(
            json.dumps(study, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"Measured dense matmul -> {path}")
    return 0


def _cmd_table_bench(args: argparse.Namespace) -> int:
    if args.repeats is not None:
        raise ValueError("--repeats applies to the timed operator benchmark")
    path = Path(args.out)
    table = path.with_suffix(".md")
    if path.suffix.lower() != ".json" or same_path(path, table):
        raise ValueError(f"the {args.op} study needs a distinct .json output and sibling .md")

    _check_output_files([path, table])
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
    with _staged_outputs([path, table]) as staged:
        staged[path].write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged[table].write_text(markdown, encoding="utf-8")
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

    with _plot_import("the paged decode heatmap"):
        from mbi.microbench.paged_plot import plot_paged_decode
    study = measure(quick=args.quick)
    with _staged_outputs([path, figure]) as staged:
        staged[path].write_text(
            json.dumps({"op": "paged_decode", **asdict(study)}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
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
    _check_output_files(outputs)

    from mbi.microbench.cost_report import plot_cost, render_cost
    from mbi.microbench.decode_cost import measure

    with _plot_import("the projection cost comparison"):
        import matplotlib.figure  # noqa: F401

    info, cells = measure(args.model, sizes, repeats)
    payload = {"op": "projection_cost", **info, "cells": [cell.report() for cell in cells]}
    with _staged_outputs(outputs) as staged:
        staged[path].write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged[table].write_text(render_cost(cells), encoding="utf-8")
        plot_cost(cells, staged[figure])
    print(f"Measured {len(cells)} cached decode batches -> {path}, {table}, {figure}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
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
            with _staged_outputs([path]) as staged:
                staged[path].write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            print(f"all_sum at {result['world_size']} ranks -> {path}")
        return 0
    repeats = None if args.repeats is None else int(args.repeats)
    rows = run_bench(quick=bool(args.quick), repeats=repeats)
    write_rows(Path(args.out), rows)
    matched = sum(1 for row in rows if row.bitwise_equal)
    print(f"bitwise {matched}/{len(rows)} -> {args.out}")
    return 0


def _cmd_bisect(args: argparse.Namespace) -> int:
    if args.backend in ("mlx-lm", "vllm-metal") and not args.model:
        raise ValueError(f"--backend {args.backend} requires --model")
    prompts_path = repo_prompts_path() if args.prompts is None else Path(args.prompts)
    prompts = load_prompts(prompts_path)
    index = int(args.prompt_index)
    if not 0 <= index < len(prompts):
        raise ValueError("prompt index is outside the set")
    if not math.isfinite(args.tol) or args.tol < 0:
        raise ValueError("--tol must be finite and nonnegative")
    if same_path(prompts_path, args.out):
        raise ValueError("--out must differ from the prompt input")
    batch = assemble_batch(prompts, index, args.batch_size, args.slot)
    if args.granularity == "op":
        if args.backend != "mlx-lm":
            raise ValueError("--granularity op requires --backend mlx-lm")
        return _bisect_ops(args, batch, prompts[index].prompt_id, prompts_path)
    backend = str(args.backend)
    probe_tokens: Sequence[int] | None = None
    if backend == "fake":
        source = FakeLayerSource(diverge_at=int(args.diverge_at))
        solo = source.capture([prompts[index].text])[0]
        grouped = source.capture(list(batch))[int(args.slot)]
    elif backend == "mlx-lm":
        with closing(MlxLmBackend(args.model)) as engine:
            model, _, tokens = engine.prefill_inputs(batch)
            probe_tokens = tokens[args.slot]
            solo = _mlx_blocks(model, [probe_tokens], slot=0)
            grouped = _mlx_blocks(model, tokens, slot=args.slot)
    elif backend == "vllm-metal":
        from mbi.engine_bisect import capture_engine_blocks

        solo, grouped, probe_tokens = capture_engine_blocks(args.model, batch, slot=args.slot)
    else:
        raise ValueError(f"unknown backend {backend}")
    found = first_diverging_layer(solo, grouped, tol=float(args.tol))
    name = None if found is None else grouped[found].name
    payload = {
        "prompt_id": prompts[index].prompt_id,
        "batch_size": int(args.batch_size),
        "slot": int(args.slot),
        "first_layer": found,
        "layer_name": name,
        "tol": float(args.tol),
    }
    if probe_tokens is not None:
        encoded = json.dumps(list(probe_tokens), separators=(",", ":")).encode("ascii")
        payload.update(
            backend=backend,
            prompt_tokens=len(probe_tokens),
            prompt_token_ids_sha256=hashlib.sha256(encoded).hexdigest(),
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"first layer {found} -> {out}")
    return 0


def _mlx_blocks(
    model: object, tokens: Sequence[Sequence[int]], *, slot: int
) -> tuple[LayerActivation, ...]:
    return tuple(
        LayerActivation(f"layer.{i}", i, values)
        for i, values in enumerate(capture_mlx_prefill(model, tokens, slot=slot))
    )


def _bisect_ops(
    args: argparse.Namespace, batch: Sequence[str], prompt_id: str, prompts_path: Path
) -> int:
    from mbi.bisect import GateComparison
    from mbi.op_taps import capture_mlx_ops

    out = Path(args.out)
    figure = out.with_suffix(".png")
    if out.suffix.lower() != ".json" or same_path(out, figure) or same_path(prompts_path, figure):
        raise ValueError("operator bisect needs a distinct .json output and sibling .png")
    _check_output_files([out, figure])
    with _plot_import("the operator bisect figure"):
        from mbi.plot import plot_op_differences
    with closing(MlxLmBackend(args.model)) as engine:
        model, _, tokens = engine.prefill_inputs(batch)
        solo = capture_mlx_ops(model, [tokens[args.slot]], slot=0)
        grouped = capture_mlx_ops(model, tokens, slot=args.slot)
    rows = compare_ops(solo, grouped)
    first = next((row.name for row in rows if not row.bitwise_equal), None)
    payload = {
        "model": args.model,
        "prompt_id": prompt_id,
        "batch_size": len(batch),
        "slot": args.slot,
        "probe_tokens": len(tokens[args.slot]),
        "batch_token_width": max(map(len, tokens)),
        "chip": apple_chip(),
        "packages": {name: asdict(revision) for name, revision in installed_packages().items()},
        "first_bitwise_op": first,
        "first_op_above_tol": next((row.name for row in rows if row.max_abs_diff > args.tol), None),
        "tol": args.tol,
        "ops": [asdict(row) for row in rows],
    }
    gates = [row for row in rows if isinstance(row, GateComparison)]
    if gates:
        first_route = next((row.name for row in gates if not row.same_experts), None)
        payload["first_expert_set_change"] = first_route
    with _staged_outputs([out, figure]) as staged:
        staged[out].write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_op_differences(rows, staged[figure])
    print(f"first bitwise difference: {first} -> {out}, {figure}")
    if gates:
        print(f"first expert set change: {payload['first_expert_set_change']} ({len(gates)} gates)")
    return 0


def _placement_mismatch(
    manifest: RunManifest, records: tuple[Generation, ...], *, batched_only: bool = False
) -> tuple[int, int] | None:
    """Check the selected grid even when a file ends at a valid JSONL boundary."""
    shapes = {
        (b, slot)
        for b in manifest.batch_sizes
        if not batched_only or b > 1
        for slot in slots_for(manifest.slots, b)
    }
    first = records[0].prompt_index if records and manifest.target_id is not None else 0
    if complete_placements(records, manifest.prompt_count, shapes, first_index=first):
        return None
    return len(records), manifest.prompt_count * len(shapes)


def _repeat_status(manifest: RunManifest, records: tuple[Generation, ...], scope: str) -> int:
    """Require repeat evidence for every placement, even in a batch-only run."""
    matches = 0
    first: tuple[int, int, int, str] | None = None
    for row in records:
        control = row.repeat_control
        count = None
        if control is not None:
            count = control.matches if scope == "batch" else control.target_matches
        if count is None:
            hint = (
                "Run with --repeat-control 1 or more."
                if control is None
                else "This file has only whole-batch counts. Use --require-repeatable batch."
            )
            print(
                f"Missing {scope} repeat counts for {row.prompt_id} at batch {row.batch_size}, "
                f"slot {row.slot}. {hint}",
                file=sys.stderr,
            )
            return _SEQUENCE_CHECK_FAILED
        matches += count
        if count < manifest.repeat_control:
            placement = (row.prompt_index, row.batch_size, row.slot, row.prompt_id)
            first = placement if first is None else min(first, placement)
    total = manifest.repeat_control * len(records)
    if first is not None:
        _, batch_size, slot, prompt_id = first
        print(
            f"Repeat check failed. Identical {scope} repeats: {matches}/{total}. "
            f"First mismatch for {json.dumps(prompt_id, ensure_ascii=False)} "
            f"at batch {batch_size}, slot {slot}.",
            file=sys.stderr,
        )
        return _SEQUENCE_CHECK_FAILED
    print(f"Identical {scope} repeats: {matches}/{total}.")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    manifest, records = read_run(Path(args.run))
    pairs = compare_to_reference(records)
    summary = _emit(
        args.report,
        pairs,
        manifest,
        controls={"run": records},
        placement_mismatch=_placement_mismatch(manifest, records),
        inputs=[args.run],
        document=args.json,
        plots=args.plots,
    )
    if args.require_repeatable:
        if summary.placement_mismatch is not None:
            return _SEQUENCE_CHECK_FAILED
        status = _repeat_status(manifest, records, args.require_repeatable)
        if status:
            return status
    if args.require_identical or args.require_identical_scores:
        selected = sum(row.batch_size != 1 for row in records)
        return _agreement_status(summary, selected, require_scores=args.require_identical_scores)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if args.text and args.require_identical_scores:
        raise ValueError("--require-identical-scores cannot be used with --text")
    ref_manifest, reference = read_run(Path(args.reference))
    cand_manifest, candidate = read_run(Path(args.candidate))
    if args.against_solo:
        if ref_manifest.prompts_sha256 != cand_manifest.prompts_sha256:
            raise ValueError("--against-solo requires the same prompt corpus in both runs")
        ref_limit, cand_limit = ref_manifest.sampling.max_tokens, cand_manifest.sampling.max_tokens
        if ref_limit != cand_limit:
            raise ValueError(
                "--against-solo requires the same --max-tokens in both runs "
                f"(reference {ref_limit}, candidate {cand_limit})"
            )
        candidate = tuple(row for row in candidate if row.batch_size > 1)
        if not any(b > 1 for b in cand_manifest.batch_sizes):
            raise ValueError("--against-solo requires a candidate batch larger than one")
        prompts = {row.prompt_id for row in candidate}
        reference = tuple(
            row for row in reference if row.batch_size == 1 and row.prompt_id in prompts
        )
        missing = prompts.difference(row.prompt_id for row in reference)
        if missing:
            raise ValueError(f"--against-solo needs a batch size 1 reference for {min(missing)}")
    pairs = compare_runs(
        reference,
        candidate,
        text_only=args.text,
        reference_batch_sizes=(1,) if args.against_solo else ref_manifest.batch_sizes,
    )
    changes = ()
    if (
        not args.against_solo
        and ref_manifest.prompts_sha256 == cand_manifest.prompts_sha256
        and ref_manifest.sampling.max_tokens == cand_manifest.sampling.max_tokens
    ):
        changes = summarize_answer_changes(reference, candidate, text_only=args.text)
    summary = _emit(
        args.report,
        pairs,
        ref_manifest,
        cand_manifest,
        n_candidates=len(candidate),
        placement_mismatch=_placement_mismatch(
            cand_manifest, candidate, batched_only=args.against_solo
        ),
        controls={"reference": reference, "candidate": candidate},
        answer_changes=changes,
        inputs=[args.reference, args.candidate],
        document=args.json,
        plots=args.plots,
    )
    if args.require_identical or args.require_identical_scores:
        return _agreement_status(
            summary, len(candidate), require_scores=args.require_identical_scores
        )
    return 0


def _agreement_status(summary: Summary, selected: int, *, require_scores: bool) -> int:
    """Check selected answers and optionally their scores after saving the report."""
    if summary.placement_mismatch is not None:
        return _SEQUENCE_CHECK_FAILED
    if not summary.n_pairs or summary.n_pairs != selected:
        reason = f"Matched {summary.n_pairs}/{selected} selected rows."
    elif differences := selected - summary.n_identical:
        reason = f"Different answers in {differences}/{selected} pairs."
    elif require_scores and summary.n_scored != selected:
        reason = f"Complete chosen logprobs in only {summary.n_scored}/{selected} pairs."
    elif require_scores and summary.n_identical_scores != selected:
        changed = selected - summary.n_identical_scores
        reason = f"Different chosen logprobs in {changed}/{selected} pairs."
    else:
        return 0
    print(f"Sequence check failed. {reason}", file=sys.stderr)
    return _SEQUENCE_CHECK_FAILED


def _emit(
    report: Path,
    pairs: tuple[PairMetric, ...],
    manifest: RunManifest,
    candidate_manifest: RunManifest | None = None,
    *,
    controls: dict[str, tuple[Generation, ...]],
    answer_changes: tuple[AnswerChanges, ...] = (),
    n_candidates: int | None = None,
    placement_mismatch: tuple[int, int] | None = None,
    inputs: Sequence[Path] = (),
    document: Path | None = None,
    plots: Path | None = None,
) -> Summary:
    outputs = [report] if document is None else [report, document]
    if plots is not None:
        with _plot_import("--plots"):
            from mbi.plot import plot_paths, write_plots
        if plots.exists() and not plots.is_dir():
            raise ValueError("--plots requires a directory")
        outputs.extend(plot_paths(plots))
    _check_destinations(inputs, outputs)
    summary = summarize(pairs, n_candidates=n_candidates)
    if placement_mismatch is not None:
        summary = replace(summary, placement_mismatch=placement_mismatch)
    write_report_files(
        report,
        document,
        summary,
        pairs,
        manifest=manifest,
        candidate_manifest=candidate_manifest,
        controls=controls,
        answer_changes=answer_changes,
    )
    if plots is not None:
        write_plots(plots, pairs)
    for warning in comparison_warnings(manifest, candidate_manifest, summary):
        print(f"warning: {warning}", file=sys.stderr)
    identical = summary.n_identical
    total = summary.n_pairs
    if not total:
        if candidate_manifest is None and manifest.repeat_control:
            print(f"No solo comparison. See {report} for repeat counts.")
        elif candidate_manifest is None:
            print("No comparison pairs. Include solo and batched runs with --batch-sizes 1,8.")
        else:
            print("No comparison pairs. Check that the runs share prompts and compatible slots.")
        return summary
    if pairs[0].comparison_basis == "text":
        print("Equality compares decoded text.")
    print(f"identical {format_rate_ci(identical, total)} ({summary.pct_identical:.2f}%)")
    if score_line := score_agreement(summary, pairs[0].comparison_basis):
        print(score_line)
    for row in answer_changes:
        if row.reference_identical and row.neither:
            print(
                f"Batch {row.batch_size}, slot {row.slot}: {row.neither}/{row.n_pairs} "
                "previously stable answers changed in both placements."
            )
    if summary.max_abs_logprob is not None:
        print(f"Max absolute logprob difference: {summary.max_abs_logprob:.6g}")
    if summary.pooled_repeats_prompts:
        print(f"Unique prompts: {summary.n_unique_prompts}. See {report} for per-cell intervals.")
    return summary
