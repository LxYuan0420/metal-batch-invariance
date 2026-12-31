"""Regenerate archived numerical reports on CPU. Run as python -m scripts.reproduce."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from mbi.metrics import compare_to_reference, summarize
from mbi.report import render_markdown
from mbi.store import read_run
from scripts import reproduce_baseline
from scripts import reproduce_engine as engine
from scripts import reproduce_operators as ops
from scripts import reproduce_studies as studies
from scripts.result_sources import verify_source
from scripts.result_tables import Table, embedded
from scripts.study_figure import answer_figure

_TOKEN_FLIP = Table("Worker | Solo ID | Batch 32 ID | Solo gap | Batch 32 gap", engine.token_flip)
_WORKER_ARMS = Table(
    "Corpus | Worker | Matching sequences | Matching chosen scores | "
    "Matching top-five lists | Solo sequences matching stock",
    engine.worker_ablation,
)
_GENERATION = Table(
    "Schedule | Solo, 100 calls | Batch 32, 100 calls | Batch 32 / stock | Exact sequences",
    engine.generation,
)

EMBEDDED = {
    "solo-decode-m2-max.md": (
        Table(
            "Batch | Tokens per row | Shared | Indexed | Tiled | Full call (95% CI) | "
            "After first token (95% CI)",
            studies.solo_generation,
        ),
        Table(
            "Input → output | Calls | Stock ms | Solo ms | Extra ms per step",
            studies.solo_projections,
        ),
    ),
    "../docs/research/worker-study.md": (_TOKEN_FLIP, _WORKER_ARMS, _GENERATION),
    "../docs/rfc/default-on-mlx.md": (
        Table("Workload | 1 row | 32 rows | 256 rows", studies.dispatch_costs),
    ),
    "../docs/rfc/default-on-vllm-metal.md": (
        Table("Measurement at batch 32 | Stock | Invariant | Time ratio", engine.worker_costs),
    ),
    "chip-matrix/README.md": (
        Table(
            "Chip | macOS | MLX | Operator | Words per row | Changed at first / middle / last "
            "| Solo vs M2 Max | Batched vs M2 Max",
            ops.chip_matrix,
        ),
    ),
    "quant-formats-m2-max.md": (
        Table(
            "Mode | Bits | Group | Stock FP16 | Stock BF16 | Fixed FP16 | Fixed BF16 | "
            "Solo FP16 | Solo BF16",
            studies.quant_formats,
        ),
    ),
    "kv-reuse-m2-max.md": (
        Table(
            "Worker | KV dtype | Prefix caching | Reference | Cache hits | "
            "ID exact | Chosen exact | Top exact",
            engine.kv_reuse,
        ),
    ),
    "rl-parity-m2-max.md": (
        Table(
            "Weights | Invariant sampling | Score dtype | Exact scores | Max gap | "
            "Mean KL (nats) | Decode (ms) | Forward (ms)",
            engine.parity,
        ),
        Table(
            "Weights | Teacher forward | Exact chosen scores | Exact vectors | Max absolute gap | "
            "First mismatch (prompt / step)",
            studies.teacher_forward,
        ),
    ),
    "worker-ablation/README.md": (_WORKER_ARMS,),
    "staggered-m2-max.md": (
        Table(
            "Token budget | Matching probes | Two probe chunks | Three probe chunks | "
            "Shared decode steps with late request",
            engine.staggered,
        ),
    ),
    "README.md": (
        Table(
            "Projection | Identical sequences | First differing token (one-based) | Max "
            "absolute logprob gap, first / all",
            ops.projection_ablation,
        ),
        Table(
            "Batch | Predicted ratio | Measured ratio | Measured minus predicted",
            studies.cached_decode,
        ),
        Table(
            "K \u00d7 N | First M with a mismatch | MLX vector limit | Output words differing at "
            "that M",
            ops.qmm_dispatch,
        ),
        Table(
            "Output dtype | Predicted family | Differing shapes / tested | Differing rows / "
            "tested | Differing words / tested",
            ops.dense_dispatch,
        ),
        Table(
            "Tokens per row | Batch | Median (ms) | Range (ms) | Tokens per second",
            ops.prefill_timing,
        ),
        Table(
            "Fixed projections | Minimum width 9 | Equal caches | Unequal K words | Unequal "
            "V words",
            ops.prefill_cache,
        ),
        Table(
            "Tokens per row | Batch | Stock tokens/s | Combined tokens/s | Latency ratio",
            ops.prefill_throughput,
        ),
        Table("Batch | Tokens | Native (ms) | Fixed (ms) | Fixed / native", ops.paged_decode),
        Table(
            "Checkpoint | Activation | Probe tokens / padded batch width | First differing "
            "tap | Max absolute gap at that tap | Taps compared",
            ops.bisect_ops,
        ),
    ),
    "acceptance/README.md": (
        Table(
            "Worker operations | Identical sequences | Wilson 95% interval | Identical "
            "chosen scores | Identical top-five lists",
            engine.agreement,
        ),
        Table("Position |", engine.divergence, engine.divergence_header),
        Table("What changed | Evidence | Scope", engine.evidence),
    ),
    "projection-schedules/README.md": (
        _GENERATION,
        Table("Schedule | Batch 1 | Batch 2 | Batch 8 | Batch 32", engine.cached_decode),
        Table("Schedule | Different", engine.readout, engine.readout_header),
    ),
    "qsa-m2-max.md": (
        Table(
            "Other work in the call | Query rows | KV splits | FP16 changes | BF16 changes "
            "| FP16 / BF16 changes with solo splits",
            ops.qsa,
        ),
        Table("Solo | Long neighbor | FP64", ops.qsa_difference),
        Table(
            "Dtype | Layout | Native exact | Direct exact | Segmented exact | Native µs | "
            "Direct ratio | Segmented ratio",
            ops.qsa_schedules,
        ),
    ),
    "../patches/mlx-7666ea5-invariant-qmm.md": (
        Table("K | N | Type | Bits | Group | M=1 | M=14 | M=32 | M=256", ops.mlx_qmm),
    ),
    "../patches/mlx-7666ea5-invariant-dense.md": (
        Table(
            "K | N | Type | M | Disabled ms | Enabled ms | Enabled / disabled | Enabled / locked",
            ops.mlx_dense,
        ),
    ),
    "spec-decode-m2-max.md": (
        Table("Method | Batch | Exact vs plain | Accepted / drafted", engine.spec_decode),
    ),
    "families-m2-max.md": (
        Table(
            "Family | Stock IDs | Stock chosen | Invariant IDs | Invariant chosen | "
            "Solo IDs vs stock",
            engine.families,
        ),
        Table("Single replacement | IDs | Chosen | Solo IDs vs stock", engine.llama_subsets),
    ),
}


def history(root: Path) -> str:
    """Group baseline placements by checkpoint, separately from timed worker runs."""
    summary = reproduce_baseline.summary(root)
    totals: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in summary["comparisons"]:
        counts = totals[row["model"], row["quantization"]]
        counts["pairs"] += row["pairs"]
        counts["matches"] += row["identical_pairs"]
    environments = {
        (r["chip"], r["packages"]["mlx"]["version"], r["packages"]["vllm-metal"]["version"])
        for r in summary["runtimes"]
    }
    if len(environments) != 1:
        raise ValueError("baseline checkpoint totals require one chip and package set")
    ((chip, mlx, metal),) = environments
    baseline = {
        "recorded_at": None,
        "chip": chip,
        "mlx": mlx,
        "vllm_metal": metal,
        "checkpoints": [
            {"model": name, "weights": weights, **counts}
            for (name, weights), counts in sorted(totals.items())
        ],
    }
    return (
        json.dumps({"baseline": baseline, "workers": engine.worker_history(root)}, indent=2) + "\n"
    )


REPORTS = {
    "../docs/research/answer-changes.svg": answer_figure,
    "history/m2-max.json": history,
    "../docs/tutorials/rl-on-a-mac.svg": studies.training_chart,
    "row-ops-m2-max-mlx-0.32.4.md": studies.row_ops,
    "sdpa-m2-max-mlx-0.32.4.md": studies.sdpa,
    "projection-cost-m2-max-mlx-0.32.5.md": studies.projection_cost,
    "locked-matmul-m2-max-mlx-0.32.4.md": studies.locked_matmul,
}


def documents(root: Path) -> Iterator[tuple[Path, str]]:
    """Generate the control and study reports from verified measurements."""
    fixture = root.parent / "tests/fixtures/fake-v1-1.jsonl"
    verify_source(fixture)
    manifest, records = read_run(fixture)
    pairs = compare_to_reference(records)
    yield fixture.with_suffix(".md"), render_markdown(summarize(pairs), pairs, manifest=manifest)
    for name, build in REPORTS.items():
        yield root / name, build(root)
    for name, tables in EMBEDDED.items():
        yield root / name, embedded(root, root / name, tables)
    yield from reproduce_baseline.documents(root)
    article = root.parent / "docs/blog/finding-nondeterminism.md"
    tables = (
        _TOKEN_FLIP,
        Table("Last real token in block 0 | Largest absolute FP16 difference", engine.prefill_taps),
    )
    yield article, embedded(root, article, tables)


def reproduce(root: Path, *, check: bool) -> list[Path]:
    """Finish validating every input before writing generated reports."""
    changes = {
        path: text
        for path, text in documents(root)
        if not path.exists() or path.read_bytes() != text.encode()
    }
    if not check:
        for path, text in changes.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return list(changes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on drift without editing files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "results"
    try:
        changed = reproduce(root, check=args.check)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for path in changed:
        print("Drift:" if args.check else "Updated:", path.relative_to(root.parent))
    if args.check and changed:
        raise SystemExit("Run make reproduce and inspect the changed reports.")
    if not changed:
        print("All archived reports match their verified inputs.")


if __name__ == "__main__":
    main()
