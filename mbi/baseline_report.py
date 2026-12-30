"""Summarize measured baseline cells and optional fixed-batch repeat-control runs."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mbi.backends.vllm_metal import VllmLimits
from mbi.batch import slots_for
from mbi.manifest import RunManifest
from mbi.metrics import (
    SMALL_SAMPLE_THRESHOLD,
    compare_to_reference,
    summarize,
    summarize_repeat_controls,
)
from mbi.prompts import file_sha256
from mbi.store import read_run
from mbi.sweep_report import SweepCellRun, markdown_label, read_sweep_cells, validate_target_ids
from mbi.types import Generation


@dataclass(frozen=True, order=True)
class Workload:
    """Keep measurements from different checkpoints or run conditions in separate rows."""

    runtime: int
    model: str
    quantization: str
    checkpoint: str
    batch_size: int
    prompt_tokens: int


@dataclass(frozen=True)
class CellEvidence:
    prompt_tokens: int
    slot: int
    prompts_sha256: str
    manifest_hash: str
    pairs: int
    identical_pairs: int
    identical_pairs_with_logprobs: int
    engine_notes: tuple[str, ...]


@dataclass
class Counts:
    """Accumulate observations while tracking the same target across physical slots."""

    pairs: int = 0
    identical: int = 0
    targets: dict[str, bool] = field(default_factory=dict)
    histogram: Counter[int] = field(default_factory=Counter)
    worst_gap: float | None = None
    cells: list[CellEvidence] = field(default_factory=list)

    def add(self, run: SweepCellRun) -> None:
        """Count only candidates matched to references in this physical cell."""
        pairs = compare_to_reference(run.rows)
        if len(pairs) != run.manifest.prompt_count:
            raise ValueError(f"unmatched targets in {run.digest}.jsonl")
        if self.cells and self.cells[0].prompts_sha256 != run.manifest.prompts_sha256:
            raise ValueError(f"different prompt corpora across slots in {run.digest}.jsonl")
        if self.targets and self.targets.keys() != {pair.prompt_id for pair in pairs}:
            raise ValueError(f"different target IDs across slots in {run.digest}.jsonl")
        stats = summarize(pairs)
        self.pairs += stats.n_pairs
        self.identical += stats.n_identical
        self.histogram.update(dict(stats.divergence_hist))
        if stats.max_abs_logprob is not None:
            self.worst_gap = max(self.worst_gap or 0.0, stats.max_abs_logprob)
        for row in pairs:
            self.targets[row.prompt_id] = self.targets.get(row.prompt_id, True) and row.identical
        self.cells.append(
            CellEvidence(
                run.cell.length,
                run.cell.slot,
                run.manifest.prompts_sha256,
                run.digest,
                stats.n_pairs,
                stats.n_identical,
                sum(pair.identical and pair.max_abs_logprob == 0.0 for pair in pairs),
                run.manifest.engine.notes if run.manifest.engine else (),
            )
        )


def _validate_evidence(rows: tuple[Generation, ...], path: Path) -> None:
    """Require the same per-token evidence in reference, candidate and control records."""
    for row in rows:
        if not row.completion.token_ids:
            raise ValueError(f"baseline requires nonempty token IDs in {path.name}")
        scores = row.completion.chosen_logprobs
        if len(scores) != row.output_tokens or any(
            score is None or not math.isfinite(score) for score in scores
        ):
            raise ValueError(f"missing or non-finite chosen logprob in {path.name}")


def _runtime(manifest: RunManifest) -> dict[str, object]:
    engine = asdict(manifest.engine) if manifest.engine else None
    if engine is not None:
        # Notes report observed outcomes such as a top-k shortfall.
        del engine["notes"]
    numeric_limits = {
        key: int(value)
        for key, value in VllmLimits.from_env(dict(manifest.env)).env
        if value.isascii() and value.isdecimal()
    }
    return {
        "backend": manifest.backend,
        "chip": manifest.chip,
        "machine": manifest.machine,
        "platform": manifest.platform,
        "python": manifest.python,
        "mbi_version": manifest.mbi_version,
        "packages": {name: asdict(revision) for name, revision in manifest.packages},
        "sampling": asdict(manifest.sampling),
        "invariant": asdict(manifest.invariant),
        "engine": engine,
        "requested_limits": numeric_limits,
    }


@dataclass(frozen=True)
class Control:
    runtime: int
    checkpoint: str | None
    quantization: str | None
    source: str
    source_sha256: str
    prompts_sha256: str
    batch_size: int
    slot: int
    targets: int
    repeats_per_target: int
    matches: int
    trials: int


def _controls(
    manifest: RunManifest,
    rows: tuple[Generation, ...],
    runtime: int,
    path: Path,
) -> list[Control]:
    if not manifest.repeat_control:
        return []
    shapes = {
        (size, slot) for size in manifest.batch_sizes for slot in slots_for(manifest.slots, size)
    }
    observed = {(r.batch_size, r.slot, r.prompt_index) for r in rows}
    if (
        manifest.prompt_count < 1
        or not shapes
        or len(rows) != manifest.prompt_count * len(shapes)
        or len(observed) != len(rows)
        or any((b, s) not in shapes or not 0 <= i < manifest.prompt_count for b, s, i in observed)
    ):
        raise ValueError(f"incomplete or duplicate repeat-control coverage in {path.name}")
    validate_target_ids(manifest.prompt_count, rows)
    evidence = summarize_repeat_controls({path.name: rows})
    checksum = file_sha256(path)
    return [
        Control(
            runtime,
            manifest.model,
            manifest.quantization,
            path.name,
            checksum,
            manifest.prompts_sha256,
            row.batch_size,
            row.slot,
            manifest.prompt_count,
            manifest.repeat_control,
            row.matches,
            row.trials,
        )
        for row in evidence
    ]


def write_summary(directory: Path, out: Path, control_paths: list[Path]) -> None:
    """Write a regenerable Markdown and JSON summary of completed sweep measurements."""
    runtimes: list[dict[str, object]] = []
    runtime_keys: dict[str, int] = {}
    groups: dict[Workload, Counts] = {}
    controls: list[Control] = []
    references: list[str] = []
    reference_notes: dict[str, tuple[str, ...]] = {}
    seen: set[tuple[Workload, int]] = set()

    def runtime_id(manifest: RunManifest, source: str) -> int:
        context = _runtime(manifest)
        # Environment differences separate runs; the raw manifest holds those values.
        key = json.dumps([context, dict(manifest.env)], sort_keys=True)
        if key not in runtime_keys:
            runtime_keys[key] = len(runtimes) + 1
            runtimes.append({"id": runtime_keys[key], **context, "example_manifest": source})
        return runtime_keys[key]

    for run in read_sweep_cells(directory):
        source = directory / f"{run.digest}.jsonl"
        _validate_evidence(run.rows, source)
        runtime = runtime_id(run.manifest, source.name)
        controls.extend(_controls(run.manifest, run.rows, runtime, source))
        c = run.cell
        key = Workload(runtime, c.model, c.quantization, c.checkpoint, c.batch_size, c.length)
        coordinate = (key, c.slot)
        if coordinate in seen:
            raise ValueError(f"duplicate logical sweep cell at {coordinate}")
        seen.add(coordinate)
        if c.batch_size == 1:
            references.append(run.digest)
            if run.manifest.engine and run.manifest.engine.notes:
                reference_notes[run.digest] = run.manifest.engine.notes
            continue
        groups.setdefault(key, Counts()).add(run)

    for path in control_paths:
        manifest, rows = read_run(path)
        _validate_evidence(rows, path)
        evidence = _controls(manifest, rows, runtime_id(manifest, path.name), path)
        if not evidence:
            raise ValueError(f"{path.name} contains no fixed-batch repeat control")
        controls.extend(evidence)
    if len({(row.source_sha256, row.batch_size, row.slot) for row in controls}) != len(controls):
        raise ValueError("duplicate repeat-control measurement")

    comparisons = []
    for workload, counts in sorted(groups.items()):
        passing = sum(counts.targets.values())
        with_scores = sum(cell.identical_pairs_with_logprobs for cell in counts.cells)
        pct = 100 * counts.identical / counts.pairs
        histogram = dict(sorted(counts.histogram.items()))
        slots = sorted(cell.slot for cell in counts.cells)
        small = sum(cell.pairs < SMALL_SAMPLE_THRESHOLD for cell in counts.cells)
        comparisons.append(
            {
                **asdict(workload),
                "reference_batch_size": 1,
                "unique_targets": len(counts.targets),
                "distinct_prompt_ids": len(counts.targets),
                "measured_slots": slots,
                "targets_identical_all_slots": passing,
                "pairs": counts.pairs,
                "identical_pairs": counts.identical,
                "identical_pairs_with_logprobs": with_scores,
                "pct_identical": pct,
                "first_divergence_histogram": histogram,
                "max_abs_chosen_logprob_gap": counts.worst_gap,
                "cells": [asdict(cell) for cell in counts.cells],
                "small_cells": small,
            }
        )
    result = {
        "comparisons": comparisons,
        "reference_only_cells": references,
        **({"reference_engine_notes": reference_notes} if reference_notes else {}),
        "repeat_controls": [asdict(c) for c in controls],
        "runtimes": runtimes,
    }
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, contents in (
            ("summary.md", render_summary(result)),
            ("summary.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
        ):
            path = Path(tmp) / name
            path.write_text(contents, encoding="utf-8")
        for name in ("summary.md", "summary.json"):
            (Path(tmp) / name).replace(out / name)


def render_summary(report: dict[str, Any]) -> str:
    """Render a baseline summary directly from the contents of summary.json."""
    lines = [
        "# Measured batch invariance",
        "",
        "Each candidate uses its own batch-one, slot-zero reference. An identical sequence "
        "matches every generated token ID. The stricter count also requires equal recorded "
        "chosen logprobs at every position, with no tolerance. "
        "A target is one prompt ID in one corpus checksum. "
        "Each row covers one input length. Slots repeat the same targets, so the pair "
        "rate across slots is descriptive. "
        "`mbi sweep-report SWEEP_ROOT` gives the rate and Wilson 95% interval for each "
        f"physical cell. Cells with fewer than {SMALL_SAMPLE_THRESHOLD} targets are marked small.",
        "",
        "| Runtime | Model | Quantization | Batch | Prompt tokens | Matching IDs | ID match rate | "
        "Matching IDs and chosen logprobs | "
        "Targets with matching IDs at every observed slot | First divergence (token index=count) | "
        "Worst chosen-logprob gap | Measured slots | Targets per cell | "
        "Small cells |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "--- | ---: | --- | ---: | ---: |",
    ]
    for row in report["comparisons"]:
        histogram = row["first_divergence_histogram"]
        distribution = ", ".join(f"{i}={n}" for i, n in histogram.items()) or "none"
        worst = row["max_abs_chosen_logprob_gap"]
        gap = "n/a" if worst is None else f"{worst:.6g}"
        slots = ",".join(map(str, row["measured_slots"]))
        targets = row["unique_targets"]
        lines.append(
            f"| {row['runtime']} | {markdown_label(row['model'])} | "
            f"{markdown_label(row['quantization'])} | "
            f"{row['batch_size']} | {row['prompt_tokens']} | "
            f"{row['identical_pairs']}/{row['pairs']} | {row['pct_identical']:.1f}% | "
            f"{row['identical_pairs_with_logprobs']}/{row['pairs']} | "
            f"{row['targets_identical_all_slots']}/{targets} | {distribution} | {gap} | "
            f"{slots} | {targets} | {row['small_cells']}/{len(row['cells'])} |"
        )

    lines.extend(
        [
            "",
            "First-divergence indices start at zero. The worst gap compares chosen "
            "logprobs at aligned output positions up to the shorter sequence.",
        ]
    )
    noted_cells = len(report.get("reference_engine_notes", {})) + sum(
        bool(cell["engine_notes"]) for row in report["comparisons"] for cell in row["cells"]
    )
    if noted_cells:
        lines.append(
            f"Engine notes are recorded for {noted_cells} measured cells in `summary.json`."
        )
    if report["repeat_controls"]:
        lines.extend(
            [
                "",
                "## Fixed-batch repeat controls",
                "",
                "| Runtime | Checkpoint | Quantization | Source | Batch | Slot | Targets | "
                "Repeats per target | Whole-batch matches / trials |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for control in report["repeat_controls"]:
            lines.append(
                f"| {control['runtime']} | {markdown_label(control['checkpoint'] or 'n/a')} | "
                f"{markdown_label(control['quantization'] or 'n/a')} | "
                f"{markdown_label(control['source'])} "
                f"(`{control['source_sha256'][:12]}`) | "
                f"{control['batch_size']} | {control['slot']} | "
                f"{control['targets']} | {control['repeats_per_target']} | "
                f"{control['matches']}/{control['trials']} |"
            )
    lines.extend(["", "## Measurement provenance", ""])
    for runtime in report["runtimes"]:
        details = (
            f"- Runtime {runtime['id']}: {runtime['backend']}, "
            f"{runtime['chip'] or runtime['machine']}, {runtime['platform']}, "
            f"Python {runtime['python']}. Example manifest: `{runtime['example_manifest']}`."
        )
        if runtime["engine"]:
            details += (
                f" Resolved engine settings: `{json.dumps(runtime['engine'], sort_keys=True)}`."
            )
        if runtime["requested_limits"]:
            details += (
                f" Requested limits: `{json.dumps(runtime['requested_limits'], sort_keys=True)}`."
            )
        lines.append(details)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--control", type=Path, action="append", default=[], metavar="PATH")
    args = parser.parse_args()
    write_summary(args.sweep_root, args.out, args.control)


if __name__ == "__main__":
    main()
