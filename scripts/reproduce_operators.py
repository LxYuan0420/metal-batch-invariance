"""Regenerate the measured operator tables in results/README.md from CPU-readable records."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Any

from examples.chip_matrix import probes
from mbi.metrics import first_divergence, logprob_gaps
from mbi.microbench.paired import PairedLatency
from mbi.microbench.qmm_dispatch import vector_limit
from mbi.microbench.runtime import MlxRuntime
from mbi.sweep_report import markdown_label
from scripts.result_sources import read_json

_ABLATION_BATCH = 32
_FIXED_PREFILL = "prefill-fixed-m2-max-mlx-0.32.5.json.gz"
_NS_PER_MS = 1_000_000
_NS_PER_SECOND = 1_000_000_000
_US_PER_MS = 1_000


def chip_matrix(root: Path) -> list[str]:
    """Separate agreement with a fixed reference from agreement within a device."""
    folder = root / "chip-matrix"
    baseline = folder / "m2-max.json"
    reference = probes(read_json(baseline))
    lines = []
    for path in sorted(folder.glob("*.json")):
        data = read_json(path)
        chip = markdown_label(data["chip"])
        for op, probe in probes(data).items():
            solo, *batch = probe.matches(reference[op])
            changes = " / ".join(map(str, probe.changed))
            against = f"{'same' if solo else 'changed'} | {sum(batch)}/{len(batch)}"
            if path == baseline:
                against = "reference | reference"
            lines.append(
                f"| {chip} | {data['macos_version']} | {data['runtime']['mlx_version']} "
                f"| `{op}` | {probe.words} | {changes} | {against} |"
            )
    return lines


def projection_ablation(root: Path) -> list[str]:
    """Compare each projection setting with its own singleton references."""
    runs = read_json(root / "projection-ablation-m2-max-mlx-0.32.4.json.gz")["runs"]
    rows = []
    for key, label in (("stock", "Stock"), ("qmm", "Fixed 16-row QMM")):
        records = runs[key]["records"]
        solo = {r["prompt_id"]: r for r in records if r["batch_size"] == 1}
        batch = {
            r["prompt_id"]: r
            for r in records
            if r["batch_size"] == _ABLATION_BATCH and r["slot"] == _ABLATION_BATCH - 1
        }
        total = runs[key]["manifest"]["prompt_count"]
        if not (solo.keys() == batch.keys() and len(solo) == total and len(records) == 2 * total):
            raise ValueError(f"incomplete projection comparison for {key}")
        changes = []
        first = worst = 0.0
        for prompt in sorted(batch):
            ref, row = solo[prompt], batch[prompt]
            index = first_divergence(ref["token_ids"], row["token_ids"])
            if index is not None:
                changes.append(f"`{prompt}` at {index + 1}")
            left, right = ref["chosen_logprobs"], row["chosen_logprobs"]
            gap, _ = logprob_gaps(left, right)
            if gap is None or left[0] is None or right[0] is None:
                raise ValueError(f"missing logprobs for {prompt}")
            first = max(first, abs(left[0] - right[0]))
            worst = max(worst, gap)
        rows.append(
            f"| {label} | {total - len(changes)}/{total} | {', '.join(changes)} "
            f"| {first:.4g} / {worst:.4g} |"
        )
    return rows


def qmm_dispatch(root: Path) -> list[str]:
    """Compare the measured first mismatch with the pinned MLX dispatch rule."""
    study = read_json(root / "qmm-m2-max-mlx-0.32.4.json.gz")
    runtime = MlxRuntime(**study["runtime"])
    fractions: dict[tuple[int, int, int], list[float]] = defaultdict(list)
    for series in study["series"]:
        n = series["n"]
        first = min(
            (row for row in series["measurements"] if any(row["mismatches"])),
            key=lambda row: row["m"],
        )
        fraction = sum(first["mismatches"]) / (len(first["slots"]) * n)
        fractions[series["k"], n, first["m"]].append(fraction)
    return [
        f"| {k} \u00d7 {n} | {m} | {vector_limit(runtime, k, n)} "
        f"| {min(values) * 100:.1f}\u2013{max(values):.1%} |"
        for (k, n, m), values in fractions.items()
    ]


def dense_dispatch(root: Path) -> list[str]:
    """Aggregate shape, row and word counts by output format and predicted family."""
    study = read_json(root / "dense-m2-max-mlx-0.32.4.json.gz")
    groups: dict[tuple[str, str], list[tuple[int, int, int, int]]] = defaultdict(list)
    for series in study["series"]:
        for row in series["measurements"]:
            groups[series["dtype"], row["predicted_path"]].append(
                (row["mismatches"], row["mismatching_rows"], row["m"], row["m"] * series["n"])
            )
    lines = []
    # Preserve the order of dtypes in the source and the order of first dispatch.
    order = list(dict.fromkeys(dtype for dtype, _ in groups))
    for dtype, family in sorted(groups, key=lambda key: order.index(key[0])):
        samples = groups[dtype, family]
        words, affected, batch, size = zip(*samples, strict=True)
        differing = sum(count > 0 for count in words)
        lines.append(
            f"| {dtype} | `{family}` | {differing:,} / {len(samples):,} "
            f"| {sum(affected):,} / {sum(batch):,} | {sum(words):,} / {sum(size):,} |"
        )
    return lines


def _throughput(cell: dict[str, Any]) -> float:
    return cell["prefix_tokens"] * cell["batch_size"] * _NS_PER_SECOND / median(cell["samples_ns"])


def prefill_timing(root: Path) -> list[str]:
    """Report median latency and the range of measured prefill calls."""
    study = read_json(root / "prefill-metal-m2-max-mlx-0.32.4.json.gz")
    lines = []
    for cell in study["timing"]:
        ms = [sample / _NS_PER_MS for sample in cell["samples_ns"]]
        lines.append(
            f"| {cell['prefix_tokens']} | {cell['batch_size']} | {median(ms):.3f} "
            f"| {min(ms):.3f}\u2013{max(ms):.3f} | {_throughput(cell):.1f} |"
        )
    return lines


def prefill_cache(root: Path) -> list[str]:
    """Count complete cache matches as well as separate K and V word mismatches."""
    lines = []
    for run in read_json(root / _FIXED_PREFILL).values():
        cache = run["cache"]
        fixed = "On" if run.get("fixed_projections") else "Off"
        padded = "On" if run["pad_short"] else "Off"
        equal = sum(row["k_mismatches"] == row["v_mismatches"] == 0 for row in cache)
        k = sum(row["k_mismatches"] for row in cache)
        v = sum(row["v_mismatches"] for row in cache)
        lines.append(f"| {fixed} | {padded} | {equal}/{len(cache)} | {k:,} | {v:,} |")
    return lines


def prefill_throughput(root: Path) -> list[str]:
    """Match stock and fixed timing samples by prefix length and batch size."""
    runs = read_json(root / _FIXED_PREFILL)
    fixed = {
        (c["prefix_tokens"], c["batch_size"]): _throughput(c) for c in runs["combined"]["timing"]
    }
    lines = []
    for cell in runs["stock"]["timing"]:
        tokens, batch = cell["prefix_tokens"], cell["batch_size"]
        before, after = _throughput(cell), fixed[tokens, batch]
        lines.append(
            f"| {tokens} | {batch} | {before:.1f} | {after:.1f} | {before / after:.2f}\u00d7 |"
        )
    return lines


def paged_decode(root: Path) -> list[str]:
    """Report the median of paired ratios independently of each arm's median."""
    cells = read_json(root / "fixed-paged-decode-m2-max-v0.34.0.json.gz")["cells"]
    lines = []
    for cell in cells:
        pair = PairedLatency(
            tuple(t / _NS_PER_MS for t in cell["stock_ns"]),
            tuple(t / _NS_PER_MS for t in cell["fixed_ns"]),
        )
        lines.append(
            f"| {cell['batch_size']} | {cell['sequence_length']} | {median(pair.stock_ms):.4f} "
            f"| {median(pair.fixed_ms):.4f} | {pair.median_ratio:.3f} |"
        )
    return lines


def bisect_ops(root: Path) -> list[str]:
    """Locate the first unequal tap in execution order."""
    lines = []
    for run in read_json(root / "bisect-ops-m2-max-mlx-0.32.5.json.gz")["runs"]:
        checkpoint = run["checkpoint"]
        name = checkpoint["repo"].split("/")[-1]
        if checkpoint["model_type"] == "llama":
            name += " (Llama)"
        first = next((op for op in run["ops"] if not op["bitwise_equal"]), None)
        if first is None:
            raise ValueError(f"no unequal tap for {name}")
        dtype = {"float16": "fp16", "bfloat16": "bf16"}[first["dtype"]]
        gap = Decimal(str(first["max_abs_diff"]))
        lines.append(
            f"| {name} | {dtype} | {run['probe_tokens']} / {run['batch_token_width']} "
            f"| `{first['name']}` | {gap:f} | {len(run['ops'])} |"
        )
    return lines


def _qsa_layouts(report: dict[str, Any]) -> dict[str, str]:
    """Require one observation of each launch layout in both storage formats."""
    labels = {
        "solo": "None, repeated solo",
        "short_neighbor": "Decode at 32 tokens",
        "long_neighbor": f"Decode at {report['context']:,} tokens",
        "long_neighbor_first": "Same long neighbor, reversed rows",
        "mixed": "31 prefill rows plus the decode row",
    }
    for dtype in ("float16", "bfloat16"):
        samples = report["results"].get(dtype, [])
        if sorted(s["case"] for s in samples) != sorted(labels):
            raise ValueError(f"missing or duplicate QSA layouts for {dtype}")
    return labels


def qsa(root: Path) -> list[str]:
    """Compare native and solo-split words for both storage formats."""
    report = read_json(root / "qsa-m2-max.json")
    samples = report["results"]
    labels = _qsa_layouts(report)
    rows = []
    for fp, bf in zip(samples["float16"], samples["bfloat16"], strict=True):
        if any(fp[key] != bf[key] for key in ("case", "rows", "slot", "splits")):
            raise ValueError("QSA launch layouts differ between storage formats")
        counts = [r["changed_with_solo_splits"] for r in (fp, bf)]
        fixed = "—" if counts == [None, None] else " / ".join(map(str, counts))
        rows.append(
            f"| {labels[fp['case']]} | {fp['rows']} | {fp['splits']} | "
            f"{fp['changed_words']} | {bf['changed_words']} | {fixed} |"
        )
    return rows


def qsa_difference(root: Path) -> list[str]:
    """Show the BF16 first difference and its FP64 reference."""
    cases = read_json(root / "qsa-m2-max.json")["results"]["bfloat16"]
    diff = next(row for row in cases if row["case"] == "long_neighbor")["first_difference"]
    return [f"| {diff['solo']} | {diff['batch']} | {diff['fp64']} |"]


def _qsa_exact(exact: int, sample: dict[str, Any]) -> str:
    if type(exact) is not int or not 0 <= exact <= sample["rows"]:
        raise ValueError(f"invalid QSA exact rows for {sample['case']}")
    return f"{exact}/{sample['rows']}"


def _qsa_schedule(sample: dict[str, Any], name: str, pairs: int) -> tuple[str, PairedLatency]:
    """Each schedule has its own singleton comparison and paired native trials."""
    control = sample[name]
    exact = _qsa_exact(control["exact_rows"], sample)
    timing = control["timing"]
    pair = PairedLatency(tuple(timing["stock_ms"]), tuple(timing["fixed_ms"]))
    for arm in (pair.stock_ms, pair.fixed_ms):
        if len(arm) != pairs or any(
            type(t) not in (float, int) or not isfinite(t) or t <= 0 for t in arm
        ):
            raise ValueError(f"invalid QSA timing samples for {name} {sample['case']}")
    return exact, pair


def qsa_schedules(root: Path) -> list[str]:
    """Report direct and segmented agreement with their respective singleton references."""
    report = read_json(root / "qsa-m2-max.json")
    pairs = report.get("timing_pairs")
    if type(pairs) is not int or pairs < 1:
        raise ValueError("the QSA report requires paired timing samples")
    _qsa_layouts(report)
    rows = []
    for dtype, label in (("float16", "FP16"), ("bfloat16", "BF16")):
        for sample in report["results"][dtype]:
            native = _qsa_exact(sample["native_exact_rows"], sample)
            direct_rows, direct = _qsa_schedule(sample, "direct", pairs)
            segmented_rows, segmented = _qsa_schedule(sample, "segmented", pairs)
            rows.append(
                f"| {label} | `{sample['case']}` | {native} | {direct_rows} | "
                f"{segmented_rows} | "
                f"{median(direct.stock_ms) * _US_PER_MS:.1f} | "
                f"{direct.median_ratio:.2f}\u00d7 | {segmented.median_ratio:.2f}\u00d7 |"
            )
    return rows


def _ratio(row: dict[str, Any], reference: str = "stock_ms") -> float:
    return PairedLatency(tuple(row[reference]), tuple(row["fixed_ms"])).median_ratio


def mlx_dense(root: Path) -> list[str]:
    """Recompute both dense latency ratios from the two sets of paired samples."""
    return [
        f"| {r['k']} | {r['n']} | {r['dtype']} | {r['m']} | "
        f"{median(r['stock_ms']):.4f} | {median(r['fixed_ms']):.4f} | "
        f"{_ratio(r):.2f}\u00d7 | {_ratio(r['against_locked'], 'locked_ms'):.3f}\u00d7 |"
        for r in read_json(root / "mlx-invariant-dense-m2-max-7666ea5.json.gz")["rows"]
    ]


def mlx_qmm(root: Path) -> list[str]:
    """Group measured QMV ratios by row count within each projection format."""
    cells: dict[tuple[int, int, str, int, int], dict[int, float]] = defaultdict(dict)
    for r in read_json(root / "mlx-invariant-qmm-m2-max-7666ea5.json.gz")["rows"]:
        key = (r["k"], r["n"], r["dtype"], r["bits"], r["group"])
        cells[key][r["m"]] = _ratio(r)
    return [
        "| "
        + " | ".join(map(str, key))
        + " | "
        + " | ".join(f"{values[m]:.2f}\u00d7" for m in (1, 14, 32, 256))
        + " |"
        for key, values in cells.items()
    ]
