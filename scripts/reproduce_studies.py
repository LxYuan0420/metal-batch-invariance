"""Rebuild the standalone operator reports from archived CPU-readable records."""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from statistics import median

from examples.quant_formats import DTYPES, INPUTS, OUTPUTS, ROWS
from examples.rl.report import report
from mbi.kernels.quantized import QMM_FORMATS
from mbi.microbench.cost import CostCell, ProjectionCost, ProjectionShape
from mbi.microbench.cost_report import render_cost
from mbi.microbench.paired import PairedLatency
from mbi.microbench.row_report import render_row_report
from mbi.microbench.sdpa_report import render_table
from mbi.perf_stats import Slowdown, Trial, after_first_slowdown, slowdown
from mbi.prompts import PROMPT_COUNT, parse_prompts
from scripts.result_sources import read_json, verify_source

# The published dense timing protocol samples seven pairs at these three row counts.
_TIMED_ROWS = {1, 32, 256}
_REPEATS = 7
_FORWARD_LIMIT = 64
_FORWARD_ARMS = ("stock", "projection", "attention", "combined")


def quant_formats(root: Path) -> list[str]:
    """Rebuild the weight-only matrix from one complete set of Metal measurements."""
    study = read_json(root / "quant-formats-m2-max.json.gz")
    if study["shape"] != [ROWS, INPUTS, OUTPUTS]:
        raise ValueError("unexpected quantized projection dimensions")
    rows = []
    for (mode, bits, group), row in zip(QMM_FORMATS, study["formats"], strict=True):
        if (row["mode"], row["bits"], row["group"]) != (mode, bits, group):
            raise ValueError("unexpected quantized format or group size")
        counts = [row[dtype][op] for op in ("stock", "qmm", "solo_qmm") for dtype in DTYPES]
        if any(type(n) is not int or not 0 <= n <= ROWS * OUTPUTS for n in counts):
            raise ValueError("invalid projection mismatch count")
        values = " | ".join(map(str, counts))
        rows.append(f"| {mode} | {bits} | {group} | {values} |")
    return rows


def row_ops(root: Path) -> str:
    """Render bitwise agreement for each row-wise operator."""
    return render_row_report(read_json(root / "row-ops-m2-max-mlx-0.32.4.json.gz"))


def sdpa(root: Path) -> str:
    """Group the recorded attention mismatches by mask, shape and batch size."""
    return render_table(read_json(root / "sdpa-m2-max-mlx-0.32.4.json.gz"))


def _timings(samples: dict[str, list[float]]) -> PairedLatency:
    return PairedLatency(tuple(samples["stock_ms"]), tuple(samples["fixed_ms"]))


def _interval(value: Slowdown) -> str:
    return f"{value.ratio:.3f}\u00d7 ({value.ci_low:.3f}\u2013{value.ci_high:.3f})"


def solo_generation(root: Path) -> list[str]:
    """Recompute generation ratios from complete, matched pairs at each length."""
    rows = []
    for cell in read_json(root / "solo-decode-m2-max.json")["generation"]:
        earlier = [
            f"{_timings(cell[key]).median_ratio:.3f}\u00d7" if key in cell else "—"
            for key in ("original", "indexed", "tiled")
        ]
        batch, tokens = cell["batch"], cell["tokens"]
        off, on = ([Trial(**trial) for trial in cell["current"][arm]] for arm in ("off", "on"))
        after = after_first_slowdown(off, on, batch_size=batch, max_tokens=tokens)
        if after is None:
            raise ValueError("solo decode requires complete first-token and total timings")
        label = f"{batch} {cell['order']}" if "order" in cell else str(batch)
        rows.append(
            f"| {label} | {tokens} | {' | '.join(earlier)} | "
            f"{_interval(slowdown(off, on))} | {_interval(after)} |"
        )
    return rows


def solo_projections(root: Path) -> list[str]:
    """Scale paired per-call differences by the model's calls per decode step."""
    rows = []
    for group in read_json(root / "solo-decode-m2-max.json")["profile"]["groups"]:
        times = _timings(group["timing"])
        calls = group["calls"]
        rows.append(
            f"| {group['k']} → {group['n']} | {calls} | {median(times.stock_ms):.4f} "
            f"| {median(times.fixed_ms):.4f} | {calls * times.median_delta_ms:+.2f} |"
        )
    return rows


def dispatch_costs(root: Path) -> list[str]:
    """Recompute each on/off ratio from paired timings, including training steps."""
    training = read_json(root / "dispatch-policy-m2-max.json")
    rows = []
    for kind in ("dense", "qmm"):
        source = read_json(root / f"mlx-invariant-{kind}-m2-max-7666ea5.json.gz")
        forward = {
            str(row["m"]): row
            for row in source["rows"]
            if row["k"] == row["n"] == 4096
            and row["dtype"] == "float16"
            and (row["bits"], row["group"]) in ((None, None), (4, 64))
        }
        label = "Dense" if kind == "dense" else "Q4"
        step = "Dense SGD" if kind == "dense" else "Rank-16 adapter SGD through frozen Q4"
        for name, samples in ((f"{label} forward", forward), (step, training[kind]["steps"])):
            ratios = [_timings(samples[str(m)]).median_ratio for m in sorted(_TIMED_ROWS)]
            rows.append(f"| {name} | " + " | ".join(f"{r:.2f}\u00d7" for r in ratios) + " |")
    return rows


def _cost_cells(root: Path) -> list[CostCell]:
    """Recompute predictions from the original paired timings and layer call counts."""
    study = read_json(root / "projection-cost-m2-max-mlx-0.32.5.json.gz")
    cells = []
    for cell in study["cells"]:
        projections = tuple(
            ProjectionCost(
                ProjectionShape(**p["shape"]), p["calls_by_layer"], _timings(p["timing"])
            )
            for p in cell["projections"]
        )
        cells.append(CostCell(cell["batch_size"], projections, _timings(cell["step"])))
    return sorted(cells, key=lambda cell: cell.batch_size)


def projection_cost(root: Path) -> str:
    """Render the full cached decode and per-projection timing report."""
    return render_cost(_cost_cells(root))


def cached_decode(root: Path) -> list[str]:
    """Render the shorter comparison in the results index."""
    return [
        f"| {cell.batch_size} | {cell.predicted_ratio:.3f}\u00d7 | "
        f"{cell.measured_ratio:.3f}\u00d7 | {cell.residual_ratio:+.3f}\u00d7 |"
        for cell in _cost_cells(root)
    ]


def locked_matmul(root: Path) -> str:
    """Recount exact row comparisons and divide the recorded per-arm median latencies."""
    study = read_json(root / "locked-matmul-m2-max-mlx-0.32.4.json.gz")
    device = study["runtime"]["device_name"].removeprefix("Apple ")
    shapes = 0
    rows = []
    for series in study["series"]:
        measured = series["measurements"]
        shapes += len(measured)
        if not all(r["locked_bitwise_equal"] and r["locked_mismatches"] == 0 for r in measured):
            raise ValueError("fixed-order projection did not match every singleton")
        if {r["m"] for r in measured if "timing" in r} != _TIMED_ROWS:
            raise ValueError("unexpected timed row counts for fixed-order projection")
        for row in measured:
            if "timing" not in row:
                continue
            timing = row["timing"]
            if timing["repeats"] != _REPEATS:
                raise ValueError("unexpected repeat count for fixed-order projection")
            stock, fixed = timing["stock_median_ms"], timing["locked_median_ms"]
            rows.append(
                f"| {series['dtype']} | {series['k']} | {series['n']} | {row['m']} | "
                f"{stock:.4f} | {fixed:.4f} | {fixed / stock:.2f} |"
            )
    return (
        f"# Fixed-order dense matmul on {device}\n\n"
        "The built-in projection matched every row's independently evaluated singleton "
        f"across {shapes:,} shapes.\n"
        "A separate probe moved through the first, middle and last physical rows, "
        "including the singleton reference.\n"
        f"All {study['same_probe_positions']:,} distinct shape and slot combinations returned "
        "identical fp16 or bf16 storage words.\n\n"
        "For each input width K, output width N and dtype, the table reports seven synchronized "
        "stock and fixed-order calls per arm at three batch sizes M.\n"
        "Both arms were warmed on the same resident arrays. Their execution order alternated "
        "by pair.\n"
        "The ratio is fixed-order median time divided by stock median time. Device and runtime "
        "provenance are in the JSON.\n\n"
        "| Dtype | K | N | M | Stock (ms) | Fixed order (ms) | Ratio |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(rows) + "\n"
    )


def _check_scores(scores: list[float], count: int, prompt: str) -> None:
    if len(scores) != count or any(
        type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in scores
    ):
        raise ValueError(f"{prompt}: expected one finite logprob per emitted token")


def training_chart(root: Path) -> str:
    """Rebuild both curves from the recorded actions and their chosen logprobs."""
    run = read_json(root / "rl-training-m2-max.json.gz")
    if run["config"]["steps"] != 200 or run["config"]["group_size"] != 8:
        raise ValueError("expected 200 groups of eight actions")
    result = report(run)
    if not result.exact:
        raise ValueError("the archived matched policy differs from the sampler")
    return result.chart


def teacher_forward(root: Path) -> list[str]:
    """Recount chosen-score matches and sum the measured full-vector matches."""
    return [row for bits in (4, 8) for row in _forward_rows(root, bits)]


def _forward_rows(root: Path, bits: int) -> list[str]:
    study = read_json(root / f"rl-forward-m2-max-{bits}bit.json.gz")
    if study["model"] != f"mlx-community/Qwen2.5-0.5B-Instruct-{bits}bit":
        raise ValueError("wrong checkpoint for teacher-forward study")
    path = root.parent / "data/prompts.jsonl"
    corpus = verify_source(path)
    if study["prompts_sha256"] != hashlib.sha256(corpus).hexdigest():
        raise ValueError("teacher forward used a different prompt corpus")
    rows = study["rows"]
    expected = [p.prompt_id for p in parse_prompts(corpus, path)]
    if len(rows) != PROMPT_COUNT or [row["prompt_id"] for row in rows] != expected:
        raise ValueError("expected the full prompt corpus in order")
    if study["max_tokens"] != _FORWARD_LIMIT:
        raise ValueError("unexpected teacher-forward generation limit")
    total = 0
    for row in rows:
        ids = row["token_ids"]
        if len(ids) > _FORWARD_LIMIT or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"{row['prompt_id']}: invalid emitted token IDs")
        _check_scores(row["sampler"], len(ids), row["prompt_id"])
        if row["arms"].keys() != set(_FORWARD_ARMS):
            raise ValueError(f"{row['prompt_id']}: unexpected teacher-forward arms")
        total += len(ids)
    if not total:
        raise ValueError("no emitted tokens in teacher-forward study")

    lines = []
    for arm in _FORWARD_ARMS:
        exact = vectors = 0
        gap = 0.0
        first = None
        for row in rows:
            result = row["arms"][arm]
            sampled, chosen = row["sampler"], result["chosen"]
            _check_scores(chosen, len(sampled), row["prompt_id"])
            matches = 0
            for step, (left, right) in enumerate(zip(sampled, chosen, strict=True)):
                if struct.pack("d", left) == struct.pack("d", right):
                    matches += 1
                elif first is None:
                    first = f"{row['prompt_id']} / {step}"
                gap = max(gap, abs(left - right))
            count = result["exact_vectors"]
            if type(count) is not int or not 0 <= count <= matches:
                raise ValueError(f"{row['prompt_id']}: invalid exact vector count for {arm}")
            exact += matches
            vectors += count
        lines.append(
            f"| {bits}-bit | {arm.title()} | {exact}/{total} | {vectors}/{total} | "
            f"{gap:.6g} | {first or '—'} |"
        )
    return lines
