"""Recompute worker acceptance and projection schedules from the recorded runs."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any

from mbi.manifest import RunManifest
from mbi.metrics import first_divergence, wilson_interval
from mbi.microbench.paired import PairedLatency
from mbi.perf_stats import paired_slowdown
from mbi.store import read_run
from mbi.sweep_report import markdown_label
from mbi.types import Generation
from scripts.result_sources import read_json, verify_source

_STOCK = "acceptance/off.jsonl.gz"
_FIXED = "acceptance/on.jsonl.gz"
_WORKER = "projection-schedules/tile32.jsonl.gz"
_SCHEDULES = "projection-schedules/decode-schedules.json.gz"
_COST = "projection-cost-m2-max-mlx-0.32.5.json.gz"
_BATCH = 32
_FAMILY_TRIALS = 16
_FAMILY_MAX_TOKENS = 16
_PAGED = "vllm_metal.paged_decode"
_QMM = "vllm_metal.qmm_tile32"
_INVARIANT_OPS = (_PAGED, _QMM)
_ARMS = {
    "Stock": "stock",
    "Paged decode": "paged_decode",
    "QMM": "qmm",
    "Both": "paged_decode-qmm",
}


@dataclass(frozen=True)
class _Run:
    seconds: dict[tuple[str, int], float]
    solo_ids: dict[str, tuple[int, ...]]
    manifest: RunManifest
    positions: Counter[int]
    tokens: int
    chosen: int
    top: int

    @property
    def prompts(self) -> int:
        return len(self.solo_ids)

    @property
    def matches(self) -> int:
        return self.prompts - self.positions.total()

    def elapsed(self, batch: int) -> float:
        return sum(t for (_, b), t in self.seconds.items() if b == batch)


_MAX_RUN_BYTES = 16 * 1024 * 1024  # The 100-prompt top-five archives expand to about 3.5 MB.


def read_paired_run(archive: bytes) -> tuple[RunManifest, dict[tuple[str, int], Generation]]:
    """Read a bounded gzip recording and match each target to its solo row."""
    with gzip.GzipFile(fileobj=BytesIO(archive), mode="rb") as stream:
        payload = stream.read(_MAX_RUN_BYTES + 1)
    if len(payload) > _MAX_RUN_BYTES:
        raise ValueError("worker run exceeds 16 MiB uncompressed")
    with TemporaryDirectory() as temp:
        source = Path(temp) / "run.jsonl"
        source.write_bytes(payload)
        manifest, rows = read_run(source)
    indexed = {(r.prompt_id, r.batch_size): r for r in rows}
    prompts = {r.prompt_id for r in rows}
    expected = {(p, b) for p in prompts for b in (1, _BATCH)}
    if (
        len(prompts) != manifest.prompt_count
        or indexed.keys() != expected
        or len(indexed) != len(rows)
        or any(r.slot != 0 for r in rows)
    ):
        raise ValueError("expected one solo and one slot-zero batch record per prompt")
    return manifest, indexed


def _run(path: Path) -> _Run:
    """Count exact matches and first token changes for a worker."""
    manifest, indexed = read_paired_run(verify_source(path))
    prompts = {prompt for prompt, _ in indexed}
    positions: Counter[int] = Counter()
    tokens = chosen = top = 0
    for prompt in prompts:
        solo = indexed[prompt, 1].completion
        mixed = indexed[prompt, _BATCH].completion
        first = first_divergence(solo.token_ids, mixed.token_ids)
        if first is not None:
            positions[first + 1] += 1
        tokens += len(solo.token_ids)
        chosen += sum(
            a == b for a, b in zip(solo.chosen_logprobs, mixed.chosen_logprobs, strict=True)
        )
        top += sum(a == b for a, b in zip(solo.top_logprobs, mixed.top_logprobs, strict=True))
    times = {key: row.latency_s for key, row in indexed.items()}
    ids = {p: indexed[p, 1].completion.token_ids for p in prompts}
    return _Run(times, ids, manifest, positions, tokens, chosen, top)


def kv_reuse(root: Path) -> list[str]:
    """Count agreement only when each probe reused exactly the intended prefix."""
    runs = read_json(root / "kv-reuse-m2-max.json")["runs"]
    modes = (False, True)
    settings = Counter(product(("bfloat16", "fp8"), modes))
    if Counter(run["invariant"] for run in runs) != Counter(modes):
        raise ValueError("expected stock and invariant KV reuse runs")
    rows = []
    for run in runs:
        worker = "Invariant" if run["invariant"] else "Stock"
        cells = run["cells"]
        if Counter((c["kv_cache_dtype"], c["prefix_caching"]) for c in cells) != settings:
            raise ValueError(f"incomplete or duplicate KV reuse cells for {worker}")
        for cell in cells:
            enabled = cell["prefix_caching"]
            label = f"| {worker} | {cell['kv_cache_dtype']} | {'On' if enabled else 'Off'} |"
            if "unsupported" in cell:
                rows.append(f"{label} Unsupported | — | — | — | — |")
                continue
            cases = cell["comparisons"]
            if Counter(c["prefix"] for c in cases) != {16: 5, 32: 5, 64: 5, 128: 5}:
                raise ValueError(f"expected five probes at each prefix length for {label}")
            if any(c["hit"] != (c["prefix"] if enabled else 0) for c in cases):
                raise ValueError(f"unexpected cache hit length for {label}")
            hits = sum(c["hit"] > 0 for c in cases)
            for reference, prefix in (("Cold", ""), ("Solo primer", "primer_")):
                counts = [hits]
                for key in ("first_token", "first_score", "first_top"):
                    counts.append(sum(c[prefix + key] is None for c in cases))
                rates = "".join(f" {count}/{len(cases)} |" for count in counts)
                rows.append(f"{label} {reference} |{rates}")
    return rows


def parity(root: Path) -> list[str]:
    """Report full-forward gaps and the synchronized cost of each MLX-LM arm."""
    captures = read_json(root / "rl-parity-m2-max.json")
    lines = []
    for capture in captures:
        for mode, run in capture["measurements"].items():
            metrics = run["metrics"]
            lines.append(
                f"| {capture['weights']} | {mode} | {run['score_dtype']} | "
                f"{metrics['exact']}/{metrics['tokens']} | {metrics['max_abs_gap']:.6g} | "
                f"{metrics['mean_kl']:.6g} | {run['median_sample_seconds'] * 1000:.2f} | "
                f"{run['median_forward_seconds'] * 1000:.2f} |"
            )
    return lines


def token_flip(root: Path) -> list[str]:
    """Compare the two leading stock candidates at the first different ID."""
    probe = "p003"
    pairs = {}
    for label, arm in _ARMS.items():
        _, records = read_paired_run(
            verify_source(root / "worker-ablation/short" / f"{arm}.jsonl.gz")
        )
        pairs[label] = (records[probe, 1].completion, records[probe, _BATCH].completion)
    solo, mixed = pairs["Stock"]
    index = first_divergence(solo.token_ids, mixed.token_ids)
    if index is None:
        raise ValueError(f"{probe}: expected a stock divergence")
    prefix = solo.token_ids[:index]
    left, right = solo.token_ids[index], mixed.token_ids[index]
    lines = []
    for label, (solo, mixed) in pairs.items():
        gaps = []
        for row in (solo, mixed):
            if row.token_ids[:index] != prefix:
                raise ValueError(f"{probe}: different prefix for {label}")
            scores = {item.token_id: item.logprob for item in row.top_logprobs[index]}
            gap = scores[left] - scores[right]
            gaps.append(f"{gap:+}" if gap else "0")
        lines.append(
            f"| {label} | {solo.token_ids[index]} | {mixed.token_ids[index]} | "
            f"{gaps[0]} | {gaps[1]} |"
        )
    return lines


def prefill_taps(root: Path) -> list[str]:
    """Read the attention boundary at the last real position of the traced prompt."""
    capture = read_json(root / "bisect-p003-m2-max.json")
    taps = {t["name"]: t["max_abs_diff"] for t in capture["mlx_lm_operations"]["ops"]}
    attention = "layers.0.self_attn."
    qkv = max(taps[attention + op + "_proj"] for op in "qkv")
    return [
        f"| Input normalization | {taps['layers.0.input_layernorm']:g} |",
        f"| Query, key and value projections | {qkv:g} |",
        f"| Attention output before output projection | {taps[attention + 'attention_output']:g} |",
        f"| Output projection | {taps[attention + 'o_proj']:g} |",
    ]


def worker_ablation(root: Path) -> list[str]:
    """Measure each subset against its own solo reference and the original stock solo."""
    study = root / "worker-ablation"
    short = verify_source(root.parent / "data/prompts.jsonl")
    transition = gzip.decompress(verify_source(study / "512.jsonl.gz"))
    rows = []
    for label, directory, corpus in (
        ("Short", "short", short),
        ("512 tokens", "transition", transition),
    ):
        digest = hashlib.sha256(corpus).hexdigest()
        runs = {name: _run(study / directory / f"{arm}.jsonl.gz") for name, arm in _ARMS.items()}
        stock = runs["Stock"].solo_ids
        for name, run in runs.items():
            if run.manifest.prompts_sha256 != digest or run.solo_ids.keys() != stock.keys():
                raise ValueError(f"worker corpus mismatch in {directory}/{name}")
            same = sum(tokens == stock[p] for p, tokens in run.solo_ids.items())
            rows.append(
                f"| {label} | {name} | {run.matches}/{run.prompts} | {run.chosen:,}/{run.tokens:,} "
                f"| {run.top:,}/{run.tokens:,} | {same}/{run.prompts} |"
            )
    return rows


def staggered(root: Path) -> list[str]:
    """Count scheduled mixed prefill chunks and shared decode steps for each budget."""
    records = gzip.decompress(verify_source(root / "staggered-m2-max.jsonl.gz"))
    counts: dict[int, Counter[str]] = {}
    for record in map(json.loads, records.splitlines()):
        stats = counts.setdefault(record["max_num_batched_tokens"], Counter())
        steps = record["mixed_steps"]
        chunks = sum("probe" in step["prefill"] for step in steps)
        if chunks not in (2, 3):
            raise ValueError(f"unexpected prefill chunk count for seed {record['seed']}")
        stats["probes"] += 1
        stats["matches"] += int(record["solo"] == record["mixed"])
        stats[f"chunks_{chunks}"] += 1
        stats["shared"] += sum({"probe", "late"} <= set(step["decode"]) for step in steps)
    return [
        f"| {budget} | {s['matches']}/{s['probes']} | {s['chunks_2']} | {s['chunks_3']} "
        f"| {s['shared']} |"
        for budget, s in sorted(counts.items())
    ]


def agreement(root: Path) -> list[str]:
    """Compare whole token sequences and exact per-position score records."""
    rows = []
    for label, path in (("Stock", _STOCK), ("Fixed QMM and paged decode", _FIXED)):
        run = _run(root / path)
        low, high = wilson_interval(run.matches, run.prompts)
        rows.append(
            f"| {label} | {run.matches}/{run.prompts} | "
            f"{100 * low:.1f}\u2013{round(100 * high, 1):g}% | "
            f"{run.chosen:,}/{run.tokens:,} | {run.top:,}/{run.tokens:,} |"
        )
    return rows


def divergence_header(root: Path) -> str:
    """Label the observed first divergences with one-based token positions."""
    positions = sorted(_run(root / _STOCK).positions)
    return "| Position | " + " | ".join(map(str, positions)) + " |"


def divergence(root: Path) -> list[str]:
    """Count stock failures at each observed first divergence."""
    hist = _run(root / _STOCK).positions
    return ["| Prompts | " + " | ".join(str(hist[p]) for p in sorted(hist)) + " |"]


def _step_ratios(study: dict[str, Any]) -> dict[int, float]:
    return {
        cell["batch_size"]: PairedLatency(**cell["step"]).median_ratio for cell in study["cells"]
    }


def evidence(root: Path) -> list[str]:
    """Separate end-to-end worker cost from isolated measurements."""
    stock = _run(root / _STOCK)
    fixed = _run(root / _FIXED)
    ratio = fixed.elapsed(_BATCH) / stock.elapsed(_BATCH)
    study = read_json(root / _COST)
    step = _step_ratios(study)[_BATCH]
    version = study["runtime"]["mlx_version"]
    return [
        f"| Both replacements | {stock.matches} to {fixed.matches} identical sequences, "
        f"{ratio:.3f}\u00d7 aggregate latency | This engine run |",
        f"| QMM alone | [{step:.3f}\u00d7 per cached decode step at batch {_BATCH}]"
        f"(../{_COST.removesuffix('.json.gz')}.md) | Separate MLX-LM measurement, MLX {version} |",
        "| Paged decode alone | [Fixed and native kernel timings]"
        "(../README.md#fixed-partition-decode-on-m2-max)"
        " | Isolated attention with resident KV pages |",
    ]


def _measured_workers(root: Path) -> dict[str, _Run]:
    """Return only schedules with their own generation records, in measurement order."""
    return {
        "Stock": _run(root / _STOCK),
        "Fixed 16": _run(root / _FIXED),
        "Fixed 32 worker": _run(root / _WORKER),
    }


def worker_history(root: Path) -> list[dict[str, Any]]:
    """Compare the time for all batch-32 calls and preserve the stock solo comparison."""
    runs = _measured_workers(root)
    stock = runs["Stock"]
    rows = []
    for name, run in runs.items():
        manifest = run.manifest
        if (
            manifest.prompts_sha256 != stock.manifest.prompts_sha256
            or run.solo_ids.keys() != stock.solo_ids.keys()
            or manifest.model != stock.manifest.model
            or manifest.sampling != stock.manifest.sampling
            or manifest.chip != stock.manifest.chip
        ):
            raise ValueError(f"worker workloads differ for {name}")
        packages = dict(manifest.packages)
        elapsed = run.elapsed(_BATCH)
        rows.append(
            {
                "name": name,
                "recorded_at": manifest.created_at,
                "chip": manifest.chip,
                "mlx": packages["mlx"].version,
                "vllm_metal": packages["vllm-metal"].version,
                "model": manifest.model,
                "batch": _BATCH,
                "pairs": run.prompts,
                "matches": run.matches,
                "changed_solo": sum(ids != stock.solo_ids[p] for p, ids in run.solo_ids.items()),
                "seconds": round(elapsed, 6),
                "time_vs_stock": round(elapsed / stock.elapsed(_BATCH), 6),
            }
        )
    return rows


def worker_costs(root: Path) -> list[str]:
    """Keep the corpus total separate from paired repetitions of one batch."""
    stock, _, fixed = worker_history(root)
    measurements = read_json(root / "dispatch-policy-m2-max.json")["worker"]
    off, on = measurements["stock_s"], measurements["fixed_s"]
    cost = paired_slowdown(off, on)
    return [
        f"| {stock['pairs']} requests with different targets, total | {stock['seconds']:.2f} s "
        f"| {fixed['seconds']:.2f} s | {fixed['time_vs_stock']:.3f}\u00d7 |",
        f"| {cost.repeats} alternating pairs, median per arm | {median(off):.3f} s "
        f"| {median(on):.3f} s | {cost.ratio:.3f}\u00d7 |",
    ]


def generation(root: Path) -> list[str]:
    """Sum the full solo and batched calls for each projection schedule."""
    measured = _measured_workers(root)
    stock, fixed = measured["Stock"], measured["Fixed 16"]
    trial = read_json(root / _SCHEDULES)["engine_trial"]
    times = {(r["prompt_id"], r["batch_size"]): r["latency_s"] for r in trial["latencies"]}
    # The trial stores timing overrides and refers to the 16-row control's generations.
    if (
        trial["generation_records_ref"] != "control fixed 16-row run except latency_s"
        or len(times) != len(trial["latencies"])
        or times.keys() != fixed.seconds.keys()
    ):
        raise ValueError("trial timings must cover the same prompts and batches as the control")
    runs = {
        "Stock": stock,
        "Fixed 16": fixed,
        f"Fixed {trial['tile_rows']} trial": replace(fixed, seconds=times),
        "Fixed 32 worker": measured["Fixed 32 worker"],
    }
    return [
        f"| {name} | {run.elapsed(1):.2f} s | {run.elapsed(_BATCH):.2f} s | "
        f"{run.elapsed(_BATCH) / stock.elapsed(_BATCH):.3f}\u00d7 | {run.matches}/{run.prompts} |"
        for name, run in runs.items()
    ]


def cached_decode(root: Path) -> list[str]:
    """Recompute the median paired decode ratio for each schedule."""
    studies = read_json(root / _SCHEDULES)["cached_decode"]
    labels = {
        "padded": "16-row tiles",
        "tile32": "32-row tiles",
        "vector": "One vector per matrix",
        "batched16": "Shared weights over 16-row matrices",
    }
    rows = []
    for arm, label in labels.items():
        ratios = _step_ratios(studies[arm])
        values = " | ".join(f"{ratios[b]:.3f}\u00d7" for b in (1, 2, 8, 32))
        rows.append(f"| {label} | {values} |")
    return rows


def _readout(root: Path) -> dict[tuple[str, str], dict[str, int]]:
    trials = read_json(root / _SCHEDULES)["tied_readout"]
    return {
        (name, r["arm"]): r for name, trial in trials.items() for r in trial if r["rows"] == _BATCH
    }


def readout_header(root: Path) -> str:
    """Recover the size of the sampled output from its FP16 byte count."""
    # The tied readout records FP16 storage sizes in bytes.
    words = _readout(root)["padded", "vector"]["output_bytes"] // 2
    return f"| Schedule | Different output words out of {words:,} |"


def readout(root: Path) -> list[str]:
    """Compare each tied vocabulary head schedule with stock solo output."""
    trials = _readout(root)
    cases = {
        "Vector": ("padded", "vector"),
        "16-row tiles": ("padded", "padded"),
        "32-row tiles": ("tile32", "padded"),
    }
    return [f"| {name} | {trials[key]['vs_stock_solo_words']:,} |" for name, key in cases.items()]


def spec_decode(root: Path) -> list[str]:
    """Compare each verified speculative output with plain decode at the same batch size."""
    return speculative_rows(read_json(root / "spec-decode-m2-max.json"))


def speculative_rows(runs: dict[str, Any]) -> list[str]:
    """Match active draft probes to the same requests in a plain worker."""
    probes = range(8)
    batches = (1, len(probes))
    expected = {(batch, index) for batch in batches for index in probes}

    def cases(method: str) -> dict[tuple[int, int], dict[str, Any]]:
        run = runs[method]
        if tuple(sorted(run["operations"])) != _INVARIANT_OPS:
            raise ValueError(f"missing invariant worker bindings for {method}")
        records = run["cases"]
        by_key = {(r["batch"], r["index"]): r for r in records}
        if by_key.keys() != expected or len(records) != len(expected):
            raise ValueError(f"incomplete or duplicate speculative decode cases for {method}")
        for record in records:
            accepted, drafted = record["accepted"], record["drafted"]
            valid = accepted == drafted == 0 if method == "plain" else 0 < accepted <= drafted
            if not valid:
                raise ValueError(f"invalid draft counts for {method}")
            if len(bytes.fromhex(record["digest"])) != hashlib.sha256().digest_size:
                raise ValueError(f"invalid output digest for {method}")
        return by_key

    plain = cases("plain")
    rows = []
    for method in ("ngram", "draft_model"):
        candidate = cases(method)
        for batch in batches:
            group = [candidate[batch, i] for i in probes]
            exact = sum(r["digest"] == plain[batch, r["index"]]["digest"] for r in group)
            accepted = sum(r["accepted"] for r in group)
            drafted = sum(r["drafted"] for r in group)
            rows.append(f"| {method} | {batch} | {exact}/{len(group)} | {accepted}/{drafted} |")
    return rows


def _family_rate(run: dict[str, Any], field: str) -> str:
    """A null first-difference index means the entire sequence matched."""
    indices = run.get(field)
    if (
        not isinstance(indices, list)
        or len(indices) != _FAMILY_TRIALS
        or any(
            i is not None and (type(i) is not int or not 0 <= i < _FAMILY_MAX_TOKENS)
            for i in indices
        )
    ):
        raise ValueError(f"invalid {field} trials in family measurements")
    return f"{indices.count(None)}/{len(indices)}"


def _family_runs(root: Path) -> dict[str, dict[str, Any]]:
    report = read_json(root / "families-m2-max.json")
    corpus = verify_source(root.parent / "data/prompts.jsonl")
    if hashlib.sha256(corpus).hexdigest() != report["prompts_sha256"]:
        raise ValueError("family study corpus mismatch")
    runs = {family["name"]: family for family in report["families"]}
    if len(runs) != len(report["families"]) or len(runs) < 5:
        raise ValueError("expected at least five distinct model families")
    return runs


def _family_columns(run: dict[str, Any], expected: tuple[str, ...]) -> list[str]:
    if tuple(sorted(run["operations"])) != expected:
        raise ValueError(f"unexpected worker bindings, expected {expected}")
    fields = ["first_token", "first_score"]
    if expected:
        fields.append("solo_first_token")
    return [_family_rate(run, field) for field in fields]


def families(root: Path) -> list[str]:
    """Separate batch stability within each worker from agreement on the solo answers."""
    rows = []
    for name, family in _family_runs(root).items():
        columns = [markdown_label(name), *_family_columns(family["stock"], ())]
        invariant = family["invariant"]
        if "unsupported" in invariant:
            columns.extend(("Unsupported", "—", "—"))
        else:
            columns.extend(_family_columns(invariant, _INVARIANT_OPS))
        rows.append("| " + " | ".join(columns) + " |")
    return rows


def llama_subsets(root: Path) -> list[str]:
    """Compare each individual replacement on the same Llama requests."""
    runs = _family_runs(root)["Llama 3.2"]
    rows = []
    for name, op in (("Paged decode", _PAGED), ("QMM", _QMM)):
        columns = _family_columns(runs[_ARMS[name]], (op,))
        rows.append("| " + " | ".join([name, *columns]) + " |")
    return rows
