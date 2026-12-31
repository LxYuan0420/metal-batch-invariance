"""Validate leaderboard submissions against the original compressed worker runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import zlib
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from mbi.manifest import InvariantManifest, RunManifest
from mbi.prompts import PromptCorpus, repo_prompts_path
from mbi.types import Sampling
from scripts.reproduce_engine import read_paired_run
from scripts.result_sources import ROOT

_RESULTS = ROOT / "results"
_BATCH = 32
_SAMPLING = Sampling(max_tokens=64)
_MAX_ARCHIVE = 8 * 1024 * 1024  # Compressed top-five seed recordings use under 1 MiB each.
_MAX_SUBMISSION = 16 * 1024  # Metadata only, never the generation rows.
_INPUT_ERRORS = (ValueError, OSError, EOFError, KeyError, OverflowError, zlib.error)


@dataclass(frozen=True)
class Entry:
    """An observed run. Ratios and solo changes depend on other submissions."""

    run: str
    sha256: str
    backend: str
    version: str
    model: str
    quantization: str
    chip: str
    mlx: str
    recorded_at: str
    operations: tuple[str, ...]
    observations: tuple[tuple[bool, float], ...]
    changed_solo: int | None = None
    time_vs_stock: float | None = None

    @property
    def matches(self) -> int:
        return sum(matched for matched, _ in self.observations)

    @property
    def pairs(self) -> int:
        return len(self.observations)

    @property
    def seconds(self) -> float:
        return math.fsum(elapsed for _, elapsed in self.observations)

    def comparison_json(self) -> str:
        """Export only agreement flags and timings in corpus order."""
        return json.dumps(
            [
                {"same_as_solo": equal, "batch_seconds": elapsed}
                for equal, elapsed in self.observations
            ],
            allow_nan=False,
        )

    def submission(self) -> str:
        """Pin claims to the archive without copying environment values or generations."""
        return (
            json.dumps(
                {
                    "format": 1,
                    "run": self.run,
                    "sha256": self.sha256,
                    "manifest": {
                        "backend": self.backend,
                        "version": self.version,
                        "model": self.model,
                        "quantization": self.quantization,
                        "chip": self.chip,
                        "mlx": self.mlx,
                        "recorded_at": self.recorded_at,
                        "operations": self.operations,
                    },
                    "summary": {
                        "matches": self.matches,
                        "pairs": self.pairs,
                        "batch_seconds": round(self.seconds, 6),
                    },
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


@dataclass(frozen=True)
class _Measurement:
    entry: Entry
    manifest: RunManifest
    solo: dict[str, tuple[int, ...]]


def _version(manifest: RunManifest, package: str) -> str:
    revision = manifest.package(package)
    if revision is None or not revision.version:
        raise ValueError(f"missing {package} version")
    return revision.version


def _measure(root: Path, name: str) -> _Measurement:
    """Use the acceptance workload so a short run cannot outrank a full one."""
    if not re.fullmatch(r"(?:[\w-]+/)*[\w.-]+\.jsonl\.gz", name):
        raise ValueError("expected a relative .jsonl.gz path under results/")
    path = root / name
    if path.resolve() != root.resolve() / name or not path.is_file():
        raise ValueError(f"missing or linked run: {name}")
    if path.stat().st_size > _MAX_ARCHIVE:
        raise ValueError("compressed run exceeds 8 MiB")
    data = path.read_bytes()
    m, rows = read_paired_run(data)
    corpus = PromptCorpus.read(repo_prompts_path(), expected_sha256=m.prompts_sha256)
    ids = {prompt.prompt_id: prompt.index for prompt in corpus.rows}
    if (
        m.batch_sizes != (1, _BATCH)
        or m.slots != "0"
        or m.prompt_count != len(ids)
        or m.limit not in (None, len(ids))
        or m.sampling != _SAMPLING
        or m.repeat_control != 0
        or any(ids.get(row.prompt_id) != row.prompt_index for row in rows.values())
    ):
        raise ValueError("expected all prompts, batches 1 and 32, slot 0, seed 0 and 64 tokens")
    if m.backend not in ("vllm-metal", "mlx-lm") or not m.chip or not m.quantization:
        raise ValueError("record a native backend, chip and quantization")
    if not m.model or not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", m.model):
        raise ValueError("record a public owner/model identifier instead of a local path")
    if m.backend == "vllm-metal" and (
        m.engine is None or m.engine.model != m.model or m.engine.enable_prefix_caching
    ):
        raise ValueError("vllm-metal requires matching engine metadata with prefix caching off")
    if datetime.fromisoformat(m.created_at).utcoffset() != timedelta():
        raise ValueError("expected a UTC measurement timestamp")
    if m.invariant.enabled != bool(m.invariant.swapped_ops):
        raise ValueError("invariant submissions must identify the active operations")
    for row in rows.values():
        if len(row.completion.token_ids) != _SAMPLING.max_tokens:
            raise ValueError(f"{row.prompt_id} needs 64 recorded token IDs")
        if not math.isfinite(row.latency_s) or row.latency_s <= 0:
            raise ValueError(f"{row.prompt_id} needs a positive finite latency")
    solo = {p: rows[p, 1].completion.token_ids for p in ids}
    observations = tuple(
        (rows[p, _BATCH].completion.token_ids == solo[p], rows[p, _BATCH].latency_s) for p in ids
    )
    entry = Entry(
        run=name,
        sha256=hashlib.sha256(data).hexdigest(),
        backend=m.backend,
        version=_version(m, m.backend),
        model=m.model,
        quantization=m.quantization,
        chip=m.chip,
        mlx=_version(m, "mlx"),
        recorded_at=m.created_at,
        operations=m.invariant.swapped_ops,
        observations=observations,
    )
    return _Measurement(entry, m, solo)


def _cohort(manifest: RunManifest) -> RunManifest:
    """Keep hardware, runtime and model settings fixed for the stock comparison."""
    env = tuple(pair for pair in manifest.env if pair[0] != "VLLM_BATCH_INVARIANT")
    return replace(manifest, created_at="", invariant=InvariantManifest(), env=env)


def leaderboard(root: Path = _RESULTS) -> list[Entry]:
    """Reject edited summaries and rank only measurements that can be recomputed."""
    measured: list[_Measurement] = []
    seen: set[RunManifest] = set()
    stock: dict[RunManifest, list[_Measurement]] = defaultdict(list)
    for path in sorted((root / "submissions").glob("*.json")):
        try:
            if (
                path.resolve() != root.resolve() / "submissions" / path.name
                or path.stat().st_size > _MAX_SUBMISSION
            ):
                raise ValueError("expected a regular submission of at most 16 KiB")
            text = path.read_text(encoding="utf-8")
            raw = json.loads(text)
            if not isinstance(raw, dict) or not isinstance(raw.get("run"), str):
                raise ValueError("missing run path")
            item = _measure(root, raw["run"])
            # A different gzip timestamp or compression level changes the archive digest.
            if item.manifest in seen:
                raise ValueError("duplicate run")
            if text != item.entry.submission():
                raise ValueError("checksum, manifest or summary differs. Regenerate the submission")
        except _INPUT_ERRORS as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        seen.add(item.manifest)
        measured.append(item)
        if not item.entry.operations:
            stock[_cohort(item.manifest)].append(item)
    if not measured:
        raise ValueError("no leaderboard submissions")
    ranked = []
    for item in measured:
        row = item.entry
        references = stock[_cohort(item.manifest)]
        if len(references) == 1:
            baseline = references[0]
            changed = sum(ids != baseline.solo[p] for p, ids in item.solo.items())
            row = replace(
                row, changed_solo=changed, time_vs_stock=row.seconds / baseline.entry.seconds
            )
        ranked.append(row)
    return sorted(ranked, key=lambda row: (-row.matches, row.seconds, row.sha256))


def main() -> None:
    """Generate one submission from a reviewed archive, or check all existing entries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="public .jsonl.gz file in results/")
    args = parser.parse_args()
    try:
        if args.run is None:
            print(f"Verified {len(leaderboard())} leaderboard submissions.")
        else:
            name = args.run.absolute().relative_to(_RESULTS).as_posix()
            print(_measure(_RESULTS, name).entry.submission(), end="")
    except _INPUT_ERRORS as exc:
        parser.exit(1, f"Leaderboard validation failed. {exc}\n")


if __name__ == "__main__":
    main()
