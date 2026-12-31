"""Compare probabilities assigned to the same emitted tokens under two policies."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from mbi.store import parse_manifest

_Cell = tuple[str, int, int]
# Below sqrt(machine epsilon), subtracting delta erases the leading KL term.
_SMALL_DELTA = math.sqrt(math.ulp(1.0))


@dataclass(frozen=True)
class _Scores:
    ids: tuple[int, ...]
    logprobs: tuple[float, ...]


@dataclass(frozen=True)
class RatioCheck:
    """Token-weighted diagnostics. Each deviation is trainer/sampler minus one."""

    deviations: tuple[float, ...]
    exact: int
    mean_kl_proxy: float

    def summary(self) -> str:
        count = len(self.deviations)
        largest = max(map(abs, self.deviations))
        mean = math.fsum(abs(d) / count for d in self.deviations)
        return (
            f"Exact chosen logprobs: {self.exact}/{count}\n"
            f"Max |ratio - 1|: {largest:.9g}\n"
            f"Mean |ratio - 1|: {mean:.9g}\n"
            f"Sampled KL proxy (nats/token): {self.mean_kl_proxy:.9g}"
        )


def _row(raw: dict[str, object]) -> tuple[_Cell, _Scores]:
    prompt = raw.get("prompt_id")
    batch, slot = raw.get("batch_size"), raw.get("slot")
    if "record_type" not in raw and "batch_size" not in raw and "slot" not in raw:
        batch, slot = 1, 0
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("expected a nonempty prompt_id")
    if type(batch) is not int or type(slot) is not int or not 0 <= slot < batch:
        raise ValueError("expected 0 <= slot < batch_size")
    ids, scores = raw.get("token_ids"), raw.get("chosen_logprobs")
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("expected nonnegative integer token_ids")
    if not isinstance(scores, list) or len(ids) != len(scores):
        raise ValueError("expected one chosen_logprobs entry per token")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in scores):
        raise ValueError("chosen_logprobs must be finite nonpositive numbers")
    return (prompt, batch, slot), _Scores(tuple(ids), tuple(map(float, scores)))


def _read_scores(path: Path) -> tuple[str | None, dict[_Cell, _Scores]]:
    """Read the score columns of a run or a compact JSONL export in one pass."""
    digest = None
    rows: dict[_Cell, _Scores] = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("expected a JSON object")
                kind = raw.get("record_type")
                if kind == "manifest" and digest is None and not rows:
                    digest = parse_manifest(raw).prompts_sha256
                    continue
                if kind != ("generation" if digest is not None else None):
                    raise ValueError(f"unexpected record_type {kind!r}")
                key, scores = _row(raw)
                if key in rows:
                    raise ValueError(f"duplicate score row {key}")
                rows[key] = scores
            except (ValueError, KeyError, OverflowError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return digest, rows


def check_ratios(sampler: Path, trainer: Path) -> RatioCheck:
    """Compare aligned, teacher-forced scores without truncating changed sequences."""
    source_sha, source = _read_scores(sampler)
    target_sha, target = _read_scores(trainer)
    if source_sha is not None and target_sha is not None and source_sha != target_sha:
        raise ValueError("the two runs use different prompt corpora")
    missing = source.keys() ^ target.keys()
    if missing:
        raise ValueError(f"unmatched score row {min(missing)}")
    count = sum(len(row.ids) for row in source.values())
    if not count:
        raise ValueError("no scored tokens")
    deviations: list[float] = []
    exact = 0
    mean_kl = 0.0
    for key, left in source.items():
        right = target[key]
        if left.ids != right.ids:
            raise ValueError(f"token IDs differ for {key}. Score the sampler's exact sequence.")
        for old, new in zip(left.logprobs, right.logprobs, strict=True):
            exact += struct.pack("d", old) == struct.pack("d", new)
            delta = new - old
            try:
                deviation = math.expm1(delta)
            except OverflowError as exc:
                raise ValueError(f"importance ratio overflow for {key}") from exc
            deviations.append(deviation)
            proxy = delta * delta / 2 if abs(delta) < _SMALL_DELTA else deviation - delta
            mean_kl += proxy / count
    return RatioCheck(tuple(deviations), exact, mean_kl)
