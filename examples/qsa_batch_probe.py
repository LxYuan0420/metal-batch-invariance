"""Check every Qwen sparse-attention row against isolated Metal replay.

Run from the checkout with the optional QSA-enabled engine installed:
    python -m examples.qsa_batch_probe --out runs/qsa.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import cached_property, partial
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from mbi.microbench.paired import PairedLatency, measure_pair
from mbi.microbench.qsa_reference import reference_row
from mbi.microbench.runtime import collect_runtime

# D=256, eight query heads per KV head, four tokens per indexer group.
HEADS, KV_HEADS, WIDTH = 16, 2, 256
GROUP, TOPK, BLOCK = 4, 512, 1056
# More than TOPK complete groups plus a one-token tail on the third page.
END = 2305
SEED = 2049
SCALE = WIDTH**-0.5
# Request zero is the target. Both requests use disjoint, nonsequential pages.
TABLES = np.array([[4, 0, 3], [1, 5, 2]], dtype=np.int32)
# Each neighbor is a row from request one. Consecutive ends form a prefill chunk.
CASES = {
    "solo": (0, ()),
    "short_neighbor": (0, (32,)),
    "long_neighbor": (0, (END,)),
    "long_neighbor_first": (1, (END,)),
    "mixed": (0, tuple(range(END - 30, END + 1))),
}


def _groups(end: int) -> np.ndarray:
    """Select evenly spaced complete groups, with unused slots on the left."""
    complete = end // GROUP
    count = min(complete, TOPK)
    ids = np.linspace(0, complete - 1, count, dtype=np.int32)
    return np.pad(ids, (TOPK - count, 0), constant_values=-1)


def _paged(logical: np.ndarray) -> np.ndarray:
    """Scatter two logical contexts and poison unused slots with NaNs."""
    cache = np.full((TABLES.size, BLOCK, KV_HEADS, WIDTH), np.nan, dtype=np.float32)
    offsets = np.arange(END)
    cache[TABLES[:, offsets // BLOCK], offsets % BLOCK] = logical
    return cache


def _direct_split(*args: Any, **kwargs: Any) -> int:
    """Use the same direct-write kernel that the full grid already selects."""
    return 1


def _planned_splits(
    plans: dict[tuple[int, ...], int], query_ends: tuple[int, ...], *args: Any
) -> int:
    """Use the singleton partition count shared by all rows of this segment."""
    return plans[query_ends]


def _segments(splits: tuple[int, ...], limit: int) -> list[slice]:
    """Keep row order and stop before the launcher would bypass split selection."""
    if limit < 1:
        raise ValueError("QSA grid cannot select a split count for one row")
    spans = []
    start = 0
    for i, count in enumerate(splits):
        if i - start == limit or count != splits[start]:
            spans.append(slice(start, i))
            start = i
    if start < len(splits):
        spans.append(slice(start, len(splits)))
    return spans


def _join(mx: Any, calls: list[Callable[[], Any]]) -> Any:
    """Launch the prepared segments and reassemble their rows on device."""
    if len(calls) == 1:
        return calls[0]()
    return mx.concatenate([call() for call in calls], axis=0)


def _changed_words(output: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Count mismatched words per query row without broadcasting missing rows."""
    if output.shape != reference.shape:
        raise ValueError("QSA replay changed the output shape")
    return np.count_nonzero(output.view(np.uint32) != reference.view(np.uint32), axis=(1, 2))


def _latency(
    mx: Any,
    qsa: Any,
    native: Callable[[], Any],
    control: Callable[[], Any],
    choose: Callable[..., int],
    pairs: int,
) -> PairedLatency:
    """Time the two launch paths, excluding plan construction and hook installation."""

    @contextmanager
    def prepare(fixed: bool) -> Generator[Callable[[], None], None, None]:
        submit = control if fixed else native
        selector = patch.object(qsa, "_select_splits", choose) if fixed else nullcontext()
        with selector:
            yield lambda: mx.eval(submit())

    return measure_pair(prepare, repeats=pairs, synchronize=mx.synchronize)


def _output(mx: Any, submit: Callable[[], Any]) -> np.ndarray:
    """Widen both 16-bit formats exactly, including the sign of zero."""
    result = np.asarray(submit().astype(mx.float32))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite QSA output")
    return result


def _launch(
    mx: Any, qsa: Any, submit: Callable[[], Any], *, fixed: int | None = None
) -> tuple[np.ndarray, int]:
    # The direct-write path bypasses the planner and uses one partition.
    splits = 1
    planner = qsa._select_splits

    def choose(*args: Any, **kwargs: Any) -> int:
        nonlocal splits
        splits = planner(*args, **kwargs) if fixed is None else fixed
        return splits

    # Diagnostic process only. Remove the scoped hooks when the launcher
    # exposes a split override. Neither shader nor its inputs change.
    with patch.object(qsa, "_select_splits", choose):
        result = _output(mx, submit)
    return result, splits


@dataclass(frozen=True)
class _Layout:
    """Reuse the same device inputs for the native and fixed calls."""

    slot: int
    ends: np.ndarray
    prepare: Callable[[slice], Callable[[], Any]]

    @cached_property
    def submit(self) -> Callable[[], Any]:
        return self.prepare(slice(None))

    @cached_property
    def singles(self) -> tuple[Callable[[], Any], ...]:
        return tuple(self.prepare(slice(i, i + 1)) for i in range(len(self.ends)))


def _controls(
    mx: Any,
    qsa: Any,
    layout: _Layout,
    native_solo: np.ndarray,
    counts: tuple[int, ...],
    oracle: np.ndarray,
    timing_pairs: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare one common partition and contiguous runs of singleton schedules."""
    submit, slot = layout.submit, layout.slot
    # Large grids bypass the planner. With this geometry each KV head
    # owns one eight-head group. Bound each segment below that cutoff.
    limit = (qsa._TARGET_THREADGROUPS - 1) // KV_HEADS
    spans = _segments(counts, limit)
    calls = [layout.prepare(s) for s in spans]
    segmented = partial(_join, mx, calls)
    plans = {tuple(layout.ends[s].tolist()): counts[s.start] for s in spans}
    choose = partial(_planned_splits, plans)
    with patch.object(qsa, "_select_splits", choose):
        parallel = _output(mx, segmented)
    with patch.object(qsa, "_select_splits", _direct_split):
        direct = _output(mx, submit)
        direct_solo = np.concatenate([_output(mx, single) for single in layout.singles])

    direct_result: dict[str, Any] = dict(
        exact_rows=int(np.count_nonzero(_changed_words(direct, direct_solo) == 0)),
        changed_vs_native_solo=int(_changed_words(direct, native_solo)[slot]),
        max_abs_vs_fp64=float(np.max(np.abs(direct[slot] - oracle))),
    )
    segmented_result: dict[str, Any] = dict(
        exact_rows=int(np.count_nonzero(_changed_words(parallel, native_solo) == 0)),
        row_splits=counts,
        segment_lengths=[s.stop - s.start for s in spans],
    )
    if timing_pairs:
        direct_result["timing"] = asdict(
            _latency(mx, qsa, submit, submit, _direct_split, timing_pairs)
        )
        segmented_result["timing"] = asdict(
            _latency(mx, qsa, submit, segmented, choose, timing_pairs)
        )
    return direct_result, segmented_result


def _measure(mx: Any, qsa: Any, dtype: Any, timing_pairs: int) -> list[dict[str, Any]]:
    """Measure the same rounded query, selected tokens and KV pages in every layout."""
    rng = np.random.default_rng(SEED)
    queries = mx.array(rng.standard_normal((32, HEADS, WIDTH), dtype=np.float32), dtype)
    tables = mx.array(TABLES)

    def cache() -> tuple[Any, np.ndarray]:
        logical = rng.standard_normal((len(TABLES), END, KV_HEADS, WIDTH), dtype=np.float32)
        target = np.asarray(mx.array(logical[0], dtype).astype(mx.float32))
        return mx.array(_paged(logical), dtype), target

    keys, target_keys = cache()
    values, target_values = cache()
    oracle = reference_row(
        np.asarray(queries[0].astype(mx.float32)),
        target_keys,
        target_values,
        _groups(END),
        group_size=GROUP,
        scale=SCALE,
    )

    def prepare(
        batch: Any, requests: np.ndarray, selected: Any, visible: np.ndarray, row: slice
    ) -> Callable[[], Any]:
        return partial(
            qsa.paged_qsa_attention,
            batch[row],
            keys,
            values,
            tables,
            mx.array(requests[row]),
            selected[row],
            mx.array(visible[row]),
            scale=SCALE,
            group_size=GROUP,
            host_query_ends=visible[row],
        )

    solo = None
    measurements = []
    for name, (slot, neighbors) in CASES.items():
        ends = np.insert(np.asarray(neighbors, dtype=np.int32), slot, END)
        requests = np.ones(len(ends), dtype=np.int32)
        requests[slot] = 0
        order = np.insert(np.arange(1, len(ends), dtype=np.int32), slot, 0)
        batch = queries[mx.array(order)]
        selected = mx.array(np.stack([_groups(int(end)) for end in ends]))

        layout = _Layout(slot, ends, partial(prepare, batch, requests, selected, ends))
        outputs, splits = _launch(mx, qsa, layout.submit)
        target = outputs[slot]
        replays, counts = zip(*(_launch(mx, qsa, single) for single in layout.singles), strict=True)
        native_solo = np.concatenate(replays)
        isolated, solo_splits = native_solo[slot], counts[slot]
        if solo is None:
            solo = target
        if not np.array_equal(isolated.view(np.uint32), solo.view(np.uint32)):
            raise ValueError(f"isolated target changed in {name}")

        pinned_changes = None
        pinned_neighbor = None
        if len(ends) == 2:
            pinned, used = _launch(mx, qsa, layout.submit, fixed=solo_splits)
            if used != solo_splits:
                raise RuntimeError("launcher bypassed the split override")
            differences = _changed_words(pinned, native_solo)
            pinned_changes = int(differences[slot])
            pinned_neighbor = int(differences[1 - slot])
        mismatch = target.view(np.uint32) != isolated.view(np.uint32)
        changed = int(mismatch.sum())
        first = None
        if changed:
            head, channel = map(int, np.argwhere(mismatch)[0])
            first = dict(
                head=head,
                channel=channel,
                solo=float(isolated[head, channel]),
                batch=float(target[head, channel]),
                fp64=float(oracle[head, channel]),
            )
        direct_result, segmented_result = _controls(
            mx, qsa, layout, native_solo, counts, oracle, timing_pairs
        )
        measurements.append(
            dict(
                case=name,
                direct=direct_result,
                segmented=segmented_result,
                neighbor_changed_with_target_splits=pinned_neighbor,
                rows=len(ends),
                slot=slot,
                splits=splits,
                solo_splits=solo_splits,
                changed_with_solo_splits=pinned_changes,
                native_exact_rows=int(np.count_nonzero(_changed_words(outputs, native_solo) == 0)),
                changed_words=changed,
                total_words=target.size,
                max_abs_vs_solo=float(np.max(np.abs(target - isolated))),
                max_abs_vs_fp64=float(np.max(np.abs(target - oracle))),
                first_difference=first,
            )
        )
    return measurements


def measure(*, timing_pairs: int = 0) -> dict[str, Any]:
    """Run without a model, tokenizer, vLLM server or changes to worker dispatch."""
    if timing_pairs < 0:
        raise ValueError("timing pairs must be nonnegative")
    mx = import_module("mlx.core")
    qsa = import_module("vllm_metal.attention.impls.qsa")
    if not callable(getattr(qsa, "_select_splits", None)) or not hasattr(
        qsa, "_TARGET_THREADGROUPS"
    ):
        raise RuntimeError("this probe needs the unified Split-KV QSA launcher")
    sources = {
        "qsa.py": Path(inspect.getfile(qsa)).read_bytes(),
        "attention": qsa._SPARSE_ATTENTION_SOURCE.encode(),
        "reduce": qsa._REDUCE_SOURCE.encode(),
    }
    return {
        "platform": platform.platform(),
        "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
        "source_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in sources.items()},
        "seed": SEED,
        "context": END,
        "timing_pairs": timing_pairs,
        "results": {
            name: _measure(mx, qsa, getattr(mx, name), timing_pairs)
            for name in ("float16", "bfloat16")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-invariant", action="store_true", help="fail on any changed bit")
    parser.add_argument(
        "--timing-pairs", type=int, default=0, help="time paired launches per layout"
    )
    args = parser.parse_args()
    report = measure(timing_pairs=args.timing_pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("dtype case splits changed_words max_abs_vs_fp64 native_rows direct_rows segmented_rows")
    for dtype, rows in report["results"].items():
        for row in rows:
            print(
                dtype,
                row["case"],
                row["splits"],
                row["changed_words"],
                row["max_abs_vs_fp64"],
                f"{row['native_exact_rows']}/{row['rows']}",
                f"{row['direct']['exact_rows']}/{row['rows']}",
                f"{row['segmented']['exact_rows']}/{row['rows']}",
            )
    if args.require_invariant and any(
        row["native_exact_rows"] != row["rows"]
        for rows in report["results"].values()
        for row in rows
    ):
        raise SystemExit("QSA differs from isolated replay")


if __name__ == "__main__":
    main()
