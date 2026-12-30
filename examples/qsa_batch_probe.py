"""Compare one Qwen sparse-attention row across native Metal batch layouts.

Run from the checkout with the optional QSA-enabled engine installed:
    python -m examples.qsa_batch_probe --out runs/qsa.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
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


def _measure(mx: Any, qsa: Any, dtype: Any) -> list[dict[str, Any]]:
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

    def launch(
        batch: Any,
        requests: np.ndarray,
        selected: Any,
        visible: np.ndarray,
        *,
        fixed: int | None = None,
    ) -> tuple[np.ndarray, int]:
        # The direct-write path bypasses the planner and uses one partition.
        splits = 1
        planner = qsa._select_splits

        def choose(*args: Any, **kwargs: Any) -> int:
            nonlocal splits
            splits = planner(*args, **kwargs) if fixed is None else fixed
            return splits

        # Diagnostic process only. Remove the scoped hook when the launcher
        # exposes a split override. Neither shader nor its inputs change.
        with patch.object(qsa, "_select_splits", choose):
            out = qsa.paged_qsa_attention(
                batch,
                keys,
                values,
                tables,
                mx.array(requests),
                selected,
                mx.array(visible),
                scale=SCALE,
                group_size=GROUP,
                host_query_ends=visible,
            )
        result = np.asarray(out.astype(mx.float32))
        if not np.isfinite(result).all():
            raise ValueError("nonfinite QSA output")
        return result, splits

    solo = None
    measurements = []
    for name, (slot, neighbors) in CASES.items():
        ends = np.insert(np.asarray(neighbors, dtype=np.int32), slot, END)
        requests = np.ones(len(ends), dtype=np.int32)
        requests[slot] = 0
        order = np.insert(np.arange(1, len(ends), dtype=np.int32), slot, 0)
        batch = queries[mx.array(order)]
        selected = mx.array(np.stack([_groups(int(end)) for end in ends]))

        outputs, splits = launch(batch, requests, selected, ends)
        target = outputs[slot]
        row = slice(slot, slot + 1)
        replay, solo_splits = launch(batch[row], requests[row], selected[row], ends[row])
        isolated = replay[0]
        # Both 16-bit storage formats widen exactly to float32, including signed zero.
        if solo is None:
            solo = target
        if not np.array_equal(isolated.view(np.uint32), solo.view(np.uint32)):
            raise ValueError(f"isolated target changed in {name}")

        pinned_changes = None
        if len(ends) == 2:
            pinned, used = launch(batch, requests, selected, ends, fixed=solo_splits)
            if used != solo_splits:
                raise RuntimeError("launcher bypassed the split override")
            pinned_changes = int(
                np.count_nonzero(pinned[slot].view(np.uint32) != isolated.view(np.uint32))
            )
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
        measurements.append(
            dict(
                case=name,
                rows=len(ends),
                slot=slot,
                splits=splits,
                solo_splits=solo_splits,
                changed_with_solo_splits=pinned_changes,
                changed_words=changed,
                total_words=target.size,
                max_abs_vs_solo=float(np.max(np.abs(target - isolated))),
                max_abs_vs_fp64=float(np.max(np.abs(target - oracle))),
                first_difference=first,
            )
        )
    return measurements


def measure() -> dict[str, Any]:
    """Run without a model, tokenizer, vLLM server or changes to worker dispatch."""
    mx = import_module("mlx.core")
    qsa = import_module("vllm_metal.attention.impls.qsa")
    if not callable(getattr(qsa, "_select_splits", None)):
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
        "results": {name: _measure(mx, qsa, getattr(mx, name)) for name in ("float16", "bfloat16")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-invariant", action="store_true", help="fail on any changed bit")
    args = parser.parse_args()
    report = measure()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("dtype case splits changed_words max_abs_vs_fp64")
    for dtype, rows in report["results"].items():
        for row in rows:
            print(
                dtype,
                row["case"],
                row["splits"],
                row["changed_words"],
                row["max_abs_vs_fp64"],
            )
    if args.require_invariant and any(
        row["changed_words"] for rows in report["results"].values() for row in rows
    ):
        raise SystemExit("QSA differs from isolated replay")


if __name__ == "__main__":
    main()
