"""Check every Qwen sparse-attention row against isolated Metal replay.

Run from the checkout with the optional QSA-enabled engine installed:
    mbi qsa
"""

from __future__ import annotations

import hashlib
import inspect
import json
import platform
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import cached_property, partial
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from mbi.invariant.qsa import (
    MAX_ROWS,
    QsaBatch,
    SplitPlan,
    plan_splits,
    run_plan,
    split_selector,
)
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


def _chunk(request: int, length: int, end: int) -> tuple[tuple[int, int], ...]:
    """Pack consecutive (request, visible tokens) rows for one prefill."""
    return tuple((request, pos) for pos in range(end - length + 1, end + 1))


_TARGET = (0, END)
_LONG = (1, END)
CASES = {
    "solo": (_TARGET,),
    "short_neighbor": (_TARGET, (1, 32)),
    "long_neighbor": (_TARGET, _LONG),
    "long_neighbor_first": (_LONG, _TARGET),
    "mixed": (_TARGET, *_chunk(1, 31, END)),
    "chunked": _chunk(0, 16, END) + _chunk(1, 95, 95),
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


def _changed_words(output: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Count mismatched words per query row without broadcasting missing rows."""
    if output.shape != reference.shape:
        raise ValueError("QSA replay changed the output shape")
    return np.count_nonzero(output.view(np.uint32) != reference.view(np.uint32), axis=(1, 2))


def _latency(
    mx: Any,
    native: Callable[[], Any],
    control: Callable[[], Any],
    pairs: int,
) -> PairedLatency:
    """Time from the same device inputs, including host planning and any row moves."""

    def prepare(fixed: bool) -> nullcontext[Callable[[], None]]:
        submit = control if fixed else native
        return nullcontext(lambda: mx.eval(submit()))

    return measure_pair(prepare, repeats=pairs, synchronize=mx.synchronize)


def _peak_bytes(mx: Any, submit: Callable[[], Any]) -> int:
    """Additional peak MLX allocation over resident inputs for one warm launch."""
    mx.synchronize()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(submit())
    mx.synchronize()
    return mx.get_peak_memory() - baseline


def _output(mx: Any, submit: Callable[[], Any]) -> np.ndarray:
    """Widen both 16-bit formats exactly, including the sign of zero."""
    result = np.asarray(submit().astype(mx.float32))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite QSA output")
    return result


@dataclass(frozen=True)
class _Layout:
    """Reuse the same device inputs for the native and fixed calls."""

    slot: int
    inputs: QsaBatch
    mx: Any
    select: Callable[[tuple[int, ...]], int]
    groups_per_row: int
    qsa: Any
    explicit: bool

    def prepare(self, rows: slice | tuple[int, ...]) -> partial[Any]:
        return self.inputs.prepare(self.mx, self.qsa, rows)

    @cached_property
    def submit(self) -> partial[Any]:
        return self.prepare(slice(None))

    @cached_property
    def singles(self) -> tuple[partial[Any], ...]:
        return tuple(self.prepare(slice(i, i + 1)) for i in range(len(self.inputs.host_query_ends)))

    def fixed(self, call: partial[Any], count: int) -> Any:
        if self.explicit:
            return call(num_splits=count)
        # The original launcher has no per-call override. Keep this scoped
        # fallback inside the standalone diagnostic, never in a worker.
        rows = len(call.keywords["host_query_ends"])
        if count > 1 and rows * self.groups_per_row >= self.qsa._TARGET_THREADGROUPS:
            raise RuntimeError("the native grid bypasses the QSA split override")
        with patch.object(self.qsa, "_select_splits", lambda *_: count):
            return call()

    def plan(self, offsets: tuple[int, ...] | None) -> SplitPlan:
        limit = (
            MAX_ROWS
            if self.explicit
            else (self.qsa._TARGET_THREADGROUPS - 1) // self.groups_per_row
        )
        return plan_splits(
            tuple(self.inputs.host_query_ends.tolist()), self.select, limit=limit, offsets=offsets
        )

    def segmented(self, offsets: tuple[int, ...] | None) -> Any:
        if self.explicit:
            return self.inputs.planned(self.mx, self.qsa, offsets)
        return run_plan(
            self.mx, self.plan(offsets), lambda rows, count: self.fixed(self.prepare(rows), count)
        )


def _planned(
    mx: Any,
    layout: _Layout,
    reference: np.ndarray,
    timing_pairs: int,
    offsets: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Compare the regrouped batch with native calls using the same boundaries."""
    plan = layout.plan(offsets)
    segmented = partial(layout.segmented, offsets)
    parallel = _output(mx, segmented)
    changes = _changed_words(parallel, reference).tolist()
    result: dict[str, Any] = dict(
        exact_rows=changes.count(0),
        changed_words_by_row=changes,
        row_splits=plan.splits,
        segment_lengths=[len(group) for group in plan.groups],
    )
    if timing_pairs:
        result["native_peak_bytes"] = _peak_bytes(mx, layout.submit)
        result["planned_peak_bytes"] = _peak_bytes(mx, segmented)
        result["timing"] = asdict(_latency(mx, layout.submit, segmented, timing_pairs))
    return result


def _direct(
    mx: Any,
    layout: _Layout,
    native_solo: np.ndarray,
    oracle: np.ndarray,
    timing_pairs: int,
) -> dict[str, Any]:
    """Compare a single partition with its own solo replay."""
    submit, slot = layout.submit, layout.slot
    direct_call = partial(layout.fixed, submit, 1)
    direct = _output(mx, direct_call)
    direct_solo = np.concatenate(
        [_output(mx, partial(layout.fixed, single, 1)) for single in layout.singles]
    )

    changes = _changed_words(direct, direct_solo).tolist()
    direct_result: dict[str, Any] = dict(
        exact_rows=changes.count(0),
        changed_words_by_row=changes,
        changed_vs_native_solo=int(_changed_words(direct, native_solo)[slot]),
        max_abs_vs_fp64=float(np.max(np.abs(direct[slot] - oracle))),
    )
    if timing_pairs:
        direct_result["timing"] = asdict(_latency(mx, submit, direct_call, timing_pairs))
    return direct_result


@dataclass(frozen=True)
class _Inputs:
    queries: np.ndarray
    keys: np.ndarray
    values: np.ndarray
    weights_sha256: str | None = None


def _random_inputs() -> _Inputs:
    """Keep the original mixed layout and both caches on their archived RNG stream."""
    rng = np.random.default_rng(SEED)
    original = len(CASES["mixed"])
    queries = rng.standard_normal((original, HEADS, WIDTH), dtype=np.float32)
    shape = (len(TABLES), END, KV_HEADS, WIDTH)
    keys = rng.standard_normal(shape, dtype=np.float32)
    values = rng.standard_normal(shape, dtype=np.float32)
    extra = max(map(len, CASES.values())) - original
    more = rng.standard_normal((extra, HEADS, WIDTH), dtype=np.float32)
    return _Inputs(np.concatenate((queries, more)), keys, values)


def _projected_inputs(mx: Any, path: Path) -> _Inputs:
    """First QSA layer in the MLX-LM Qwen4-35B-A3B affine 4-bit text checkpoint."""
    safetensors = import_module("safetensors")
    digest = hashlib.sha256()
    hidden_width, group = 2048, 64
    prefix = "model.layers.3.self_attn."
    rng = np.random.default_rng(SEED)
    hidden = mx.array(
        rng.standard_normal((len(TABLES), END, hidden_width), dtype=np.float32), mx.bfloat16
    )

    # Read just the requested tensors. A single shard also holds several GB of experts.
    try:
        reader = safetensors.safe_open(str(path), framework="pt")
    except safetensors.SafetensorError as exc:
        raise ValueError(f"invalid --qkv-shard: {exc}") from exc
    with reader as shard:
        names = set(shard.keys())

        def tensor(suffix: str, shape: tuple[int, ...], dtype: Any) -> Any:
            key = prefix + suffix
            if key not in names or tuple(shard.get_slice(key).get_shape()) != shape:
                raise ValueError(f"expected {key} with shape {shape} in the Q4 text shard")
            value = mx.array(shard.get_tensor(key))
            if value.dtype != dtype:
                raise ValueError(f"expected {key} to have dtype {dtype}")
            digest.update(key.encode())
            digest.update(np.asarray(value.view(mx.uint8)).tobytes())
            return value

        def project(name: str, x: Any, heads: int) -> Any:
            channels = heads * WIDTH * (2 if name == "q" else 1)
            shape = (channels, hidden_width // group)
            y = mx.quantized_matmul(
                x,
                tensor(name + "_proj.weight", (channels, hidden_width // 8), mx.uint32),
                tensor(name + "_proj.scales", shape, mx.bfloat16),
                tensor(name + "_proj.biases", shape, mx.bfloat16),
                group_size=group,
                bits=4,
                mode="affine",
                transpose=True,
            ).reshape(*x.shape[:-1], heads, -1)
            if name == "v":
                return y
            # The second half of each query head gates the output after attention.
            # MLX-LM text exports store the folded (1 + weight) normalization scale.
            return mx.fast.rms_norm(
                y[..., :WIDTH], tensor(name + "_norm.weight", (WIDTH,), mx.bfloat16), 1e-6
            )

        query = project("q", hidden, HEADS)
        keys = project("k", hidden, KV_HEADS)
        values = project("v", hidden, KV_HEADS)
        arrays = [np.asarray(t.astype(mx.float32)) for t in (query, keys, values)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("nonfinite Qwen4 projections")
    return _Inputs(*arrays, weights_sha256=digest.hexdigest())


def _measure(
    mx: Any,
    qsa: Any,
    dtype: Any,
    timing_pairs: int,
    explicit: bool,
    fixture: _Inputs | None = None,
) -> list[dict[str, Any]]:
    """Measure the same rounded query, selected tokens and KV pages in every layout."""
    fixture = fixture or _random_inputs()
    tables = mx.array(TABLES)

    def cache(logical: np.ndarray) -> tuple[Any, np.ndarray]:
        target = np.asarray(mx.array(logical[0], dtype).astype(mx.float32))
        return mx.array(_paged(logical), dtype), target

    keys, target_keys = cache(fixture.keys)
    values, target_values = cache(fixture.values)
    queries = mx.array(fixture.queries, dtype)
    trained = fixture.weights_sha256 is not None
    target_query = queries[0, END - 1] if trained else queries[0]
    oracle = reference_row(
        np.asarray(target_query.astype(mx.float32)),
        target_keys,
        target_values,
        _groups(END),
        group_size=GROUP,
        scale=SCALE,
    )

    solo = None
    measurements = []
    for name, rows in CASES.items():
        slot = rows.index(_TARGET)
        requests, ends = np.asarray(rows, dtype=np.int32).T.copy()
        if trained:
            batch = queries[mx.array(requests), mx.array(ends - 1)]
        else:
            order = np.insert(np.arange(1, len(ends), dtype=np.int32), slot, 0)
            batch = queries[mx.array(order)]
        selected = mx.array(np.stack([_groups(int(end)) for end in ends]))

        select, groups = split_selector(qsa, batch, keys, selected, GROUP)
        inputs = QsaBatch(
            batch,
            keys,
            values,
            tables,
            mx.array(requests),
            selected,
            mx.array(ends),
            scale=SCALE,
            group_size=GROUP,
            host_query_ends=ends,
        )
        layout = _Layout(slot, inputs, mx, select, groups, qsa, explicit)
        outputs = _output(mx, layout.submit)
        splits = select(tuple(ends.tolist()))
        target = outputs[slot]
        native_solo = np.concatenate([_output(mx, single) for single in layout.singles])
        isolated, solo_splits = native_solo[slot], select((int(ends[slot]),))
        if solo is None:
            solo = target
        if not np.array_equal(isolated.view(np.uint32), solo.view(np.uint32)):
            raise ValueError(f"isolated target changed in {name}")

        pinned_changes = None
        pinned_neighbor = None
        if len(ends) == 2:
            pinned = _output(mx, partial(layout.fixed, layout.submit, solo_splits))
            differences = _changed_words(pinned, native_solo)
            pinned_changes = int(differences[slot])
            pinned_neighbor = int(differences[1 - slot])
        native_changes = _changed_words(outputs, native_solo).tolist()
        changed = native_changes[slot]
        first = None
        if changed:
            mismatch = target.view(np.uint32) != isolated.view(np.uint32)
            head, channel = map(int, np.argwhere(mismatch)[0])
            first = dict(
                head=head,
                channel=channel,
                solo=float(isolated[head, channel]),
                batch=float(target[head, channel]),
                fp64=float(oracle[head, channel]),
            )
        direct_result = _direct(mx, layout, native_solo, oracle, timing_pairs)
        segmented_result = _planned(mx, layout, native_solo, timing_pairs)
        # For decode-only layouts row replay already is request replay.
        request = None
        if len(ends) > len(TABLES):
            # Preserve both prefill chunks, including the target's preceding rows.
            offsets = (0, *(np.flatnonzero(np.diff(requests)) + 1).tolist(), len(ends))
            isolated_requests = np.concatenate(
                [
                    _output(mx, layout.prepare(slice(start, stop)))
                    for start, stop in pairwise(offsets)
                ]
            )
            request = _planned(mx, layout, isolated_requests, timing_pairs, offsets)
            request_changes = _changed_words(outputs, isolated_requests).tolist()
            request["native_exact_rows"] = request_changes.count(0)
            request["native_changed_words_by_row"] = request_changes
            request["offsets"] = offsets
        measurements.append(
            dict(
                case=name,
                direct=direct_result,
                segmented=segmented_result,
                by_request=request,
                neighbor_changed_with_target_splits=pinned_neighbor,
                rows=len(ends),
                slot=slot,
                splits=splits,
                solo_splits=solo_splits,
                changed_with_solo_splits=pinned_changes,
                native_exact_rows=native_changes.count(0),
                native_changed_words_by_row=native_changes,
                changed_words=changed,
                total_words=target.size,
                max_abs_vs_solo=float(np.max(np.abs(target - isolated))),
                max_abs_vs_fp64=float(np.max(np.abs(target - oracle))),
                first_difference=first,
            )
        )
    return measurements


def measure(*, timing_pairs: int = 0, qkv_shard: Path | None = None) -> dict[str, Any]:
    """Run the operator without starting a model server."""
    if timing_pairs < 0:
        raise ValueError("timing pairs must be nonnegative")
    mx = import_module("mlx.core")
    qsa = import_module("vllm_metal.attention.impls.qsa")
    if not callable(getattr(qsa, "_select_splits", None)) or not hasattr(
        qsa, "_TARGET_THREADGROUPS"
    ):
        raise RuntimeError("this probe needs the unified Split-KV QSA launcher")
    explicit = "num_splits" in inspect.signature(qsa.paged_qsa_attention).parameters
    sources = {
        "qsa.py": Path(inspect.getfile(qsa)).read_bytes(),
        "attention": qsa._SPARSE_ATTENTION_SOURCE.encode(),
        "reduce": qsa._REDUCE_SOURCE.encode(),
    }
    inputs = _projected_inputs(mx, qkv_shard) if qkv_shard else _random_inputs()
    return {
        **({"qkv_weights_sha256": inputs.weights_sha256} if qkv_shard else {}),
        "platform": platform.platform(),
        "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
        "source_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in sources.items()},
        "split_override": "explicit" if explicit else "diagnostic",
        "seed": SEED,
        "context": END,
        "timing_pairs": timing_pairs,
        "results": {
            name: _measure(mx, qsa, getattr(mx, name), timing_pairs, explicit, inputs)
            for name in ("float16", "bfloat16")
        },
    }


def _comparisons(
    rows: list[dict[str, Any]],
) -> Iterator[tuple[str, int, dict[str, Any], dict[str, Any]]]:
    """Pair native and planned results using the same isolation boundaries."""
    for row in rows:
        name, count = row["case"], row["rows"]
        if request := row["by_request"]:
            yield f"{name} (requests)", count, request, request
            name += " (single rows)"
        yield name, count, row, row["segmented"]


def _first_change(schedule: str, changes: list[int]) -> str:
    """Identify the first physical row that disagreed with its reference."""
    for index, words in enumerate(changes):
        if words:
            unit = "word" if words == 1 else "words"
            return f"   {schedule} row {index} ({words} {unit})"
    return ""


def check(
    *, out: Path | None, timing_pairs: int, require_invariant: bool, qkv_shard: Path | None = None
) -> int:
    """Print matching rows, optionally retaining measurements for CI."""
    report = measure(timing_pairs=timing_pairs, qkv_shard=qkv_shard)
    if qkv_shard:
        print("Qwen4 layer 3 projections with seeded inputs and fixed groups")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rows matching native replay ({report['split_override']} split control)")
    header = f"{'dtype':10} {'case':22} {'native':>9} {'planned':>9}"
    if timing_pairs:
        header += "   time ratio   native/planned peak MiB"
    print(header)
    native_drift = planned_drift = 0
    for dtype, rows in report["results"].items():
        for label, count, observed, control in _comparisons(rows):
            native = observed["native_exact_rows"]
            planned = control["exact_rows"]
            native_drift += count - native
            planned_drift += count - planned
            line = f"{dtype:10} {label:22} {native:5}/{count:<3} {planned:5}/{count:<3}"
            if timing_pairs:
                ratio = PairedLatency(**control["timing"]).median_ratio
                stock = control["native_peak_bytes"] / (1 << 20)
                fixed = control["planned_peak_bytes"] / (1 << 20)
                line += f"   {ratio:8.2f}x   {stock:.2f}/{fixed:.2f}"
            line += _first_change("native", observed["native_changed_words_by_row"])
            line += _first_change("planned", control["changed_words_by_row"])
            print(line.rstrip())
    print(f"Changed row comparisons: native {native_drift}, planned {planned_drift}")
    if planned_drift:
        raise RuntimeError("planned QSA differs from native isolated replay")
    if require_invariant and native_drift:
        raise RuntimeError("native QSA differs from isolated replay")
    return 0
