"""Schedule Qwen sparse attention with each request's native solo split count."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from itertools import pairwise, repeat
from typing import Any

# At 16 heads, width 256, 32 splits this bounds each partial array to 16 MiB.
MAX_ROWS = 32


@dataclass(frozen=True)
class SplitPlan:
    """Host metadata only. Groups index packed rows, restore undoes grouping."""

    splits: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    restore: tuple[int, ...] | None


def plan_splits(
    ends: tuple[int, ...],
    select: Callable[[tuple[int, ...]], int],
    *,
    limit: int,
    offsets: Sequence[int] | None = None,
) -> SplitPlan:
    """Replay the native decision for each packed request, using only host metadata.

    Offsets include the terminal row count. Omit them to treat every row
    as an independent query, as in the original operator regression.
    """
    if not ends:
        raise ValueError("QSA requires at least one query row")
    if offsets is None:
        offsets = range(len(ends) + 1)
    elif (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(ends)
        or any(lo >= hi for lo, hi in pairwise(offsets))
    ):
        raise ValueError("request offsets must partition all QSA rows in order")
    spans = [ends[lo:hi] for lo, hi in pairwise(offsets)]
    counts = {span: select(span) for span in dict.fromkeys(spans)}
    # Look up each span once. Hashing a long tuple for every token is quadratic.
    splits = tuple(count for span in spans for count in repeat(counts[span], len(span)))
    buckets: dict[int, list[int]] = {}
    for row, count in enumerate(splits):
        buckets.setdefault(count, []).append(row)
    # Direct writes have no split workspace and can use the full grid.
    batches = []
    for count, rows in buckets.items():
        size = len(rows) if count == 1 else limit
        if size < 1:
            raise ValueError("QSA grid cannot select a split count for one row")
        batches.extend(tuple(rows[i : i + size]) for i in range(0, len(rows), size))
    groups = tuple(batches)
    order = [row for group in groups for row in group]
    if order == list(range(len(ends))):
        return SplitPlan(splits, groups, None)
    restore = [0] * len(order)
    for offset, row in enumerate(order):
        restore[row] = offset
    return SplitPlan(splits, groups, tuple(restore))


def split_selector(
    qsa: Any, queries: Any, keys: Any, selected: Any, group_size: int
) -> tuple[Callable[[tuple[int, ...]], int], int]:
    """Match the launcher's geometry, including multiple query tiles per KV head."""
    _, heads, width = queries.shape
    kv_heads = keys.shape[2]
    tile = qsa._MMA_BLOCK_H
    groups = kv_heads * ((heads // kv_heads + tile - 1) // tile)
    planner = partial(
        qsa._select_splits,
        groups_per_row=groups,
        topk=selected.shape[-1],
        group_size=group_size,
        tile_kv=qsa._mma_tile_kv(width, queries.itemsize),
    )

    def select(ends: tuple[int, ...]) -> int:
        # The native launch bypasses its selector entirely on a full grid.
        return planner(ends) if len(ends) * groups < qsa._TARGET_THREADGROUPS else 1

    return select, groups


def run_plan(
    mx: Any,
    plan: SplitPlan,
    submit: Callable[[slice | tuple[int, ...], int], Any],
) -> Any:
    """Use contiguous views when possible. Reorder interleaved rows on device."""
    if len(plan.groups) == 1:
        return submit(slice(None), plan.splits[0])
    parts = []
    for group in plan.groups:
        start, stop = group[0], group[-1] + 1
        rows = slice(start, stop) if stop - start == len(group) else group
        parts.append(submit(rows, plan.splits[start]))
    output = mx.concatenate(parts, axis=0)
    return output if plan.restore is None else output[mx.array(plan.restore)]


def row_indices(mx: Any, rows: slice | tuple[int, ...]) -> tuple[Any, Any]:
    """Use matching MLX and host indices without reading device arrays."""
    return (rows, rows) if isinstance(rows, slice) else (mx.array(rows), list(rows))


@dataclass(frozen=True, eq=False)
class QsaBatch:
    """The launcher's packed input arrays. Only the query rows move between launches."""

    queries: Any
    k_cache: Any
    v_cache: Any
    block_tables: Any
    row_requests: Any
    selected_groups: Any
    query_ends: Any
    scale: float
    group_size: int
    host_query_ends: Any

    def prepare(self, mx: Any, qsa: Any, rows: slice | tuple[int, ...]) -> partial[Any]:
        """Keep original request IDs, page tables and caches even for a single row."""
        idx, host = row_indices(mx, rows)
        return partial(
            qsa.paged_qsa_attention,
            self.queries[idx],
            self.k_cache,
            self.v_cache,
            self.block_tables,
            self.row_requests[idx],
            self.selected_groups[idx],
            self.query_ends[idx],
            scale=self.scale,
            group_size=self.group_size,
            host_query_ends=self.host_query_ends[host],
        )

    def planned(self, mx: Any, qsa: Any, offsets: Sequence[int] | None) -> Any:
        """Launch the request groups with the patch's per-call split override."""
        if len(self.host_query_ends) != self.queries.shape[0]:
            raise ValueError("QSA requires one host query end per row")
        select, _ = split_selector(
            qsa, self.queries, self.k_cache, self.selected_groups, self.group_size
        )
        plan = plan_splits(
            tuple(self.host_query_ends.tolist()), select, limit=MAX_ROWS, offsets=offsets
        )
        return run_plan(mx, plan, lambda rows, count: self.prepare(mx, qsa, rows)(num_splits=count))


def request_attention(*args: Any, **kwargs: Any) -> Any:
    """Per-layer callback for a paged worker with the optional QSA patch."""
    mx = import_module("mlx.core")
    qsa = import_module("vllm_metal.attention.impls.qsa")
    context = qsa.get_context()
    if context is None or context.cu_seqlens is None:
        raise ValueError("QSA request replay needs a packed attention context")
    # Qwen4's hybrid runner keeps one segment per request, as does QSAStepPlan.
    return QsaBatch(*args, **kwargs).planned(mx, qsa, context.cu_seqlens)
