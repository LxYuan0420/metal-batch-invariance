"""Run vLLM-Metal's native one-token paged attention in an idle benchmark process."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mbi.metal_probe import metal_status
from mbi.microbench.paged_decode import DecodeDispatch

if TYPE_CHECKING:
    import numpy as np


class NativeDecodeUnavailable(RuntimeError):
    """The optional Metal engine or the required diagnostic interface is unavailable."""


_PLUGIN_VERSION = "0.34.0"
_REQUIRED_OPS = (
    "_set_paged_dispatch_diagnostics",
    "last_paged_dispatch",
    "last_gqa_partition_size",
    "detected_gpu_core_count",
    "min_decode_grid",
    "gqa_decode_length_plan",
    "paged_attention_primitive",
)


def _check_native_abi(ops: Any) -> None:
    """Check the decode ABI separately from the Python distribution's version label."""
    missing = [name for name in _REQUIRED_OPS if not callable(getattr(ops, name, None))]
    if missing:
        raise NativeDecodeUnavailable(
            f"vllm-metal {_PLUGIN_VERSION} native decode ABI lacks {', '.join(missing)}"
        )
    width = getattr(ops, "PARTITION_SIZE", None)
    if type(width) is not int or width <= 0:
        raise NativeDecodeUnavailable("vllm-metal must export a positive integer PARTITION_SIZE")


def _dispatch(ops: Any, sequence_length: int) -> DecodeDispatch:
    family = ops.last_paged_dispatch()
    if family == "per_token_ps0":
        return DecodeDispatch(family, 0, 1)
    if family == "gqa_decode":
        width = ops.last_gqa_partition_size()
    elif family == "per_token_ps512":
        width = ops.PARTITION_SIZE
    else:
        raise RuntimeError(f"expected a recorded native decode dispatch, got {family!r}")
    if width <= 0:
        raise RuntimeError(f"invalid native partition size {width} for {family}")
    return DecodeDispatch(family, width, (sequence_length + width - 1) // width)


@dataclass(frozen=True)
class NativeDecode:
    mx: Any
    ops: Any
    context_type: Any
    routing_kwargs: Callable[..., dict[str, Any]]
    plugin_binary_sha256: str

    @property
    def detected_gpu_cores(self) -> int:
        """Return the core count seen by the native planner, or zero if unavailable."""
        return self.ops.detected_gpu_core_count()

    @property
    def min_decode_grid(self) -> int:
        """Return the native occupancy threshold in threadgroups."""
        return self.ops.min_decode_grid()

    def bind_uniform(
        self,
        query: Any,
        key: Any,
        value: Any,
        block_tables: Any,
        context_lens: Any,
        *,
        sequence_length: int,
        scale: float,
    ) -> Callable[[], Any]:
        """Bind a one-token batch of resident arrays with every context length equal.

        The caller supplies int32 context_lens filled with sequence_length. Stock routing
        and prefix offsets are prepared once. Each call returns a fresh lazy native output.
        """
        mx, ops = self.mx, self.ops
        count = query.shape[0]
        _, block_size, kv_heads, _ = key.shape
        ctx = self.context_type(
            slot_mapping=[],
            context_lens=[sequence_length] * count,
            num_decode_requests=count,
            num_decode_tokens=count,
            max_decode_context_len=sequence_length,
        )
        routing = self.routing_kwargs(ctx, count, ops)
        offsets = mx.arange(count + 1, dtype=mx.int32)
        mx.eval(query, key, value, block_tables, context_lens, offsets)

        def dispatch() -> Any:
            return ops.paged_attention_primitive(
                query,
                key,
                value,
                kv_heads,
                scale,
                0.0,
                block_tables,
                context_lens,
                offsets,
                block_size,
                sequence_length,
                -1,
                window_seqlen_q=1,
                **routing,
            )

        return dispatch

    def prepare(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        tables: np.ndarray,
        sequence_length: int,
    ) -> Callable[[tuple[int, ...]], tuple[np.ndarray, DecodeDispatch]]:
        """Upload a shared FP16 KV cache once. The returned call selects independent decode rows."""
        import numpy as np

        if query.ndim != 3 or key.ndim != 4 or value.shape != key.shape:
            raise ValueError(
                "expected queries [rows,heads,dim] and matching [pages,block,heads,dim] caches"
            )
        pages, block_size, kv_heads, dim = key.shape
        batch, heads, query_dim = query.shape
        if min(*key.shape, *query.shape) < 1 or query_dim != dim or heads % kv_heads:
            raise ValueError("invalid native decode query/cache geometry")
        if any(a.dtype != np.float16 for a in (query, key, value)) or tables.dtype != np.int32:
            raise ValueError(
                "native decode requires float16 queries and caches and int32 block tables"
            )
        used = (sequence_length + block_size - 1) // block_size
        if (
            sequence_length <= 0
            or tables.ndim != 2
            or tables.shape[0] != batch
            or tables.shape[1] < used
        ):
            raise ValueError("block tables must cover the positive context length of every query")
        active = tables[:, :used]
        if active.min() < 0 or active.max() >= pages:
            raise ValueError("block table points outside the physical cache")

        mx, ops = self.mx, self.ops
        queries, keys, values, blocks = (
            mx.array(np.ascontiguousarray(a)) for a in (query, key, value, tables)
        )
        mx.eval(queries, keys, values, blocks)
        scale = 1.0 / math.sqrt(dim)

        def run(row_ids: tuple[int, ...]) -> tuple[np.ndarray, DecodeDispatch]:
            if not row_ids or min(row_ids) < 0 or max(row_ids) >= batch:
                raise ValueError("decode row IDs must select rows from the prepared queries")
            indices = mx.array(row_ids, dtype=mx.int32)
            dispatch = self.bind_uniform(
                mx.take(queries, indices, axis=0),
                keys,
                values,
                mx.take(blocks, indices, axis=0),
                mx.full((len(row_ids),), sequence_length, dtype=mx.int32),
                sequence_length=sequence_length,
                scale=scale,
            )
            # Clear the previous observation so a missing encode cannot inherit its family.
            mx.synchronize(mx.gpu)
            previous = ops._set_paged_dispatch_diagnostics(True)
            try:
                out = dispatch()
                mx.eval(out)
                return np.asarray(out), _dispatch(ops, sequence_length)
            finally:
                try:
                    mx.synchronize(mx.gpu)
                finally:
                    ops._set_paged_dispatch_diagnostics(previous)

        return run


@contextmanager
def open_native_decode() -> Generator[NativeDecode, None, None]:
    """Use stock vLLM-Metal routing on the GPU stream for this benchmark."""
    available, reason = metal_status()
    if not available:
        raise NativeDecodeUnavailable(f"native paged decode requires Metal: {reason}")
    if any(importlib.util.find_spec(name) is None for name in ("vllm", "vllm_metal")):
        raise NativeDecodeUnavailable("native paged decode requires the optional vllm-metal engine")
    try:
        version = metadata.version("vllm-metal")
    except metadata.PackageNotFoundError as exc:
        raise NativeDecodeUnavailable(
            "native paged decode needs installed vllm-metal metadata"
        ) from exc
    if version != _PLUGIN_VERSION:
        raise NativeDecodeUnavailable(
            f"native paged decode requires vllm-metal {_PLUGIN_VERSION}, found {version}"
        )
    ops = importlib.import_module("vllm_metal.metal").get_ops()
    _check_native_abi(ops)
    envs = importlib.import_module("vllm_metal.envs")
    if not hasattr(envs, "VLLM_METAL_DISABLE_GQA_DECODE"):
        raise NativeDecodeUnavailable("vllm-metal lacks its stock GQA decode routing setting")
    if envs.VLLM_METAL_DISABLE_GQA_DECODE:
        raise RuntimeError(
            "stock native decode requires VLLM_METAL_DISABLE_GQA_DECODE to be inactive"
        )
    mx = importlib.import_module("mlx.core")
    sdpa = importlib.import_module("vllm_metal.attention.impls.sdpa")
    # v0.34.0 shares the same routing helper with its production attention forward.
    routing = getattr(sdpa, "_whole_batch_decode_routing_kwargs", None)
    if not callable(routing):
        raise NativeDecodeUnavailable(
            "native paged decode needs the vllm-metal 0.34.0 whole-batch routing helper"
        )
    with Path(ops.__file__).open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    with mx.stream(mx.gpu):
        yield NativeDecode(mx, ops, sdpa.PagedAttentionContext, routing, digest)
