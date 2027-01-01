"""Scoped dispatch for vLLM-Metal's read-only paged attention primitive."""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from importlib import import_module
from threading import Lock
from typing import Any, Literal

from mbi.invariant import InvariantRegistry
from mbi.kernels.paged_decode import fixed_paged_decode

_Schedule = Literal["decode", "causal", "solo"]
_ACTIVE = ContextVar[_Schedule | None]("mbi_paged_decode", default=None)
_SETUP = Lock()
_REGISTRY = InvariantRegistry()
# Native scheduling hints affect the prefill launch, not the fixed decode prefix.
_ROUTING_HINTS = {
    "gqa_disabled",
    "gqa_length_plan",
    "nax_split_hint",
    "nax_prefill_split_hint",
    "nax_batch",
}


def _context() -> Any:
    """Read the worker's host metadata without synchronizing MLX."""
    module = sys.modules.get("vllm_metal.attention.context")
    return module.get_context() if module is not None else None


def _expanded_decode(count: int) -> bool:
    # v0.34 sets the window hint to one even for merged verification with prefill.
    ctx = _context()
    offsets = ctx.cu_seqlens if ctx is not None else None
    # Each segment is nonempty, so only unit segments end at their own count.
    return offsets is not None and len(offsets) > count and offsets[count] == count


def causal_rows(
    tables: Any, tokens: int, offsets: Sequence[int], lengths: Sequence[int]
) -> tuple[Any, Any]:
    """Give every packed query its own visible KV length, including cached tokens."""
    if (
        len(offsets) != len(lengths) + 1
        or len(lengths) != len(tables)
        or offsets[0] != 0
        or offsets[-1] != tokens
    ):
        raise ValueError("fixed prefill requires aligned packed queries and cache tables")
    rows, visible = [], []
    for row, length in enumerate(lengths):
        count = offsets[row + 1] - offsets[row]
        if not 0 < count <= length:
            raise ValueError("fixed prefill requires a positive causal span per request")
        rows.extend([row] * count)
        visible.extend(range(length - count + 1, length + 1))
    mx = import_module("mlx.core")
    return tables[mx.array(rows, dtype=mx.int32)], mx.array(visible, dtype=mx.int32)


def _attention(
    native: Callable[..., Any],
    query: Any,
    key_cache: Any,
    value_cache: Any,
    num_kv_heads: int,
    scale: float,
    softcap: float,
    block_tables: Any,
    seq_lens: Any,
    cu_seqlens_q: Any,
    block_size: int,
    max_seq_len: int,
    sliding_window: int,
    *,
    num_decode_requests: int,
    num_decode_tokens: int,
    max_decode_context_len: int,
    window_seqlen_q: int = 1,
    sinks: Any = None,
    mm_prefix_ranges: Any = None,
    relative_bias: Any = None,
    **hints: Any,
) -> Any:
    """Read the post-scatter cache up to each decode token's causal length."""
    count = num_decode_tokens
    if (
        not 0 <= num_decode_requests <= count <= query.shape[0]
        or (num_decode_requests == 0 and count != 0)
        or window_seqlen_q != 1
        or (count != num_decode_requests and not _expanded_decode(count))
    ):
        raise ValueError("invariant paged decode requires one token per decode segment")
    if (
        softcap != 0
        or sliding_window != -1
        or sinks is not None
        or mm_prefix_ranges is not None
        or relative_bias is not None
    ):
        raise ValueError("invariant paged decode requires full attention without score modifiers")
    unsupported = hints.keys() - _ROUTING_HINTS
    if unsupported:
        raise ValueError(f"unsupported invariant paged decode options: {sorted(unsupported)}")
    if key_cache.shape[1:3] != (block_size, num_kv_heads):
        raise ValueError("invariant paged decode requires matching cache and kernel layout")
    if _ACTIVE.get() == "solo":
        ctx = _context()
        if ctx is None or ctx.cu_seqlens is None or count != num_decode_requests:
            raise ValueError("solo_paged requires ordinary packed requests")
        # KV writes are already complete. Only the read primitive is split.
        offsets, lengths = ctx.cu_seqlens, ctx.context_lens
        if (
            len(offsets) != len(lengths) + 1
            or len(lengths) != len(block_tables)
            or len(lengths) != len(seq_lens)
            or offsets[0] != 0
            or offsets[-1] != query.shape[0]
            or count > len(lengths)
            or offsets[count] != count
            or any(
                not 0 < end - start <= length
                for start, end, length in zip(offsets[:-1], offsets[1:], lengths, strict=True)
            )
        ):
            raise ValueError("solo_paged requires matching request boundaries")
        if len(lengths) == 1:
            return None  # Keep the native singleton call and all its scheduling hints.
        mx = import_module("mlx.core")
        outputs = []
        bounds: dict[int, Any] = {}
        # The native singleton launcher has neither a multi-request GQA length
        # plan nor a NaxBatch. Older launchers take per-prefill NAX hints instead.
        common = {k: v for k, v in hints.items() if k == "gqa_disabled"}
        for i, length in enumerate(lengths):
            start, end = offsets[i : i + 2]
            width = end - start
            if width not in bounds:
                bounds[width] = mx.array([0, width], dtype=cu_seqlens_q.dtype)
            routing = common
            if width > 1 and "nax_split_hint" in hints:
                nax = import_module("vllm_metal.attention.nax_split")
                work = nax.nax_tile_work([0, width], [length])
                routing = {**common, "nax_split_hint": nax.nax_split_hint(work, query.shape[2])}
            decode = int(i < count)
            outputs.append(
                native(
                    query[start:end],
                    key_cache,
                    value_cache,
                    num_kv_heads,
                    scale,
                    softcap,
                    block_tables[i : i + 1],
                    seq_lens[i : i + 1],
                    bounds[width],
                    block_size,
                    length,
                    sliding_window,
                    num_decode_requests=decode,
                    num_decode_tokens=decode,
                    max_decode_context_len=length if decode else 0,
                    **routing,
                )
            )
        return mx.concatenate(outputs, axis=0)
    if _ACTIVE.get() == "causal" and count < query.shape[0]:
        ctx = _context()
        if ctx is None or ctx.cu_seqlens is None:
            raise ValueError("fixed prefill requires packed query offsets")
        count = query.shape[0]
        block_tables, seq_lens = causal_rows(block_tables, count, ctx.cu_seqlens, ctx.context_lens)
        max_decode_context_len = max_seq_len
    return fixed_paged_decode(
        query[:count],
        key_cache,
        value_cache,
        block_tables[:count],
        seq_lens[:count],
        max_context_len=max_decode_context_len,
        scale=scale,
    )


def _dispatch(native: Callable[..., Any], query: Any, *args: Any, **kwargs: Any) -> Any:
    """Preserve native prefill unless the worker explicitly requests causal rows."""
    mode = _ACTIVE.get()
    if mode is None or (mode == "decode" and kwargs.get("num_decode_requests") == 0):
        return native(query, *args, **kwargs)
    decoded = _attention(native, query, *args, **kwargs)
    if decoded is None:
        return native(query, *args, **kwargs)
    count = decoded.shape[0]
    if count == query.shape[0]:
        return decoded
    # Keep the packed offsets and native split hints intact. The primitive only
    # reads the cache, so discarding its decode prefix never repeats a KV write.
    prefill = native(query, *args, **kwargs)[count:]
    return import_module("mlx.core").concatenate((decoded, prefill), axis=0)


def _bind_native() -> None:
    """Capture the current native binding anew after the last scope exits."""
    ops = import_module("vllm_metal.metal").get_ops()
    if _REGISTRY.get("paged_decode") is not None:
        _REGISTRY.unregister("paged_decode")
    _REGISTRY.register(
        "paged_decode",
        ops,
        "paged_attention_primitive",
        partial(_dispatch, ops.paged_attention_primitive),
        supports=lambda shape, dtype, quant: (
            len(shape) == 3
            and shape[-1] in (64, 128)
            and dtype in ("float16", "bfloat16")
            and quant is None
        ),
    )


@contextmanager
def paged_scope(*, include_prefill: bool = False, solo: bool = False) -> Generator[None]:
    """Route only the current worker's execution through the selected schedule."""
    # Remove this bridge when Metal exposes a per-runner decode callback.
    with ExitStack() as scope:
        with _SETUP:
            if not _REGISTRY.is_enabled():
                _bind_native()
            scope.enter_context(_REGISTRY.use_invariant())
        token = _ACTIVE.set("solo" if solo else "causal" if include_prefill else "decode")
        try:
            yield
        finally:
            _ACTIVE.reset(token)
