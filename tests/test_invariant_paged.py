"""Exercise the Metal worker's packed dispatch contract without a GPU."""

import sys
from contextvars import Context
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from mbi.invariant import paged


@pytest.fixture
def ops(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = ModuleType("_paged_ops")
    module.__dict__["paged_attention_primitive"] = Mock(side_effect=lambda q, *args, **kw: q + 1)
    monkeypatch.setitem(sys.modules, "vllm_metal.metal", SimpleNamespace(get_ops=lambda: module))
    monkeypatch.setitem(sys.modules, "mlx.core", np)
    monkeypatch.setattr(paged, "fixed_paged_decode", Mock(side_effect=lambda q, *args, **kw: q - 1))
    return module


def _batch(*segments: int, decode: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Pack decode first, with one block per request and longer prefill contexts."""
    query = np.ones((sum(segments), 4, 64), dtype=np.float16)
    kv = np.zeros((len(segments), 16, 2, 128), dtype=np.float16)
    tables = np.arange(len(segments), dtype=np.int32)[:, None]
    lengths = [size + 4 for size in segments]
    offsets = np.cumsum([0, *segments], dtype=np.int32)
    args = (
        query,
        kv[..., :64],
        kv[..., 64:],
        2,
        0.125,
        0.0,
        tables,
        np.array(lengths, dtype=np.int32),
        offsets,
        16,
        max(lengths),
        -1,
    )
    return args, {
        "num_decode_requests": decode,
        "num_decode_tokens": decode,
        "max_decode_context_len": max(lengths[:decode], default=0),
        "window_seqlen_q": 1,
        "sinks": None,
        "mm_prefix_ranges": None,
    }


@pytest.mark.parametrize("segments", [(1,), (1, 3)])
def test_prefill_stays_native_even_with_one_token(
    ops: ModuleType, segments: tuple[int, ...]
) -> None:
    native = ops.paged_attention_primitive
    args, options = _batch(*segments, decode=0)
    with paged.paged_scope():
        output = ops.paged_attention_primitive(*args, **options)
    np.testing.assert_array_equal(output, 2)
    native.assert_called_once_with(*args, **options)
    assert ops.paged_attention_primitive is native


@pytest.mark.parametrize("decode", [0, 1])
def test_fixed_prefill_expands_only_visible_context(
    ops: ModuleType, monkeypatch: pytest.MonkeyPatch, decode: int
) -> None:
    args, options = _batch(1, 3, 2, decode=decode)
    ctx = SimpleNamespace(cu_seqlens=[0, 1, 4, 6], context_lens=[5, 7, 6])
    module = SimpleNamespace(get_context=lambda: ctx)
    monkeypatch.setitem(sys.modules, "vllm_metal.attention.context", module)
    native = ops.paged_attention_primitive
    with paged.paged_scope(include_prefill=True):
        output = ops.paged_attention_primitive(*args, **options)
    np.testing.assert_array_equal(output, 0)
    fixed: Any = paged.fixed_paged_decode
    fixed.assert_called_once()
    np.testing.assert_array_equal(fixed.call_args.args[3][:, 0], [0, 1, 1, 1, 2, 2])
    np.testing.assert_array_equal(fixed.call_args.args[4], [5, 5, 6, 7, 5, 6])
    assert fixed.call_args.kwargs["max_context_len"] == 7
    native.assert_not_called()


@pytest.mark.parametrize("offsets", [None, [0, 3], [0, 1, 1], [0, 0, 3]])
def test_fixed_prefill_rejects_unaligned_metadata(
    ops: ModuleType, monkeypatch: pytest.MonkeyPatch, offsets: list[int] | None
) -> None:
    args, options = _batch(1, 2, decode=0)
    ctx = SimpleNamespace(cu_seqlens=offsets, context_lens=[5, 6])
    module = SimpleNamespace(get_context=lambda: ctx)
    monkeypatch.setitem(sys.modules, "vllm_metal.attention.context", module)
    with pytest.raises(ValueError, match="fixed prefill"), paged.paged_scope(include_prefill=True):
        ops.paged_attention_primitive(*args, **options)


def test_missing_decode_routing_fails_before_either_kernel(ops: ModuleType) -> None:
    native = ops.paged_attention_primitive
    args, options = _batch(1, decode=1)
    del options["num_decode_requests"]
    with pytest.raises(TypeError, match="num_decode_requests"), paged.paged_scope():
        ops.paged_attention_primitive(*args, **options)
    native.assert_not_called()
    fixed: Any = paged.fixed_paged_decode
    fixed.assert_not_called()


@pytest.mark.parametrize(
    ("tail", "routing"),
    [
        ((), {"gqa_length_plan": object(), "nax_split_hint": 0}),
        ((1,), {"gqa_disabled": True, "nax_prefill_split_hint": 1}),
        ((3, 1), {"gqa_length_plan": object(), "nax_batch": object()}),
    ],
)
def test_only_decode_prefix_uses_fixed_kernel(
    ops: ModuleType, tail: tuple[int, ...], routing: dict[str, Any]
) -> None:
    native = ops.paged_attention_primitive
    args, options = _batch(1, 1, *tail, decode=2)
    options.update(routing)
    with paged.paged_scope():
        output = ops.paged_attention_primitive(*args, **options)
    np.testing.assert_array_equal(output[:2], 0)
    np.testing.assert_array_equal(output[2:], 2)
    assert output.shape == args[0].shape
    if tail:
        native.assert_called_once_with(*args, **options)
    else:
        native.assert_not_called()
    fixed: Any = paged.fixed_paged_decode
    query, key, value, tables, lengths = fixed.call_args.args
    assert fixed.call_count == 1
    assert key is args[1] and value is args[2]
    np.testing.assert_array_equal(query, args[0][:2])
    np.testing.assert_array_equal(tables, args[6][:2])
    np.testing.assert_array_equal(lengths, args[7][:2])
    assert fixed.call_args.kwargs == {"max_context_len": 5, "scale": 0.125}


@pytest.mark.parametrize("tail", [(), (3,)])
def test_expanded_verify_uses_one_causal_length_per_token(
    ops: ModuleType, monkeypatch: pytest.MonkeyPatch, tail: tuple[int, ...]
) -> None:
    args, options = _batch(1, 1, 1, *tail, decode=1)
    args[6][:3] = 0  # All three queries address the same request's pages.
    args[7][:3] = [3, 4, 5]
    options.update(num_decode_tokens=3, max_decode_context_len=5)
    context = SimpleNamespace(cu_seqlens=args[8].tolist())
    module = SimpleNamespace(get_context=lambda: context)
    monkeypatch.setitem(sys.modules, "vllm_metal.attention.context", module)
    native = ops.paged_attention_primitive
    with paged.paged_scope():
        output = ops.paged_attention_primitive(*args, **options)
        # A merged verification window followed by three one-token prefills
        # has the same tensor shapes and window hint as the mixed case above.
        merged, _ = _batch(3, 1, 1, 1, decode=1)
        options["max_decode_context_len"] = 7
        context.cu_seqlens = merged[8].tolist()
        with pytest.raises(ValueError, match="invariant paged decode"):
            ops.paged_attention_primitive(*merged, **options)
    fixed: Any = paged.fixed_paged_decode
    assert fixed.call_count == 1
    assert native.call_count == len(tail)
    np.testing.assert_array_equal(fixed.call_args.args[3], [[0], [0], [0]])
    np.testing.assert_array_equal(fixed.call_args.args[4], [3, 4, 5])
    np.testing.assert_array_equal(output[:3], 0)
    np.testing.assert_array_equal(output[3:], 2)


def test_other_contexts_remain_native_and_nested_failure_restores(ops: ModuleType) -> None:
    args, options = _batch(1, decode=1)
    native = ops.paged_attention_primitive
    with pytest.raises(RuntimeError, match="worker failed"), paged.paged_scope():
        with paged.paged_scope():
            other = Context().run(ops.paged_attention_primitive, *args, **options)
            np.testing.assert_array_equal(other, 2)
        np.testing.assert_array_equal(ops.paged_attention_primitive(*args, **options), 0)
        raise RuntimeError("worker failed")
    assert ops.paged_attention_primitive is native
    native.assert_called_once_with(*args, **options)


def test_next_worker_call_uses_current_native_binding(ops: ModuleType) -> None:
    args, options = _batch(1, decode=0)
    with paged.paged_scope():
        ops.paged_attention_primitive(*args, **options)
    replacement = Mock(return_value=args[0])
    ops.__dict__["paged_attention_primitive"] = replacement
    with paged.paged_scope():
        assert ops.paged_attention_primitive(*args, **options) is args[0]
    assert ops.paged_attention_primitive is replacement


@pytest.mark.parametrize(
    "change",
    [
        {"num_decode_tokens": 2},
        {"window_seqlen_q": 2},
        {"sinks": object()},
        {"mm_prefix_ranges": object()},
        {"relative_bias": object()},
        {"block_anchored_window": True},
        {"use_turboquant": True},
        {"unknown_modifier": True},
    ],
)
def test_unsupported_decode_modes_fail_closed(ops: ModuleType, change: dict[str, Any]) -> None:
    native = ops.paged_attention_primitive
    args, options = _batch(1, decode=1)
    with pytest.raises(ValueError, match="invariant paged decode"), paged.paged_scope():
        ops.paged_attention_primitive(*args, **(options | change))
    assert ops.paged_attention_primitive is native
    native.assert_not_called()


@pytest.mark.parametrize(("index", "value"), [(5, 20.0), (9, 32), (11, 128)])
def test_unsupported_cache_or_score_contract(ops: ModuleType, index: int, value: float) -> None:
    args, options = _batch(1, decode=1)
    changed = list(args)
    changed[index] = value
    with pytest.raises(ValueError, match="invariant paged decode"), paged.paged_scope():
        ops.paged_attention_primitive(*changed, **options)


def test_solo_paged_keeps_mixed_requests_and_rebuilds_routing(
    ops: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, options = _batch(1, 4, 2, decode=1)
    options["gqa_length_plan"] = object()
    options["nax_batch"] = object()
    ctx = SimpleNamespace(cu_seqlens=[0, 1, 5, 7], context_lens=[5, 8, 6])
    monkeypatch.setattr(paged, "_context", lambda: ctx)
    native = ops.paged_attention_primitive
    query = args[0]
    query[:, 0, 0] = np.arange(len(query))
    with paged.paged_scope(solo=True):
        output = ops.paged_attention_primitive(*args, **options)
    np.testing.assert_array_equal(output, query + 1)
    assert native.call_count == 3
    for i, call in enumerate(native.call_args_list):
        width = (1, 4, 2)[i]
        assert call.args[1] is args[1] and call.args[2] is args[2]
        np.testing.assert_array_equal(call.args[6], [[i]])
        np.testing.assert_array_equal(call.args[7], [ctx.context_lens[i]])
        np.testing.assert_array_equal(call.args[8], [0, width])
        assert call.args[10] == ctx.context_lens[i]
        assert call.kwargs == dict(
            num_decode_requests=int(i == 0),
            num_decode_tokens=int(i == 0),
            max_decode_context_len=5 if i == 0 else 0,
        )
    assert ops.paged_attention_primitive is native
    ctx.cu_seqlens[-1] -= 1
    with paged.paged_scope(solo=True), pytest.raises(ValueError, match="request boundaries"):
        ops.paged_attention_primitive(*args, **options)
    assert native.call_count == 3


def test_solo_preserves_singleton_and_replans_legacy_prefill(
    ops: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = ops.paged_attention_primitive
    args, options = _batch(4, decode=0)
    options.update(nax_split_hint=1, gqa_disabled=True)
    monkeypatch.setattr(
        paged, "_context", lambda: SimpleNamespace(context_lens=[8], cu_seqlens=[0, 4])
    )
    with paged.paged_scope(solo=True), pytest.raises(ValueError, match="one token"):
        ops.paged_attention_primitive(*args, **{**options, "window_seqlen_q": 2})
    with paged.paged_scope(solo=True):
        ops.paged_attention_primitive(*args, **options)
    native.assert_called_once_with(*args, **options)
    native.reset_mock()

    args, options = _batch(1, 4, decode=1)
    options.update(gqa_disabled=True, nax_split_hint=1, nax_prefill_split_hint=1)
    ctx = SimpleNamespace(cu_seqlens=[0, 1, 5], context_lens=[5, 8])
    monkeypatch.setattr(paged, "_context", lambda: ctx)
    nax = SimpleNamespace(
        nax_tile_work=Mock(return_value="tiles"), nax_split_hint=Mock(return_value=0)
    )
    monkeypatch.setitem(sys.modules, "vllm_metal.attention.nax_split", nax)
    with paged.paged_scope(solo=True):
        ops.paged_attention_primitive(*args, **options)
    decode, prefill = native.call_args_list
    assert decode.kwargs["gqa_disabled"] is prefill.kwargs["gqa_disabled"] is True
    assert "nax_split_hint" not in decode.kwargs
    assert prefill.kwargs["nax_split_hint"] == 0
    assert "nax_prefill_split_hint" not in prefill.kwargs
    nax.nax_tile_work.assert_called_once_with([0, 4], [8])
    nax.nax_split_hint.assert_called_once_with("tiles", 64)
