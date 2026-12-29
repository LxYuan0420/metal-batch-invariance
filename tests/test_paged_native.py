"""Native dispatch observation and optional Metal correctness checks."""

from __future__ import annotations

import hashlib
import runpy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mbi.microbench import paged_native
from mbi.microbench.paged_decode import DecodeDispatch, Geometry, make_inputs

from kernel_harness import paged_decode_oracle


@pytest.mark.parametrize(
    ("family", "width", "expected"),
    [
        ("per_token_ps0", 0, DecodeDispatch("per_token_ps0", 0, 1)),
        ("per_token_ps512", 0, DecodeDispatch("per_token_ps512", 512, 2)),
        ("gqa_decode", 256, DecodeDispatch("gqa_decode", 256, 3)),
    ],
)
def test_uniform_partition_count_from_observed_family(
    family: str, width: int, expected: DecodeDispatch
) -> None:
    ops = SimpleNamespace(
        last_paged_dispatch=lambda: family,
        last_gqa_partition_size=lambda: width,
        PARTITION_SIZE=512,
    )
    assert paged_native._dispatch(ops, 513) == expected


@pytest.mark.parametrize("family", ["", "nax_prefill", "gqa_decode"])
def test_incomplete_or_non_decode_observation_fails(family: str) -> None:
    ops = SimpleNamespace(last_paged_dispatch=lambda: family, last_gqa_partition_size=lambda: 0)
    with pytest.raises(RuntimeError, match=r"dispatch|partition size"):
        paged_native._dispatch(ops, 512)


@pytest.mark.parametrize("initial", [False, True])
def test_row_geometry_and_diagnostics_restoration_on_missing_encode(initial: bool) -> None:
    q, k, v, tables = make_inputs(3, 21, 16, Geometry(4, 2, 64), seed=182)
    flags = [initial]
    family = ""
    evaluations = 0
    transitions: list[str] = []

    def set_diagnostics(enabled: bool) -> bool:
        nonlocal family
        transitions.append(f"set {enabled}")
        family = ""
        flags.append(enabled)
        return flags[-2]

    def evaluate(*arrays: np.ndarray) -> None:
        nonlocal family, evaluations
        if len(arrays) == 1:
            # The second eval produces no observation, after a successful first eval.
            evaluations += 1
            if evaluations == 1:
                family = "per_token_ps0"

    def encode(
        query: np.ndarray,
        keys: np.ndarray,
        values: np.ndarray,
        kv_heads: int,
        scale: float,
        softcap: float,
        selected: np.ndarray,
        seq_lens: np.ndarray,
        cu: np.ndarray,
        block: int,
        length: int,
        window: int,
        *,
        window_seqlen_q: int,
        num_decode_requests: int,
    ) -> np.ndarray:
        np.testing.assert_array_equal(query, q[[2, 0]])
        np.testing.assert_array_equal(selected, tables[[2, 0]])
        np.testing.assert_array_equal(seq_lens, [21, 21])
        np.testing.assert_array_equal(cu, [0, 1, 2])
        np.testing.assert_array_equal(keys, k)
        np.testing.assert_array_equal(values, v)
        assert (
            kv_heads,
            scale,
            softcap,
            block,
            length,
            window,
            window_seqlen_q,
            num_decode_requests,
        ) == (2, 1 / 8, 0.0, 16, 21, -1, 1, 2)
        return query

    mx = SimpleNamespace(
        array=np.asarray,
        arange=np.arange,
        int32=np.int32,
        take=np.take,
        full=np.full,
        eval=evaluate,
        gpu="gpu",
        synchronize=lambda stream: transitions.append(f"sync {stream}"),
    )
    ops = SimpleNamespace(
        _set_paged_dispatch_diagnostics=set_diagnostics,
        last_paged_dispatch=lambda: family,
        paged_attention_primitive=encode,
    )

    def routing(ctx: SimpleNamespace, count: int, native_ops: object) -> dict[str, int]:
        assert ctx.num_decode_requests == ctx.num_decode_tokens == count == 2
        assert ctx.context_lens == [21, 21] and ctx.max_decode_context_len == 21
        assert native_ops is ops
        return {"num_decode_requests": count}

    run = paged_native.NativeDecode(mx, ops, SimpleNamespace, routing, "test").prepare(
        q, k, v, tables, 21
    )
    assert run((2, 0))[1] == DecodeDispatch("per_token_ps0", 0, 1)
    with pytest.raises(RuntimeError, match="expected a recorded"):
        run((2, 0))
    assert flags == [initial, True, initial, True, initial]
    assert transitions == ["sync gpu", "set True", "sync gpu", f"set {initial}"] * 2


@pytest.mark.metal
@pytest.mark.parametrize("block", [16, 32])
@pytest.mark.parametrize("length", [21, 533])
def test_native_reordered_decode_matches_float64_attention(block: int, length: int) -> None:
    geometry = Geometry(query_heads=14, kv_heads=2, head_dim=64)
    q, k, v, tables = make_inputs(3, length, block, geometry, seed=182)
    rows = (2, 0)
    try:
        with paged_native.open_native_decode() as adapter:
            assert adapter.detected_gpu_cores >= 0
            assert adapter.min_decode_grid > 0
            actual, dispatch = adapter.prepare(q, k, v, tables, length)(rows)
            # 14/2/64 is outside the v0.34.0 calibrated GQA geometry table.
            split = length > 512 and geometry.query_heads * len(rows) < adapter.min_decode_grid
    except paged_native.NativeDecodeUnavailable as error:
        pytest.skip(str(error))
    expected = np.stack(
        [
            paged_decode_oracle(q[row], k, v, tables[row], length, geometry.head_dim**-0.5)
            for row in rows
        ]
    )
    assert actual.dtype == np.float16
    expected_route = (
        DecodeDispatch("per_token_ps512", 512, 2)
        if split
        else DecodeDispatch("per_token_ps0", 0, 1)
    )
    assert dispatch == expected_route
    # The fp16 kernel rounds its outputs; the reference computes softmax and weighted sums in fp64.
    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=2e-3)


def test_open_native_checks_distribution_abi_override_and_loaded_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "loaded.so"
    payload = b"test extension bytes"
    binary.write_bytes(payload)
    ops = SimpleNamespace(
        **{name: lambda: None for name in paged_native._REQUIRED_OPS},
        PARTITION_SIZE=512,
        __file__=str(binary),
    )
    envs = SimpleNamespace(VLLM_METAL_DISABLE_GQA_DECODE=False)
    modules = {
        "mlx.core": SimpleNamespace(gpu="gpu", stream=lambda _stream: nullcontext()),
        "vllm_metal.envs": envs,
        "vllm_metal.metal": SimpleNamespace(get_ops=lambda: ops),
        "vllm_metal.attention.impls.sdpa": SimpleNamespace(
            PagedAttentionContext=SimpleNamespace,
            _whole_batch_decode_routing_kwargs=lambda: {},
        ),
    }
    monkeypatch.setattr(paged_native, "metal_status", lambda: (True, "fixture"))
    monkeypatch.setattr(paged_native.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(paged_native.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(paged_native.metadata, "version", lambda _name: "0.34.0")
    with paged_native.open_native_decode() as adapter:
        assert adapter.plugin_binary_sha256 == hashlib.sha256(payload).hexdigest()
    for name in paged_native._REQUIRED_OPS:
        with monkeypatch.context() as change:
            change.setattr(ops, name, None)
            with (
                pytest.raises(paged_native.NativeDecodeUnavailable, match=name),
                paged_native.open_native_decode(),
            ):
                pytest.fail("incompatible adapter opened")

    with monkeypatch.context() as change:
        change.setattr(ops, "PARTITION_SIZE", 0)
        with (
            pytest.raises(paged_native.NativeDecodeUnavailable, match="PARTITION_SIZE"),
            paged_native.open_native_decode(),
        ):
            pytest.fail("invalid partition width accepted")
    with monkeypatch.context() as change:
        change.delattr(envs, "VLLM_METAL_DISABLE_GQA_DECODE")
        change.delattr(ops, "min_decode_grid")
        with (
            pytest.raises(paged_native.NativeDecodeUnavailable, match="min_decode_grid"),
            paged_native.open_native_decode(),
        ):
            pytest.fail("incompatible editable build opened")
    envs.VLLM_METAL_DISABLE_GQA_DECODE = True
    with (
        pytest.raises(RuntimeError, match="VLLM_METAL_DISABLE_GQA_DECODE"),
        paged_native.open_native_decode(),
    ):
        pytest.fail("nonstock routing accepted")
    monkeypatch.setattr(paged_native.metadata, "version", lambda _name: "0.35.0")
    with (
        pytest.raises(paged_native.NativeDecodeUnavailable, match=r"0\.35\.0"),
        paged_native.open_native_decode(),
    ):
        pytest.fail("unverified version accepted")


def test_bound_native_dispatch_reuses_resident_inputs_and_routing() -> None:
    q, k, v, tables = make_inputs(2, 21, 16, Geometry(), seed=182)
    lengths = np.full((len(q),), 21, dtype=np.int32)
    prepared: list[tuple[np.ndarray, ...]] = []
    calls: list[tuple[object, ...]] = []
    routed: list[int] = []

    def encode(*args: object, **kwargs: object) -> object:
        calls.append(args)
        assert kwargs == {"window_seqlen_q": 1, "num_decode_requests": 2}
        return q

    def route(ctx: SimpleNamespace, count: int, _ops: object) -> dict[str, int]:
        assert ctx.context_lens == lengths.tolist()
        routed.append(count)
        return {"num_decode_requests": count}

    mx = SimpleNamespace(
        int32=np.int32, arange=np.arange, eval=lambda *arrays: prepared.append(arrays)
    )
    ops = SimpleNamespace(paged_attention_primitive=encode)
    adapter = paged_native.NativeDecode(mx, ops, SimpleNamespace, route, "test")
    dispatch = adapter.bind_uniform(q, k, v, tables, lengths, sequence_length=21, scale=0.125)
    assert not calls
    assert dispatch() is q and dispatch() is q
    assert routed == [2] and len(prepared) == 1
    offsets = prepared[0][-1]
    np.testing.assert_array_equal(offsets, [0, 1, 2])
    for args in calls:
        assert all(
            args[i] is array
            for i, array in ((0, q), (1, k), (2, v), (6, tables), (7, lengths), (8, offsets))
        )


def test_timing_pairs_alternate_and_wait_for_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "bench_fixed_paged_decode.py"
    time_pairs = runpy.run_path(str(example))["_time_pair_series"]
    elapsed = 0
    calls = []

    def sync(_stream: object) -> None:
        nonlocal elapsed
        elapsed += 1
        calls.append("sync")

    def evaluate(arm: str) -> None:
        nonlocal elapsed
        elapsed += 2 if arm == "stock" else 4
        calls.append(arm)

    monkeypatch.setitem(time_pairs.__globals__, "perf_counter_ns", lambda: elapsed)
    mx = SimpleNamespace(gpu="gpu", synchronize=sync, eval=evaluate)
    assert time_pairs(mx, lambda: "stock", lambda: "fixed", 2) == ([3, 3], [5, 5])
    assert calls == [
        event for arm in ("stock", "fixed", "fixed", "stock") for event in ("sync", arm, "sync")
    ]
