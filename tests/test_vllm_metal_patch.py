"""Exercise worker-local projection ownership and cache activation."""

from __future__ import annotations

import importlib.util
import os
import runpy
import sys
from contextlib import closing
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi import invariant
from mbi.backends.vllm_metal import VllmMetalBackend
from mbi.invariant import ops
from mbi.kernels import quantized
from mbi.metal_probe import metal_status
from mbi.types import Sampling

from support_examples import Model


@pytest.mark.parametrize(
    ("operations", "expected_blocks", "options"),
    [
        (("matmul", "paged_decode"), None, {}),
        (("qmm_tile32", "paged_decode"), [32], {}),
        (("qmm_tile32", "paged_decode", "paged_prefill"), [32], {"mbi_fixed_prefill": True}),
        (("qmm", "paged_decode"), [16, 16], {"mbi_legacy_qmm": True}),
        (("qmm_tile32",), [32], {"mbi_ops": ["qmm"]}),
        (("paged_decode",), None, {"mbi_ops": ["paged_decode"]}),
    ],
)
def test_scoped_worker_restores_hidden_projection(
    monkeypatch: pytest.MonkeyPatch,
    operations: tuple[str, ...],
    expected_blocks: list[int] | None,
    options: dict[str, bool | list[str]],
) -> None:
    class Linear:
        weight = np.eye(4, dtype=np.float16)

    class QuantizedLinear(dict[str, Any]):
        mode = "affine"
        group_size = 64
        bits = 4
        weight = np.zeros((4, 8), dtype=np.uint32)
        scales = np.ones((4, 1), dtype=np.float16)
        biases = np.zeros_like(scales)

    class Llama:
        __module__ = "mlx_lm.models.llama"
        args = SimpleNamespace(tie_word_embeddings=False)

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("", self), ("attn", owner), ("attn.k_proj", owner["k_proj"])]

    decode = "paged_decode" in operations
    original = Linear() if "matmul" in operations else QuantizedLinear()
    owner: dict[str, Any] = {"k_proj": original}
    model = Llama()
    config = Model()
    cache = SimpleNamespace(turboquant=not decode, head_dim=128, block_size=16)
    native = ModuleType("native_ops")

    def primitive() -> None:
        raise AssertionError("unexpected call")

    native.__dict__["paged_attention_primitive"] = primitive

    class Base:
        vllm_config = SimpleNamespace(model_config=config, additional_config=options)
        model_runner = SimpleNamespace(paged_attention_runtime=SimpleNamespace(kv_cache=cache))
        closed = False

        def load_model(self) -> None:
            self.model = model

        def get_model(self) -> Llama:
            return self.model

        def execute_model(self, request: str) -> bool:
            assert request == "schedule"
            return native.paged_attention_primitive is not primitive

        def shutdown(self) -> None:
            self.closed = True

    nn = SimpleNamespace(
        Module=object,
        Linear=Linear,
        QuantizedLinear=QuantizedLinear,
        Embedding=object,
        QuantizedEmbedding=object,
    )
    blocks: list[int] = []

    def capture(x: np.ndarray, *weights: Any, **kwargs: Any) -> np.ndarray:
        blocks.append(len(x))
        return x[:, :4]

    mx = SimpleNamespace(
        float16=np.float16,
        bfloat16=object(),
        uint32=np.uint32,
        contiguous=np.ascontiguousarray,
        pad=np.pad,
        concatenate=np.concatenate,
        quantized_matmul=capture,
    )
    modules = {"mlx.nn": nn, "mlx.core": mx}
    monkeypatch.setattr(quantized, "import_module", modules.__getitem__)
    monkeypatch.setattr(ops, "import_module", modules.__getitem__)
    monkeypatch.setitem(sys.modules, "vllm_metal.v1.worker", SimpleNamespace(MetalWorker=Base))
    capabilities = {"decode_routing_metadata": decode}
    metal = SimpleNamespace(
        get_ops=lambda: native, paged_attention_capabilities=lambda _: capabilities
    )
    monkeypatch.setitem(sys.modules, "vllm_metal.metal", metal)
    worker_type = runpy.run_module("mbi.vllm_metal_patch")["InvariantWorker"]
    worker = worker_type()
    worker.load_model()
    assert worker.mbi_operations() == operations
    bound = model.named_modules()[-1][1]
    if operations == ("paged_decode",):
        assert bound is original
    else:
        assert bound is not original and bound.out_features == 4
    if expected_blocks is not None:
        x = np.arange(17 * 64, dtype=np.float16).reshape(1, 17, 64)
        np.testing.assert_array_equal(bound(x[:, :1]), x[:, :1, :4])
        assert blocks == expected_blocks[:1]
        blocks.clear()
        np.testing.assert_array_equal(bound(x), x[..., :4])
        assert blocks == expected_blocks
    assert worker.execute_model("schedule") is decode
    assert native.paged_attention_primitive is primitive
    if decode:
        capabilities["decode_routing_metadata"] = False
        with pytest.raises(ValueError, match="routing metadata"):
            worker.mbi_operations()
        capabilities["decode_routing_metadata"] = True
        cache.turboquant = True
        with pytest.raises(ValueError, match="uncompressed"):
            worker.mbi_operations()
    worker.shutdown()
    assert worker.closed and owner["k_proj"] is original
    assert worker.mbi_operations() == ()
    if not decode:
        monkeypatch.setitem(options, "mbi_fixed_prefill", True)
        invalid = worker_type()
        with pytest.raises(ValueError, match="requires fixed paged decode"):
            invalid.load_model()
        assert owner["k_proj"] is original and invalid.mbi_operations() == ()
    config.is_moe = True
    stock = worker_type()
    stock.load_model()
    assert stock.mbi_operations() == ()
    assert not stock.execute_model("schedule")
    stock.shutdown()
    assert stock.closed


@pytest.mark.metal
def test_native_worker_reports_effective_operations() -> None:
    """Use an explicit local eligible checkpoint so CI never downloads model weights."""
    checkpoint = os.environ.get("MBI_VLLM_SMOKE_MODEL")
    if not checkpoint or importlib.util.find_spec("vllm_metal") is None:
        pytest.skip(
            "set MBI_VLLM_SMOKE_MODEL to an eligible local checkpoint with vllm-metal installed"
        )
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    with (
        invariant.use_invariant(),
        closing(VllmMetalBackend(checkpoint, max_num_seqs=2)) as backend,
    ):
        result = backend.generate(
            ["A short sentence", "A longer sentence about the sky"], sampling=Sampling(max_tokens=3)
        )
        assert len(result) == 2 and all(len(row.token_ids) >= 2 for row in result)
        names = backend.invariant_manifest().swapped_ops
        assert "vllm_metal.paged_decode" in names
        assert set(names) & {"vllm_metal.matmul", "vllm_metal.qmm_tile32"}
