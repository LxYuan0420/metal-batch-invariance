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
from mbi.metal_probe import metal_status
from mbi.types import Sampling

from support_examples import Model


def test_scoped_worker_restores_hidden_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    class Linear:
        weight = np.eye(4, dtype=np.float16)

    class Llama:
        __module__ = "mlx_lm.models.llama"
        args = SimpleNamespace(tie_word_embeddings=False)

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("", self), ("attn", owner), ("attn.k_proj", owner["k_proj"])]

    original = Linear()
    owner: dict[str, Any] = {"k_proj": original}
    model = Llama()
    config = Model()
    cache = SimpleNamespace(turboquant=False, head_dim=128, block_size=16)
    native = ModuleType("native_ops")

    def primitive() -> None:
        raise AssertionError("unexpected call")

    native.__dict__["paged_attention_primitive"] = primitive

    class Base:
        vllm_config = SimpleNamespace(model_config=config)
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
        QuantizedLinear=type(None),
        Embedding=object,
        QuantizedEmbedding=object,
    )
    modules = {"mlx.nn": nn, "mlx.core": SimpleNamespace(float16=np.float16, bfloat16=object())}
    monkeypatch.setattr(ops, "import_module", modules.__getitem__)
    monkeypatch.setitem(sys.modules, "vllm_metal.v1.worker", SimpleNamespace(MetalWorker=Base))
    capabilities = {"decode_routing_metadata": True}
    metal = SimpleNamespace(
        get_ops=lambda: native, paged_attention_capabilities=lambda _: capabilities
    )
    monkeypatch.setitem(sys.modules, "vllm_metal.metal", metal)
    worker_type = runpy.run_module("mbi.vllm_metal_patch")["InvariantWorker"]
    worker = worker_type()
    worker.load_model()
    assert worker.mbi_operations() == ("matmul", "paged_decode")
    bound = model.named_modules()[-1][1]
    assert bound is not original and bound.out_features == 4
    assert worker.execute_model("schedule")
    assert native.paged_attention_primitive is primitive
    capabilities["decode_routing_metadata"] = False
    with pytest.raises(ValueError, match="routing metadata"):
        worker.mbi_operations()
    capabilities["decode_routing_metadata"] = True
    cache.turboquant = True
    with pytest.raises(ValueError, match="uncompressed"):
        worker.mbi_operations()
    worker.shutdown()
    assert worker.closed and owner["k_proj"] is original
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
        assert set(names) & {"vllm_metal.matmul", "vllm_metal.qmm"}
