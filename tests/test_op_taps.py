"""Exercise the same per-instance tap bindings with CPU arrays and fake dense blocks."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi.op_taps import capture_mlx_ops


class Modules(dict):
    """MLX Module's submodules are accessed as attributes backed by dictionary entries."""

    __getattr__ = dict.__getitem__


@dataclass
class Shift:
    value: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x + np.float32(self.value)


class DenseBlock(Modules):
    def __init__(self, *, linear: bool = False) -> None:
        super().__init__(
            mlp=Modules(gate_proj=Shift(6), up_proj=Shift(7), down_proj=Shift(8)),
            input_layernorm=Shift(0),
            post_attention_layernorm=Shift(5),
        )
        self.is_linear = linear
        if linear:
            self["linear_attn"] = Modules(
                in_proj_qkv=Shift(1),
                in_proj_z=Shift(2),
                in_proj_b=Shift(3),
                in_proj_a=Shift(4),
                out_proj=Shift(5),
            )
        else:
            self["self_attn"] = Modules(
                q_proj=Shift(1), k_proj=Shift(2), v_proj=Shift(3), o_proj=Shift(4)
            )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        m = self.mlp
        h = self.input_layernorm(x)
        if self.is_linear:
            a = self.linear_attn
            h = x + a.out_proj(a.in_proj_qkv(h) + a.in_proj_z(h) + a.in_proj_b(h) + a.in_proj_a(h))
        else:
            a = self.self_attn
            h = x + a.o_proj(a.q_proj(h) + a.k_proj(h) + a.v_proj(h))
        p = self.post_attention_layernorm(h)
        return h + m.down_proj(m.gate_proj(p) + m.up_proj(p))


class Model:
    def __init__(self, family: str, depth: int = 1) -> None:
        hybrid = family == "qwen3_5"
        name = "DecoderLayer" if hybrid else "TransformerBlock"
        block = type(name, (DenseBlock,), {"__module__": f"mlx_lm.models.{family}"})
        self.layers: list[Any] = [block(linear=hybrid and i == 0) for i in range(depth)]

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        h = np.stack((tokens, -tokens), axis=-1).astype(np.float32)
        for layer in self.layers:
            h = layer(h)
        return h


@pytest.fixture
def fake_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    def evaluate(*vectors: np.ndarray) -> None:
        assert vectors and all(x.ndim == 1 for x in vectors)

    fake = SimpleNamespace(
        array=np.asarray,
        eval=evaluate,
        bfloat16=np.dtype("uint16"),
        float16=np.dtype("float16"),
        float32=np.dtype("float32"),
        uint16=np.uint16,
        uint32=np.uint32,
    )
    monkeypatch.setitem(sys.modules, "mlx.core", fake)


def _bindings(model: Model) -> list[tuple[tuple[str, int], ...]]:
    return [
        tuple((key, id(value)) for key, value in owner.items())
        for layer in model.layers
        for owner in (layer, layer.linear_attn if layer.is_linear else layer.self_attn, layer.mlp)
    ]


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "gemma3_text", "llama"])
def test_probe_uses_its_real_last_token_and_ordered_projections(
    family: str, fake_mlx: None
) -> None:
    model = Model(family, depth=2)
    original = _bindings(model)
    inputs = np.array([[1, 3, 4], [6, 2, 0]])
    before = model(inputs)
    trace = capture_mlx_ops(model, [[1, 3, 4], [6, 2]], slot=1)
    paths = (
        "input_layernorm",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.attention_output",
        "self_attn.o_proj",
        "post_attention_layernorm",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    assert [v.name for v in trace] == [f"layers.{i}.{path}" for i in range(2) for path in paths]
    assert trace[0].values == (2.0, -2.0)
    assert trace[4].values == (12.0, 0.0)
    assert trace[5].values == (16.0, 4.0)
    assert trace[0].dtype == "float32"
    assert trace[0].words == np.array([2.0, -2.0], dtype=np.float32).tobytes()
    assert _bindings(model) == original
    np.testing.assert_array_equal(before, model(inputs))


def test_qwen35_taps_linear_and_full_attention_in_one_forward(fake_mlx: None) -> None:
    model = Model("qwen3_5", depth=2)
    original = _bindings(model)
    trace = capture_mlx_ops(model, [[2], [3, 4]], slot=0)
    values = {row.name: row.values for row in trace}
    assert [name for name in values if ".linear_attn." in name] == [
        f"layers.0.linear_attn.{op}"
        for op in (
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "attention_output",
            "out_proj",
        )
    ]
    assert values["layers.0.linear_attn.attention_output"] == (18.0, 2.0)
    assert values["layers.0.linear_attn.out_proj"] == (23.0, 7.0)
    assert "layers.1.self_attn.attention_output" in values
    assert _bindings(model) == original


def test_glm_latent_attention_taps_and_whole_mlp(fake_mlx: None) -> None:
    def forward(layer: Modules, x: np.ndarray) -> np.ndarray:
        a = layer.self_attn
        norm = layer.input_layernorm(x)
        q = a.q_b_proj(a.q_a_layernorm(a.q_a_proj(norm)))
        kv = a.kv_a_layernorm(a.kv_a_proj_with_mqa(norm))
        return layer.mlp(layer.post_attention_layernorm(a.o_proj(q + kv)))

    block = type(
        "Glm4MoeLiteDecoderLayer",
        (Modules,),
        {
            "__module__": "mlx_lm.models.glm4_moe_lite",
            "__call__": forward,
        },
    )
    readout = Shift(5)
    layer = block(
        input_layernorm=Shift(0),
        post_attention_layernorm=Shift(0),
        mlp=readout,
        self_attn=Modules(
            q_a_proj=Shift(1),
            q_a_layernorm=Shift(2),
            q_b_proj=Shift(3),
            kv_a_proj_with_mqa=Shift(4),
            kv_a_layernorm=Shift(5),
            o_proj=Shift(6),
        ),
    )
    model = Model("llama", depth=0)
    model.layers.append(layer)
    trace = capture_mlx_ops(model, [[1], [2, 3]], slot=1)
    values = {row.name: row.values for row in trace}
    assert values["layers.0.self_attn.attention_output"] == (21.0, 9.0)
    assert values["layers.0.mlp"] == (32.0, 20.0)
    assert layer.mlp is readout


def test_restores_exact_bindings_after_forward_or_partial_install_failure(fake_mlx: None) -> None:
    model = Model("qwen2")

    def fail(_x: np.ndarray) -> np.ndarray:
        raise RuntimeError("failed projection")

    model.layers[0].mlp["up_proj"] = fail
    original = _bindings(model)
    with pytest.raises(RuntimeError, match="failed projection"):
        capture_mlx_ops(model, [[3]], slot=0)
    assert _bindings(model) == original

    del model.layers[0].mlp["up_proj"]
    original = _bindings(model)
    with pytest.raises(ValueError, match=r"layers\.0\.mlp\.up_proj"):
        capture_mlx_ops(model, [[3]], slot=0)
    assert _bindings(model) == original


def test_unregistered_transformer_block_reports_qualified_family() -> None:
    model = Model("unknown")
    with pytest.raises(
        ValueError, match=r"unsupported op-tap layer mlx_lm\.models\.unknown\.TransformerBlock"
    ):
        capture_mlx_ops(model, [[1]], slot=0)


def test_bfloat16_slice_preserves_signed_zero_and_nan_payload(fake_mlx: None) -> None:
    model = Model("llama")
    words = np.array([0x8000, 0x7FC1], dtype=np.uint16)
    model.layers[0]["input_layernorm"] = lambda x: np.broadcast_to(words, x.shape)
    first = capture_mlx_ops(model, [[1, 2]], slot=0)[0]
    assert first.dtype == "bfloat16"
    assert first.words == words.tobytes()
    assert first.values[0] == 0.0 and math.copysign(1, first.values[0]) == -1
    assert math.isnan(first.values[1])
