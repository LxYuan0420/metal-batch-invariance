"""Exercise op capture on the installed MLX-LM architectures with tiny local weights."""

import importlib
from typing import Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status
from mbi.op_taps import capture_mlx_ops

pytestmark = pytest.mark.metal

_OPS = (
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


def _seeded_model(mx: Any, architecture: Any, args: Any) -> Any:
    # MLX exposes its seed as two uint32 words through a read-only state.
    high, low = mx.random.state[0].tolist()
    try:
        mx.random.seed(185)
        return architecture.Model(args)
    finally:
        mx.random.seed((high << 32) | low)


@pytest.mark.parametrize(("family", "dtype"), [("qwen2", "float16"), ("llama", "bfloat16")])
def test_capture_preserves_logits_and_restores_every_module(
    family: str, dtype: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    architecture = importlib.import_module(f"mlx_lm.models.{family}")
    args = architecture.ModelArgs(
        model_type=family,
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=96,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-5,
        vocab_size=16,
    )
    model = _seeded_model(mx, architecture, args)
    model.set_dtype(getattr(mx, dtype))
    model.eval()

    token_rows = ((1, 2, 3, 4), (5, 6))
    padded = mx.array([[1, 2, 3, 4], [5, 6, 0, 0]])
    slot, last_token = 1, 1
    layer = model.layers[0]
    query = layer.self_attn.q_proj(layer.input_layernorm(model.model.embed_tokens(padded)))
    target = query[slot, last_token]
    target_words = np.asarray(target.view(mx.uint16)).tobytes()
    target_values = tuple(target.astype(mx.float32).tolist())

    def bindings() -> dict[str, int]:
        return {name: id(module) for name, module in model.named_modules()}

    original_bindings = bindings()
    before = np.asarray(model(padded).view(mx.uint16)).copy()
    assert before.shape == (2, 4, args.vocab_size)
    original_forward = architecture.Model.__call__
    during = []

    def observe_forward(instance: Any, inputs: Any) -> Any:
        logits = original_forward(instance, inputs)
        during.append(logits)
        return logits

    with monkeypatch.context() as patch:
        patch.setattr(architecture.Model, "__call__", observe_forward)
        trace = capture_mlx_ops(model, token_rows, slot=slot)
    assert bindings() == original_bindings
    assert len(during) == 1
    np.testing.assert_array_equal(np.asarray(during[0].view(mx.uint16)), before)
    np.testing.assert_array_equal(np.asarray(model(padded).view(mx.uint16)), before)
    assert [v.name for v in trace] == [
        f"layers.{layer_index}.{op}" for layer_index in range(args.num_hidden_layers) for op in _OPS
    ]
    assert {v.dtype for v in trace} == {dtype}
    captured_query = next(v for v in trace if v.name == "layers.0.self_attn.q_proj")
    assert captured_query.words == target_words
    assert captured_query.values == target_values


def test_glm_captures_the_experts_used_by_the_routed_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    glm = pytest.importorskip("mlx_lm.models.glm4_moe_lite")
    args = glm.ModelArgs(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        v_head_dim=32,
    )
    model = _seeded_model(mx, glm, args)
    model.eval()
    mlp = model.layers[1].mlp
    gate = mlp.gate
    # The default zero weights send every token to the same experts.
    gate.weight = mx.random.normal(gate.weight.shape, key=mx.random.key(7))
    received = []
    switch = glm.SwitchGLU.__call__

    def observe(instance: Any, x: Any, indices: Any) -> Any:
        received.append(indices)
        return switch(instance, x, indices)

    monkeypatch.setattr(glm.SwitchGLU, "__call__", observe)
    trace = capture_mlx_ops(model, ((1, 2, 3), (4, 5)), slot=1)
    assert mlp.gate is gate and model.layers[1].mlp is mlp
    (route,) = (op for op in trace if op.expert_ids)
    assert route.name == "layers.1.mlp.gate"
    assert route.expert_ids == tuple(received[0][1, 1].tolist())
    assert route.expert_ids != tuple(received[0][1, 2].tolist())  # right padding
