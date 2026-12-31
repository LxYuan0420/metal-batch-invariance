"""Check solo shapes and compare a real cached Qwen2 decode with one uncached pass."""

import importlib
from collections.abc import Sequence
from contextlib import closing

import numpy as np
import pytest
from mbi.backends.mlx_lm import PREFILL_STEP_SIZE, generation_steps
from mbi.invariant.ops import ProjectionPlan
from mbi.metal_probe import metal_status
from mbi.rl.forward import _attention, _project, teacher_scores
from mbi.types import Sampling


class _TokenIds:
    eos_token_ids: Sequence[int] = ()

    def decode(self, tokens: list[int]) -> str:
        return " ".join(map(str, tokens))


@pytest.mark.parametrize("prefix", [0, 1, 12])
def test_replay_preserves_row_order_and_causal_prefixes(prefix: int) -> None:
    steps = 4
    width = prefix + steps
    rows = np.arange(width * 3).reshape(1, width, 3)
    weights = np.arange(6).reshape(3, 2)
    shapes = []

    def projection(layer: np.ndarray, x: np.ndarray) -> np.ndarray:
        shapes.append(x.shape)
        return x @ layer

    result = _project(projection, np.concatenate, prefix, weights, rows)
    np.testing.assert_array_equal(result, rows @ weights)
    assert shapes == [(steps, 1, 3)] + ([(1, prefix, 3)] if prefix else [])

    def uniform(
        q: np.ndarray, k: np.ndarray, v: np.ndarray, *, cache: None, scale: float, mask: np.ndarray
    ) -> np.ndarray:
        assert mask.shape == (*q.shape[:3], k.shape[2])
        assert k.shape == v.shape and q.shape[0] == v.shape[0]
        return (mask @ v) / mask.sum(axis=-1, keepdims=True)

    # Each query must see exactly its own prefix, even when future values
    # are in the same tensor. With uniform attention the output is its mean.
    causal = np.tri(width, dtype=bool)[None, None]
    x = rows[:, None]
    visible = _attention(np, uniform, prefix, causal, x, x, x, 1.0)
    expected = np.stack([x[:, :, :i].mean(axis=2) for i in range(1, width + 1)], axis=2)
    np.testing.assert_array_equal(visible, expected)


@pytest.mark.metal
def test_teacher_matches_decode_bits_and_restores_the_stock_model() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    qwen = importlib.import_module("mlx_lm.models.qwen2")
    args = qwen.ModelArgs(
        model_type="qwen2",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    high, low = mx.random.state[0].tolist()
    try:
        mx.random.seed(257)
        model = qwen.Model(args)
        model.set_dtype(mx.float16)
        nn.quantize(model, group_size=64, bits=4)
        model.eval()
        mx.eval(model.parameters())
    finally:
        mx.random.seed((high << 32) | low)
    prompt = list(range(1, 18))
    with closing(generation_steps(model, _TokenIds(), [prompt], Sampling(max_tokens=8))) as steps:
        samples = [(token, scores) for _, token, scores in steps]
    assert len(samples) == 8
    expected = mx.stack([scores for _, scores in samples])
    emitted = [token for token, _ in samples]
    native = qwen.scaled_dot_product_attention
    embedding = model.model.embed_tokens
    plan = ProjectionPlan(model)
    with pytest.raises(ValueError, match="one prefill chunk"):
        teacher_scores(model, plan, [1] * (PREFILL_STEP_SIZE + 2), emitted)
    with pytest.raises(ValueError, match="emitted tokens"):
        teacher_scores(model, plan, prompt, [])
    result = teacher_scores(model, plan, prompt, emitted)
    assert result.shape == expected.shape == (8, args.vocab_size)
    assert mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item()
    assert qwen.scaled_dot_product_attention is native
    assert not plan.active and model.model.embed_tokens is embedding
