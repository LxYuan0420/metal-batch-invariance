"""Check solo shapes and compare a real cached Qwen2 decode with one uncached pass."""

import importlib
from collections.abc import Iterator, Sequence
from contextlib import closing
from copy import deepcopy
from typing import Any

import numpy as np
import pytest
from mbi.backends.mlx_lm import PREFILL_STEP_SIZE, generation_steps
from mbi.invariant.ops import ProjectionPlan
from mbi.metal_probe import metal_status
from mbi.rl.forward import _attention, _project, teacher_scores
from mbi.types import Sampling

_PROMPT = list(range(1, 18))
_DECODE_STEPS = 8
_REFIT_STEPS = 10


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


@pytest.fixture
def tiny_qwen() -> Iterator[Any]:
    """Build a trainable Qwen2 and isolate the random state used during quantization."""
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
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
        yield qwen.Model(args)
    finally:
        mx.random.seed((high << 32) | low)


def _snapshot(master: Any) -> Any:
    """Pack one evaluation copy while retaining the optimizer's FP32 weights."""
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    model = deepcopy(master)
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    model.eval()
    mx.eval(model.parameters())
    return model


def _sample(model: Any) -> tuple[list[int], Any]:
    """Start a new KV cache for each version of the weights."""
    mx = importlib.import_module("mlx.core")
    sampling = Sampling(max_tokens=_DECODE_STEPS)
    with closing(generation_steps(model, _TokenIds(), [_PROMPT], sampling)) as steps:
        samples = [(token, scores) for _, token, scores in steps]
    assert len(samples) == _DECODE_STEPS
    return [token for token, _ in samples], mx.stack([scores for _, scores in samples])


@pytest.mark.metal
def test_teacher_matches_decode_bits_and_restores_the_stock_model(tiny_qwen: Any) -> None:
    mx = importlib.import_module("mlx.core")
    qwen = importlib.import_module("mlx_lm.models.qwen2")
    model = _snapshot(tiny_qwen)
    emitted, expected = _sample(model)
    native = qwen.scaled_dot_product_attention
    embedding = model.model.embed_tokens
    plan = ProjectionPlan(model)
    with pytest.raises(ValueError, match="one prefill chunk"):
        teacher_scores(model, plan, [1] * (PREFILL_STEP_SIZE + 2), emitted)
    with pytest.raises(ValueError, match="emitted tokens"):
        teacher_scores(model, plan, _PROMPT, [])
    result = teacher_scores(model, plan, _PROMPT, emitted)
    assert result.shape == expected.shape == (_DECODE_STEPS, model.args.vocab_size)
    assert mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item()
    assert qwen.scaled_dot_product_attention is native
    assert not plan.active and model.model.embed_tokens is embedding


@pytest.mark.metal
def test_refit_parity(tiny_qwen: Any) -> None:
    """A persistent sampler must follow ten updates, including the tied readout."""
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    dequantize = importlib.import_module("mlx_lm.utils").dequantize_model
    loss = importlib.import_module("mlx_lm.tuner.trainer").default_loss
    optimizer = importlib.import_module("mlx.optimizers").SGD(learning_rate=0.01)
    batch = mx.array([_PROMPT])
    lengths = mx.array([[1, batch.shape[1] - 1]])
    teacher = _snapshot(tiny_qwen)
    sampler = deepcopy(teacher)
    _, previous = _sample(sampler)

    for step in range(1, _REFIT_STEPS + 1):
        # Straight-through update: differentiate at the deployed values and
        # accumulate the gradient on the unrounded master weights.
        dequantize(teacher)
        teacher.set_dtype(mx.float32)
        teacher.train()
        _, gradients = nn.value_and_grad(teacher, loss)(teacher, batch, lengths)
        optimizer.update(tiny_qwen, gradients)
        mx.eval(tiny_qwen.parameters(), optimizer.state)

        teacher = _snapshot(tiny_qwen)
        old = sampler.model.embed_tokens.weight
        assert not mx.array_equal(old, teacher.model.embed_tokens.weight).item(), step
        sampler.update(teacher.parameters())
        emitted, scores = _sample(sampler)
        expected = teacher_scores(teacher, ProjectionPlan(teacher), _PROMPT, emitted)
        assert not mx.array_equal(scores[0], previous[0]).item(), step
        assert mx.all(mx.isfinite(scores)).item(), step
        assert scores.dtype == expected.dtype == mx.float16
        assert mx.array_equal(scores.view(mx.uint16), expected.view(mx.uint16)).item(), step
        previous = scores
