"""Measure repeat and microbatch differences on the same FP32 training examples."""

import importlib
from typing import Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status

pytestmark = pytest.mark.metal
_BATCH = 8
_STEPS = 16
_REPEATS = 5


@pytest.mark.parametrize("tokens", [[[]], [[3]], [[4, 4, 4]], [[4, 0, 4], [1, 0, 4]]])
def test_lookup_gradient(tokens: list[list[int]]) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    from examples.ordered_embedding import lookup, mx

    # Integer-valued contributions sum exactly in FP32 regardless of grouping.
    weight = np.arange(15, dtype=np.float32).reshape(5, 3)
    ids = np.array(tokens, dtype=np.int32)
    rows = np.arange(ids.size * 3, dtype=np.float32).reshape(*ids.shape, 3) - 3
    expected = np.zeros_like(weight)
    np.add.at(expected, ids, rows)
    (out,), (grad,) = mx.vjp(
        lambda w: lookup(w, mx.array(ids)), [mx.array(weight)], [mx.array(rows)]
    )
    np.testing.assert_array_equal(np.asarray(out), weight[ids])
    np.testing.assert_array_equal(np.asarray(grad), expected)


def _gradients(model: Any, batch: Any, width: int) -> dict[str, np.ndarray]:
    """Average equal-length microbatches in input order, as in the MLX-LM trainer."""
    from examples.ordered_embedding import mx, nn

    trees = importlib.import_module("mlx.utils")
    loss = importlib.import_module("mlx_lm.tuner.trainer").default_loss
    evaluate = nn.value_and_grad(model, loss)
    lengths = mx.array([[1, _STEPS]] * width)
    total = None
    for start in range(0, _BATCH, width):
        _, grad = evaluate(model, batch[start : start + width], lengths)
        total = grad if total is None else trees.tree_map(lambda a, b: a + b, total, grad)
        mx.eval(total)
    mean = trees.tree_map(lambda x: x / (_BATCH // width), total)
    mx.eval(mean)
    result = {}
    for name, value in trees.tree_flatten(mean):
        assert value.dtype == mx.float32 and np.isfinite(np.asarray(value)).all(), name
        result[name] = np.asarray(value).view(np.uint32)
    assert result.keys() == dict(trees.tree_flatten(model.trainable_parameters())).keys()
    return result


def _changed(reference: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> int:
    assert reference.keys() == other.keys()
    return sum(int(np.count_nonzero(bits != other[name])) for name, bits in reference.items())


def test_repeated_backward_passes(tiny_qwen: Any) -> None:
    from examples.ordered_embedding import OrderedEmbedding, mx

    # Overlap token IDs across rows so each embedding has multiple contributors.
    batch = mx.array([[1] + [(j + 3 * i) % 32 + 1 for j in range(_STEPS)] for i in range(_BATCH)])
    stock = tiny_qwen.model.embed_tokens
    ordered = OrderedEmbedding(*stock.weight.shape)
    ordered.weight = stock.weight
    print("lookup  width  max changes on repeat  changes vs full batch")
    for label, embedding in (("stock", stock), ("ordered", ordered)):
        tiny_qwen.model.embed_tokens = embedding
        full = _gradients(tiny_qwen, batch, _BATCH)
        for width in (_BATCH, 4, 2, 1):
            first = full if width == _BATCH else _gradients(tiny_qwen, batch, width)
            drift = max(
                _changed(first, _gradients(tiny_qwen, batch, width)) for _ in range(_REPEATS - 1)
            )
            print(label, width, drift, _changed(full, first))
            if embedding is ordered:
                assert drift == 0, width
