"""Verify logical cache extraction and count differing floating-point words."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from examples.prefill_cache import _compare, compare_caches, prefill


def test_compare_counts_all_words_and_records_the_first_changed_layer() -> None:
    shape = (1, 2, 3, 4)
    k = np.zeros(shape, dtype=np.float16)
    v = np.zeros(shape, dtype=np.float32)
    flipped, changed = k.copy(), v.copy()
    flipped[0, 1, 1, 1] = -0.0
    changed[0, 0, 2, :2] = 1.0
    words = {k.dtype: np.uint16, v.dtype: np.uint32}
    expected = [(k, v)] * 3
    actual = [(k, v), (flipped, changed), (flipped, v)]
    assert _compare(actual, expected, 3, words) == {
        "k_words": 3 * k.size,
        "v_words": 3 * v.size,
        "k_mismatches": 2,
        "v_mismatches": 2,
        "first_differing_layer": 1,
    }
    with pytest.raises(ValueError, match="length"):
        _compare(actual, expected, 2, words)


@pytest.mark.parametrize("prefixes,size", [([], 1), ([[1]], 0), ([[1]], 2), ([[1], []], 2)])
def test_rejects_incomplete_or_empty_input(prefixes: list[list[int]], size: int) -> None:
    with pytest.raises(ValueError):
        compare_caches(None, prefixes, size)


@pytest.mark.metal
def test_prefill_extracts_mixed_lengths_with_real_llama(tiny_llama: Path) -> None:
    mx = import_module("mlx.core")
    model, _ = import_module("mlx_lm").load(str(tiny_llama))
    # Make the value cache carry the token embedding, so lost or shifted tokens are visible.
    value_proj = model.layers[0].self_attn.v_proj
    value_proj.weight = mx.eye(value_proj.weight.shape[0], dtype=value_proj.weight.dtype)
    prefixes = [[3], [4, 5, 3], [5, 3], [4]]
    mixed = prefill(model, prefixes[:2])
    short, long = [mixed[0].extract(i).keys_and_values()[1] for i in range(2)]
    assert short.shape[2] == 1 and long.shape[2] == 3
    assert (short != 0).any().item()
    assert not (long[:, :, 0] == long[:, :, 1]).all().item()

    rows = compare_caches(model, prefixes, 2)
    assert rows == [
        {
            "prompt_index": i,
            "slot": i % 2,
            "prefix_tokens": len(prefix),
            "k_words": len(prefix) * model.args.hidden_size,
            "v_words": len(prefix) * model.args.hidden_size,
            "k_mismatches": 0,
            "v_mismatches": 0,
            "first_differing_layer": None,
        }
        for i, prefix in enumerate(prefixes)
    ]


@pytest.mark.metal
def test_short_prefill_keeps_physical_width_and_logical_offsets_separate(tiny_llama: Path) -> None:
    mx = import_module("mlx.core")
    model, _ = import_module("mlx_lm").load(str(tiny_llama))
    prefixes = [[2, 3, 4, 3, 4, 2, 3], [4, 2, 3, 4, 3, 2, 4, 2]]
    layers = prefill(model, prefixes, pad_short=True)
    assert layers[0].offset.tolist() == [7, 8]
    assert layers[0].left_padding.tolist() == [2, 1]
    # A real next token sees the same positions as after an unpadded prefill.
    model(mx.array([[4], [3]]), cache=layers)
    for slot, (row, token) in enumerate(zip(prefixes, [4, 3], strict=True)):
        single = prefill(model, [row])
        model(mx.array([[token]]), cache=single)
        expected = single[0].extract(0).keys_and_values()
        actual = layers[0].extract(slot).keys_and_values()
        for batch_view, solo_view in zip(actual, expected, strict=True):
            assert batch_view.shape[2] == len(row) + 1
            assert mx.array_equal(batch_view.view(mx.uint16), solo_view.view(mx.uint16))
