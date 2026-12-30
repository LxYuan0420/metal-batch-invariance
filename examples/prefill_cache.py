"""Compare live per-prompt KV entries after standalone and batched MLX-LM prefill."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from importlib import import_module
from typing import Any

# MLX 0.32.5 selects vector SDPA through eight queries. Keep a short solo
# prefix on the same full-attention path it takes beside a longer prompt.
FULL_ATTENTION_WIDTH = 9


def prefill(model: Any, prefixes: list[list[int]], *, pad_short: bool = False) -> list[Any]:
    """Prefill every supplied token into fresh, nonrotating MLX-LM batch KV caches."""
    if not prefixes or any(not row for row in prefixes):
        raise ValueError("prefill requires at least one token in each prefix")
    cache = import_module("mlx_lm.models.cache")
    batch = import_module("mlx_lm.generate").PromptProcessingBatch(
        model,
        list(range(len(prefixes))),
        [cache.make_prompt_cache(model) for _ in prefixes],
    )
    if not batch.prompt_cache or not all(
        isinstance(layer, cache.BatchKVCache) for layer in batch.prompt_cache
    ):
        raise ValueError("prefill comparison requires BatchKVCache at every layer")
    if not pad_short or max(map(len, prefixes)) >= FULL_ATTENTION_WIDTH:
        batch.prompt(prefixes)
    else:
        # All rows have the same physical width, so PromptProcessingBatch
        # cannot infer their logical ends. Use its normal right-padding protocol.
        lengths = [len(row) for row in prefixes]
        padding = [FULL_ATTENTION_WIDTH - length for length in lengths]
        for layer in batch.prompt_cache:
            layer.prepare(lengths=lengths, right_padding=padding)
        batch.prompt([row + [0] * pad for row, pad in zip(prefixes, padding, strict=True)])
        for layer in batch.prompt_cache:
            layer.finalize()
        import_module("mlx.core").eval([layer.state for layer in batch.prompt_cache])
    return batch.prompt_cache


def _logical_row(caches: list[Any], slot: int) -> Iterator[tuple[Any, Any]]:
    for layer in caches:
        yield layer.extract(slot).keys_and_values()


def _compare(
    batched: Iterable[tuple[Any, Any]],
    solo: Iterable[tuple[Any, Any]],
    tokens: int,
    word_types: dict[Any, Any],
) -> dict[str, int | None]:
    totals = [0, 0]
    compared = [0, 0]
    first = None
    for layer, (batch_kv, solo_kv) in enumerate(zip(batched, solo, strict=True)):
        for field, (actual, expected) in enumerate(zip(batch_kv, solo_kv, strict=True)):
            if actual.shape != expected.shape or actual.ndim != 4 or actual.shape[0] != 1:
                raise ValueError(f"unaligned logical KV shapes at layer {layer}")
            if actual.shape[2] != tokens:
                raise ValueError(
                    f"logical cache length differs from prefix length at layer {layer}"
                )
            if actual.dtype != expected.dtype or actual.dtype not in word_types:
                raise ValueError(f"unsupported or mismatched KV dtypes at layer {layer}")
            word = word_types[actual.dtype]
            count = int((actual.view(word) != expected.view(word)).sum().item())
            totals[field] += count
            compared[field] += int(actual.size)
            if count and first is None:
                first = layer
    return {
        "k_words": compared[0],
        "v_words": compared[1],
        "k_mismatches": totals[0],
        "v_mismatches": totals[1],
        "first_differing_layer": first,
    }


def compare_caches(
    model: Any, prefixes: list[list[int]], batch_size: int, *, pad_short: bool = False
) -> list[dict[str, int | None]]:
    """Compare each row in complete contiguous groups with its own fresh singleton cache."""
    if batch_size < 1 or not prefixes or len(prefixes) % batch_size:
        raise ValueError("prefixes must form complete groups of positive batch_size")
    if any(not row for row in prefixes):
        raise ValueError("prefill requires at least one token in each prefix")
    mx = import_module("mlx.core")
    word_types = {mx.float16: mx.uint16, mx.bfloat16: mx.uint16, mx.float32: mx.uint32}
    records = []
    for start in range(0, len(prefixes), batch_size):
        group = prefixes[start : start + batch_size]
        batched = prefill(model, group, pad_short=pad_short)
        for slot, prefix in enumerate(group):
            counts = _compare(
                _logical_row(batched, slot),
                _logical_row(prefill(model, [prefix], pad_short=pad_short), 0),
                len(prefix),
                word_types,
            )
            records.append(
                {"prompt_index": start + slot, "slot": slot, "prefix_tokens": len(prefix), **counts}
            )
        del batched
    return records
