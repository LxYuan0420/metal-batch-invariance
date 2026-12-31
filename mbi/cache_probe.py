"""Compare a cold prompt with the same prompt after a mixed-batch KV primer."""

from __future__ import annotations

import random
import struct
from collections.abc import Callable, Iterable
from typing import Any

from mbi.backends.vllm_metal import parse_completion
from mbi.types import Completion

BLOCK_SIZE = 16
MAX_TOKENS = 16
PREFIX_BLOCKS = (1, 2, 4, 8)
TRIALS = 5
TOP_K = 5
SEED = 216
TOKEN_RANGE = range(500, 6000)
# Unaligned tails force the primer and target to end in distinct partial blocks.
TARGET_TAIL = BLOCK_SIZE + 1
PRIMER_TAIL = 5
NEIGHBOR_TOKENS = 105
MAX_PRIMER_TOKENS = max(PREFIX_BLOCKS) * BLOCK_SIZE + PRIMER_TAIL + NEIGHBOR_TOKENS


def _submit(engine: Any, rows: list[list[int]], settings: Any, *, hit: int = 0) -> list[Any]:
    requests = [{"prompt_token_ids": row} for row in rows]
    outputs = engine.generate(requests, settings, use_tqdm=False)
    if [out.prompt_token_ids for out in outputs] != rows:
        raise ValueError("cache probe returned missing or reordered requests")
    for out in outputs:
        cached = getattr(out, "num_cached_tokens", None)
        if cached != hit:
            raise ValueError(f"expected {hit} cached tokens, got {cached}")
        if len(out.outputs) != 1 or len(out.outputs[0].token_ids) != settings.max_tokens:
            raise ValueError("cache probe requires one full-length completion per request")
    return outputs


def _first(left: Iterable[object], right: Iterable[object]) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y), None)


def _bits(value: float) -> bytes:
    return struct.pack("!d", value)


def _tops(row: Completion) -> Iterable[tuple[tuple[int, bytes], ...]]:
    # The backend parser already orders alternatives by token ID.
    for step in row.top_logprobs:
        yield tuple((item.token_id, _bits(item.logprob)) for item in step)


def _compare(left: Completion, right: Completion) -> dict[str, int | None]:
    return {
        "first_token": _first(left.token_ids, right.token_ids),
        "first_score": _first(map(_bits, left.chosen_logprobs), map(_bits, right.chosen_logprobs)),
        "first_top": _first(_tops(left), _tops(right)),
    }


def probe(engine: Any, params: Callable[..., Any], *, caching: bool) -> list[dict[str, int | None]]:
    """Return zero-based first differences for the same trials with caching on or off."""
    greedy = dict(temperature=0, seed=0, ignore_eos=True, detokenize=False)
    sample = params(max_tokens=MAX_TOKENS, logprobs=TOP_K, **greedy)
    prime = params(max_tokens=1, **greedy)
    rng = random.Random(SEED)

    def tokens(size: int) -> list[int]:
        return [rng.choice(TOKEN_RANGE) for _ in range(size)]

    def reset() -> None:
        if caching and not engine.reset_prefix_cache():
            raise RuntimeError("could not reset the prefix cache")

    def measure(target: list[int], hit: int) -> Completion:
        (out,) = _submit(engine, [target], sample, hit=hit)
        row = parse_completion(out)
        if any(len(step) < TOP_K for step in row.top_logprobs):
            raise ValueError("cache probe requires all top-five alternatives")
        return row

    results: list[dict[str, int | None]] = []
    for blocks in PREFIX_BLOCKS:
        length = blocks * BLOCK_SIZE
        for trial in range(TRIALS):
            prefix = tokens(length)
            target = prefix + tokens(TARGET_TAIL)
            neighbor = tokens(NEIGHBOR_TOKENS)
            primer = prefix + tokens(PRIMER_TAIL)
            if primer[length] == target[length]:
                raise ValueError("primer must differ immediately after the shared prefix")
            reset()
            cold = measure(target, 0)
            reset()
            _submit(engine, [neighbor, primer] if trial % 2 else [primer, neighbor], prime)
            hit = length if caching else 0
            hot = measure(target, hit)
            # Keep the target's hit length fixed while varying the primer's batch.
            reset()
            _submit(engine, [primer], prime)
            solo = measure(target, hit)
            row = {"prefix": length, "hit": hit, **_compare(cold, hot)}
            row.update({f"primer_{key}": value for key, value in _compare(solo, hot).items()})
            results.append(row)
    return results
