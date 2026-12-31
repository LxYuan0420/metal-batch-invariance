"""Replay physical KV page reuse against a cold, single-request decode on Metal."""

import os
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from examples.staggered import tracked_seeds
from mbi.invariant.paged import causal_rows
from mbi.kernels.paged_decode import fixed_paged_decode
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits

BLOCK, DIM = 16, 64
SHARED = 3  # Full prompt pages retained during preemption.


def _replay(mx: Any, seed: int) -> None:
    rng = np.random.default_rng(seed)
    prompt = int(rng.integers(57, 61))
    length = prompt + int(rng.integers(1, 4))
    neighbor = (511, 512, 513)[seed % 3]
    width = (neighbor + BLOCK - 1) // BLOCK
    dtype = mx.float16 if seed % 2 else mx.bfloat16

    def sample(*shape: int) -> Any:
        return mx.array(rng.standard_normal(shape, dtype=np.float32), dtype=dtype)

    # One extra page holds the rebuilt suffix. K and V share an allocation.
    pool = mx.full((width + 1, BLOCK, 2, 1, DIM), float("nan"), dtype=dtype)
    history = sample(length, 2, 1, DIM)
    start = SHARED * BLOCK
    queries = sample(length - start, 2, DIM)

    def decode(q: Any, tables: Any, lengths: Any, limit: int) -> np.ndarray:
        output = fixed_paged_decode(
            q,
            pool[:, :, 0],
            pool[:, :, 1],
            tables,
            lengths,
            max_context_len=limit,
            scale=DIM**-0.5,
        )
        assert mx.all(mx.isfinite(output)).item(), seed
        return np.asarray(output_bits(mx, output))

    def solo(table: list[int]) -> np.ndarray:
        # Independent single-token query layout for every position in the suffix.
        tables = mx.array([table] * len(queries))
        return decode(queries, tables, mx.arange(start + 1, length + 1), length)

    prefix = list(range(SHARED))
    pool[:SHARED] = history[:start].reshape(SHARED, BLOCK, 2, 1, DIM)
    pool[SHARED, : length - start] = history[start:]
    cold = solo([*prefix, SHARED])

    # The neighbor takes the old suffix page. Replay two prompt chunks and the
    # generated tokens into a different page without rewriting the prefix.
    pool[SHARED:width] = sample(width - SHARED, BLOCK, 2, 1, DIM)
    split = int(rng.integers(start + 1, prompt))
    for lo, hi in ((start, split), (split, prompt), (prompt, length)):
        pool[width, lo - start : hi - start] = history[lo:hi]
    # The other request shares the prefix but has a different visible length.
    target = [*prefix, width] + [-1] * (width - SHARED - 1)
    slot = (seed // 2) % 2
    rows = [(queries, target, length)]
    rows.insert(1 - slot, (sample(1, 2, DIM), list(range(width)), neighbor))
    q = mx.concatenate([row[0] for row in rows])
    tables = mx.array([row[1] for row in rows])
    offsets = [0, len(rows[0][0]), len(q)]
    packed = causal_rows(tables, len(q), offsets, [row[2] for row in rows])
    resumed = decode(q, *packed, neighbor)[offsets[slot] : offsets[slot + 1]]
    np.testing.assert_array_equal(resumed, cold, err_msg=f"resume seed={seed}")

    # Evict even the shared pages. All former target locations stay poisoned.
    pool[:] = float("nan")
    restored = rng.choice(range(SHARED + 1, width), SHARED + 1, replace=False).tolist()
    for index, page in enumerate(restored):
        chunk = history[index * BLOCK : (index + 1) * BLOCK]
        pool[page, : len(chunk)] = chunk
    np.testing.assert_array_equal(solo(restored), cold, err_msg=f"restore seed={seed}")


@pytest.mark.metal
def test_cache_pages() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    first = int(os.environ.get("MBI_CACHE_SEED", "0"))
    # Twelve consecutive seeds cover both positions and dtypes at all three lengths.
    count = int(os.environ.get("MBI_CACHE_SCENARIOS", "12"))
    assert first >= 0 and count > 0
    path = os.environ.get("MBI_CACHE_FAILURE")
    for seed in tracked_seeds(range(first, first + count), Path(path) if path else None):
        _replay(mx, seed)
