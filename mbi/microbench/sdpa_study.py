"""Measure batch-size bit equality for stock MLX SDPA on Metal."""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import asdict
from itertools import product
from typing import Any, Literal, TypedDict

from mbi import invariant
from mbi.metal_probe import metal_status
from mbi.microbench.runtime import collect_runtime

SdpaMode = Literal["decode", "prefill"]
SdpaMask = Literal["causal", "sliding"]
_MODES: tuple[SdpaMode, ...] = ("decode", "prefill")
_MASKS: tuple[SdpaMask, ...] = ("causal", "sliding")
_BATCH_SIZES = (1, 2, 4, 8, 16, 32)
_LENGTHS = (1, 16, 128, 512, 513, 2048)
_HEAD_DIMS = (64, 128)
_GQA_RATIOS = (1, 4, 8)
_DTYPE = "float16"
_KV_HEADS = 1
_WINDOW_SIZE = 128
_SEED = 181
_QUICK_BATCH_SIZES = (1, 2, 4)
_QUICK_LENGTHS = (1, 4, 8)
_QUICK_HEAD_DIMS = (64,)
_QUICK_GQA_RATIOS = (1, 4)
_QUICK_WINDOW_SIZE = 4


class SdpaCase(TypedDict):
    mode: SdpaMode
    mask: SdpaMask
    length: int
    head_dim: int
    gqa: int
    batch_size: int
    row_mismatches: list[int]
    words_per_row: int


class SdpaStudy(TypedDict):
    runtime: dict[str, object]
    dtype: str
    seed: int
    kv_heads: int
    window_size: int
    cases: list[SdpaCase]


def _attention_mask(
    mx: Any,
    *,
    mode: SdpaMode,
    mask: SdpaMask,
    length: int,
    window_size: int,
) -> Any:
    """Return the causal shortcut or an evaluated 4D broadcast boolean sliding mask."""
    if mask == "causal":
        return "causal"
    keys = mx.arange(length)
    queries = keys[-1:] if mode == "decode" else keys
    distance = queries[:, None] - keys[None, :]
    mask_array = ((distance >= 0) & (distance < window_size))[None, None, :, :]
    mx.eval(mask_array)
    return mask_array


def _sdpa(mx: Any, q: Any, k: Any, v: Any, *, mask: Any) -> Any:
    """Run stock MLX fast scaled dot-product attention with head-dim scaling."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def _measure_mode_mask(
    mx: Any,
    q: Any,
    k: Any,
    v: Any,
    *,
    mode: SdpaMode,
    mask: SdpaMask,
    batch_sizes: Sequence[int],
    window_size: int,
) -> list[SdpaCase]:
    import numpy as np

    from mbi.microbench.mlx_eval import output_bits

    _, heads, q_len, head_dim = q.shape
    length = k.shape[-2]
    gqa = heads // k.shape[1]
    words_per_row = q_len * heads * head_dim
    attn_mask = _attention_mask(mx, mode=mode, mask=mask, length=length, window_size=window_size)

    def run_bits(q_batch: Any, k_batch: Any, v_batch: Any) -> Any:
        out = _sdpa(mx, q_batch, k_batch, v_batch, mask=attn_mask)
        expected_shape = q_batch.shape
        if out.shape != expected_shape or out.dtype != mx.float16:
            raise ValueError(f"sdpa must return {expected_shape} in {_DTYPE}")
        # output_bits evaluates the whole batch before reading any row.
        return output_bits(mx, out)

    solo: list[np.ndarray] = []
    cases: list[SdpaCase] = []
    for batch_size in batch_sizes:
        while len(solo) < batch_size:
            row = len(solo)
            solo_bits = run_bits(q[[row]], k[[row]], v[[row]])
            solo.append(np.asarray(solo_bits[0]).copy())
        batch_bits = np.asarray(run_bits(q[:batch_size], k[:batch_size], v[:batch_size]))
        mismatches = [
            int(np.count_nonzero(batch_bits[row] != solo[row])) for row in range(batch_size)
        ]
        cases.append(
            {
                "mode": mode,
                "mask": mask,
                "length": length,
                "head_dim": head_dim,
                "gqa": gqa,
                "batch_size": batch_size,
                "row_mismatches": mismatches,
                "words_per_row": words_per_row,
            }
        )
    return cases


def _measure_shape(
    mx: Any,
    *,
    length: int,
    head_dim: int,
    gqa: int,
    batch_sizes: Sequence[int],
    window_size: int,
) -> list[SdpaCase]:
    max_batch = max(batch_sizes)
    q_key, k_key, v_key = mx.random.split(mx.random.key(_SEED), 3)
    q_prefill = mx.random.normal((max_batch, gqa, length, head_dim), dtype=mx.float16, key=q_key)
    k = mx.random.normal((max_batch, _KV_HEADS, length, head_dim), dtype=mx.float16, key=k_key)
    v = mx.random.normal((max_batch, _KV_HEADS, length, head_dim), dtype=mx.float16, key=v_key)
    q_decode = q_prefill[:, :, [length - 1], :]
    mx.eval(q_prefill, q_decode, k, v)
    cases: list[SdpaCase] = []
    for mode in _MODES:
        q_mode = q_decode if mode == "decode" else q_prefill
        for mask in _MASKS:
            cases.extend(
                _measure_mode_mask(
                    mx,
                    q_mode,
                    k,
                    v,
                    mode=mode,
                    mask=mask,
                    batch_sizes=batch_sizes,
                    window_size=window_size,
                )
            )
    return cases


def measure(*, quick: bool) -> SdpaStudy:
    """Compare every row of stock MLX SDPA at each B against its own B=1 output."""
    _, patched = invariant.snapshot()
    if patched:
        raise RuntimeError(f"stock SDPA study requires unpatched operators: {', '.join(patched)}")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"SDPA study requires Metal: {reason}")
    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        raise RuntimeError("SDPA study requires NumPy") from error
    mx = importlib.import_module("mlx.core")
    batch_sizes = _QUICK_BATCH_SIZES if quick else _BATCH_SIZES
    lengths = _QUICK_LENGTHS if quick else _LENGTHS
    head_dims = _QUICK_HEAD_DIMS if quick else _HEAD_DIMS
    gqa_ratios = _QUICK_GQA_RATIOS if quick else _GQA_RATIOS
    window_size = _QUICK_WINDOW_SIZE if quick else _WINDOW_SIZE
    cases: list[SdpaCase] = []
    with mx.stream(mx.gpu):
        for length, head_dim, gqa in product(lengths, head_dims, gqa_ratios):
            cases.extend(
                _measure_shape(
                    mx,
                    length=length,
                    head_dim=head_dim,
                    gqa=gqa,
                    batch_sizes=batch_sizes,
                    window_size=window_size,
                )
            )
    return {
        "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
        "dtype": _DTYPE,
        "seed": _SEED,
        "kv_heads": _KV_HEADS,
        "window_size": window_size,
        "cases": cases,
    }
