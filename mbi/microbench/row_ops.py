"""Measure sampled row equality for five stock MLX operators on Metal."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict
from itertools import product
from typing import Any, TypedDict

from mbi import invariant
from mbi.batch import slots_for
from mbi.metal_probe import metal_status
from mbi.microbench.runtime import collect_runtime

_BATCH_SIZES = (1, 2, 3, 4, 8, 16, 31, 32, 33, 64, 128, 1024, 4096)
_WIDTHS = (896, 2048, 4096, 8192)
_DTYPES = ("float16", "bfloat16")
_INPUT_SEED = 183
_WEIGHT_SEED = 184
_TOKEN_SEED = 185
_VOCAB_SIZE = 32_000
_RMS_EPS = 1e-5


class RopeSettings(TypedDict):
    head_dim: int
    offset: int
    base: float
    scale: float
    traditional: bool


_ROPE: RopeSettings = {
    "head_dim": 64,
    "offset": 37,
    "base": 10000.0,
    "scale": 1.0,
    "traditional": False,
}


class RowOpsMeasurement(TypedDict):
    m: int
    slots: list[int]
    mismatches: list[int]


class RowOpsSeries(TypedDict):
    op: str
    hidden_size: int
    dtype: str
    output_width: int
    first_tested_mismatch_M: int | None
    measurements: list[RowOpsMeasurement]


class RowOpsStudy(TypedDict):
    runtime: dict[str, object]
    numpy_version: str
    input_seed: int
    weight_seed: int
    token_seed: int
    reference_M: int
    vocab_size: int
    rms_norm_eps: float
    rope: RopeSettings
    series: list[RowOpsSeries]


def _operators(
    mx: Any, *, rms_weight: Any, embedding_weight: Any
) -> dict[str, Callable[[Any], Any]]:
    """Build the stock operators using one tied embedding and output projection table."""

    def rope(x: Any) -> Any:
        dim = _ROPE["head_dim"]
        heads = x.reshape(x.shape[0], x.shape[1] // dim, 1, dim)
        out = mx.fast.rope(
            heads,
            dim,
            traditional=_ROPE["traditional"],
            base=_ROPE["base"],
            scale=_ROPE["scale"],
            offset=_ROPE["offset"],
        )
        return out.reshape(x.shape)

    return {
        "rms_norm": lambda x: mx.fast.rms_norm(x, rms_weight, _RMS_EPS),
        "softmax": lambda x: mx.softmax(x, axis=-1),
        "rope": rope,
        "embedding": lambda tokens: embedding_weight[tokens],
        "lm_head": lambda x: x @ embedding_weight.T,
    }


def _measure_operator(
    mx: Any,
    inputs: Any,
    batch_sizes: Sequence[int],
    op: Callable[[Any], Any],
    *,
    name: str,
    hidden_size: int,
    dtype: str,
    output_width: int,
) -> RowOpsSeries:
    import numpy as np

    from mbi.microbench.mlx_eval import output_bits

    def selected_words(batch: Any, slots: Sequence[int]) -> np.ndarray:
        out = op(batch)
        if out.shape != (batch.shape[0], output_width) or out.dtype != getattr(mx, dtype):
            raise ValueError(f"{name} must return ({batch.shape[0]}, {output_width}) in {dtype}")
        # output_bits evaluates the complete shape before the row gather.
        return np.asarray(output_bits(mx, out)[list(slots)]).copy()

    solo: dict[int, np.ndarray] = {}
    measurements: list[RowOpsMeasurement] = []
    for m in batch_sizes:
        slots = slots_for("0,mid,last", m)
        for slot in slots:
            if slot not in solo:
                # Gather the same source row into its own zero-offset B=1 input.
                solo[slot] = selected_words(inputs[[slot]], (0,))[0]
        actual = selected_words(inputs[:m], slots)
        mismatches = [
            int(np.count_nonzero(row != solo[slot]))
            for slot, row in zip(slots, actual, strict=True)
        ]
        measurements.append({"m": m, "slots": list(slots), "mismatches": mismatches})
    return {
        "op": name,
        "hidden_size": hidden_size,
        "dtype": dtype,
        "output_width": output_width,
        "first_tested_mismatch_M": next(
            (r["m"] for r in measurements if any(r["mismatches"])), None
        ),
        "measurements": measurements,
    }


def _measure_shape(
    mx: Any, hidden: int, dtype: str, batch_sizes: Sequence[int], vocab: int, tokens: Any
) -> list[RowOpsSeries]:
    scalar = getattr(mx, dtype)
    norm_key, table_key = mx.random.split(mx.random.key(_WEIGHT_SEED))
    inputs = mx.random.normal(
        (max(batch_sizes), hidden), dtype=scalar, key=mx.random.key(_INPUT_SEED)
    )
    rms_weight = mx.random.uniform(0.5, 1.5, shape=(hidden,), dtype=scalar, key=norm_key)
    bound = 1 / math.sqrt(hidden)
    table = mx.random.uniform(-bound, bound, shape=(vocab, hidden), dtype=scalar, key=table_key)
    mx.eval(inputs, rms_weight, table)
    ops = _operators(mx, rms_weight=rms_weight, embedding_weight=table)
    return [
        _measure_operator(
            mx,
            tokens if name == "embedding" else inputs,
            batch_sizes,
            op,
            name=name,
            hidden_size=hidden,
            dtype=dtype,
            output_width=vocab if name == "lm_head" else hidden,
        )
        for name, op in ops.items()
    ]


def measure(*, quick: bool) -> RowOpsStudy:
    """Compare first, middle and last rows at each tested M against their solo executions."""
    _, patched = invariant.snapshot()
    if patched:
        raise RuntimeError(
            f"stock row operator study requires unpatched operators: {', '.join(patched)}"
        )
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"row operator study requires Metal: {reason}")
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        raise RuntimeError("row operator study requires NumPy") from error

    mx = importlib.import_module("mlx.core")
    sizes = (1, 3, 4) if quick else _BATCH_SIZES
    widths = (128,) if quick else _WIDTHS
    vocab = 256 if quick else _VOCAB_SIZE
    rng = np.random.default_rng(_TOKEN_SEED)
    token_ids = rng.choice(vocab, size=max(sizes), replace=False).astype(np.int32)
    series: list[RowOpsSeries] = []
    with mx.stream(mx.gpu):
        tokens = mx.array(token_ids)
        for width, dtype in product(widths, _DTYPES):
            series.extend(_measure_shape(mx, width, dtype, sizes, vocab, tokens))
    return {
        "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
        "numpy_version": np.__version__,
        "input_seed": _INPUT_SEED,
        "weight_seed": _WEIGHT_SEED,
        "token_seed": _TOKEN_SEED,
        "reference_M": 1,
        "vocab_size": vocab,
        "rms_norm_eps": _RMS_EPS,
        "rope": _ROPE.copy(),
        "series": series,
    }
