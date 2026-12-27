"""Greedy sampling of vocabulary rows on MLX. The default install can import this module."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any

__all__ = ["GreedySample", "greedy_sample", "supports"]

_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32"})


def supports(shape: tuple[int, ...], dtype: str, quant: str | None = None) -> bool:
    """Accept decoded floating-point logits of shape (batch, vocabulary)."""
    return len(shape) == 2 and min(shape) > 0 and dtype in _FLOAT_DTYPES and quant is None


@dataclass(frozen=True)
class GreedySample:
    """One token per row and fp32 logits shifted so each winning logit is zero."""

    token_ids: Any
    centered_logits: Any

    @cached_property
    def chosen_logprobs(self) -> Any:
        """Return the fp32 log-softmax at the winning token, with shape (batch,)."""
        mx = importlib.import_module("mlx.core")
        normalizer = mx.logsumexp(self.centered_logits, axis=-1)
        return mx.zeros_like(normalizer) - normalizer


def greedy_sample(logits: Any) -> GreedySample:
    """Choose the lowest ID at the maximum of each raw fp32 vocabulary row.

    Each row must have a finite maximum. Masked alternatives may be negative infinity.
    Centering before the reduction preserves logprobs even with a large common offset.
    """
    mx = importlib.import_module("mlx.core")
    if not supports(logits.shape, str(logits.dtype).removeprefix("mlx.core.")):
        raise ValueError(
            "sampling requires a nonempty (batch, vocabulary) fp16, bf16 or fp32 array"
        )
    rows = logits.astype(mx.float32)
    winners = mx.argmax(rows, axis=-1)
    maxima = mx.take_along_axis(rows, winners[:, None], axis=-1)
    return GreedySample(winners, rows - maxima)
