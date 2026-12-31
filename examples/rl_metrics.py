"""Compare full sampler and teacher-forced predictive distributions on emitted tokens."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ParityMetrics:
    """Chosen-token agreement and mean full-vocabulary KL in nats per emitted token."""

    tokens: int
    exact: int
    max_abs_gap: float
    mean_kl: float


def _log_probs(row: NDArray[np.float32]) -> NDArray[np.float64]:
    """Renormalize one rounded score vector without exponentiating large offsets."""
    if not np.isfinite(row).all():
        raise ValueError("expected finite scores across the full vocabulary")
    scores = row.astype(np.float64)
    scores -= np.max(scores)
    return scores - np.log(np.sum(np.exp(scores)))


def compare_scores(
    token_ids: Sequence[int], sampler: NDArray[np.float32], trainer: NDArray[np.float32]
) -> ParityMetrics:
    """Compare aligned [emitted tokens, vocabulary] logprobs widened exactly to float32."""
    tokens = len(token_ids)
    if not tokens or sampler.ndim != 2 or sampler.shape != trainer.shape or len(sampler) != tokens:
        raise ValueError("expected matching nonempty score matrices with one row per emitted token")
    if sampler.dtype != np.float32 or trainer.dtype != np.float32:
        raise ValueError("expected float32 scores for bitwise comparison")

    exact = 0
    max_gap = total_kl = 0.0
    for index, token in enumerate(token_ids):
        if not 0 <= token < sampler.shape[1]:
            raise ValueError("emitted token ID is outside the vocabulary")
        log_p = _log_probs(sampler[index, :])
        log_q = _log_probs(trainer[index, :])
        # Rounding can put a near-zero KL just below zero.
        total_kl += max(0.0, float(np.sum(np.exp(log_p) * (log_p - log_q))))
        left, right = sampler[index, token], trainer[index, token]
        exact += int(left.view(np.uint32) == right.view(np.uint32))
        max_gap = max(max_gap, abs(float(left) - float(right)))
    return ParityMetrics(tokens, exact, max_gap, total_kl / tokens)
