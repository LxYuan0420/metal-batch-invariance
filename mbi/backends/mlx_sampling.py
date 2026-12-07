"""Adapt invariant sampling to MLX-LM's public row processor and batched sampler hooks."""

from __future__ import annotations

import importlib
import sys
import threading
import weakref
from typing import TYPE_CHECKING, Any

from mbi import invariant
from mbi.invariant.sampling import greedy_sample, supports

if TYPE_CHECKING:
    from mbi.backends.mlx_lm import MlxLmBackend

OPERATION = "mlx_lm.greedy_sampling"
_lock = threading.Lock()
_open_backends = 0


def batch_options() -> dict[str, object]:
    """Use MLX-LM's default sampling hooks in stock mode."""
    return {}


def _invariant_options() -> dict[str, object]:
    # One closure per batch_generate invocation. Its row processors run in physical
    # batch order, followed by one shared sampler call for that decode step.
    winners: list[Any] = []

    def process(_tokens: Any, logits: Any) -> Any:
        sample = greedy_sample(logits)
        winners.append(sample.token_ids)
        # MLX-LM normalizes these fp32 rows and records the selected token's logprob.
        return sample.centered_logits

    def select(logprobs: Any) -> Any:
        if len(winners) != logprobs.shape[0]:
            raise RuntimeError("MLX-LM sampler and logits processor received different row counts")
        ids = importlib.import_module("mlx.core").concatenate(winners)
        winners.clear()
        return ids

    return {"logits_processors": [process], "sampler": select}


def bind(owner: MlxLmBackend) -> weakref.finalize:
    """Expose this operation while an MLX-LM backend is open, including during replay setup."""
    global _open_backends
    with _lock:
        if _open_backends == 0:
            invariant.register(
                OPERATION,
                sys.modules[__name__],
                "batch_options",
                _invariant_options,
                supports=supports,
            )
        _open_backends += 1
    return weakref.finalize(owner, _release)


def _release() -> None:
    global _open_backends
    with _lock:
        if _open_backends == 1:
            invariant.unregister(OPERATION)
        _open_backends -= 1
