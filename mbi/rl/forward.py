"""Score a known token sequence using MLX-LM's solo decode shapes in one forward."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from importlib import import_module
from typing import Any

from mbi.backends.mlx_lm import PREFILL_STEP_SIZE
from mbi.backends.mlx_unpad import SoloQMM, attention_override
from mbi.invariant.ops import ProjectionPlan


def _project(
    solo: Callable[..., Any], concatenate: Callable[..., Any], prefix: int, layer: Any, x: Any
) -> Any:
    """Keep prefill intact and submit each decode position as a one-row matrix."""
    steps = x.shape[1] - prefix
    positions = x[:, prefix:].reshape(steps, 1, -1)
    decode = solo(layer, positions).reshape(1, steps, -1)
    if not prefix:
        return decode
    return concatenate([solo(layer, x[:, :prefix]), decode], axis=1)


def _attention(
    mx: Any,
    native: Callable[..., Any],
    prefix: int,
    causal: Any,
    q: Any,
    k: Any,
    v: Any,
    scale: float,
) -> Any:
    """Batch single-query positions while hiding every key beyond each position."""
    steps = q.shape[2] - prefix
    decode = native(
        q[:, :, prefix:].transpose(2, 1, 0, 3),
        mx.broadcast_to(k, (steps, *k.shape[1:])),
        mx.broadcast_to(v, (steps, *v.shape[1:])),
        cache=None,
        scale=scale,
        mask=causal[:, :, prefix:].transpose(2, 1, 0, 3),
    ).transpose(2, 1, 0, 3)
    if not prefix:
        return decode
    prefill = native(
        q[:, :, :prefix],
        k[:, :, :prefix],
        v[:, :, :prefix],
        cache=None,
        scale=scale,
        mask=causal[:, :, :prefix, :prefix],
    )
    return mx.concatenate([prefill, decode], axis=2)


def teacher_scores(
    model: Any,
    plan: ProjectionPlan,
    prompt: list[int],
    emitted: list[int],
    *,
    projection: bool = True,
    attention: bool = True,
) -> Any:
    """Return [emitted tokens, vocabulary] logprobs without a cache or token loop over the model.

    This experiment covers one quantized Qwen2 request with one prefill chunk.
    BatchGenerator holds the last prompt token back for the first decode step.
    """
    if plan.attention_module != "mlx_lm.models.qwen2" or plan.available != ("qmm",):
        raise ValueError("teacher replay requires an affine quantized Qwen2 model")
    prefix = len(prompt) - 1
    if not prompt or not emitted:
        raise ValueError("teacher replay requires prompt and emitted tokens")
    if prefix > PREFILL_STEP_SIZE:
        raise ValueError("teacher replay requires one prefill chunk")
    if not projection:
        plan.select(("qmm",))
    mx = import_module("mlx.core")
    project = partial(_project, SoloQMM(), mx.concatenate, prefix) if projection else None

    calls = 0
    if attention:
        # BatchKVCache supplies a boolean mask even with no padding.
        causal = import_module("mlx_lm.models.base").create_causal_mask(
            prefix + len(emitted), left_padding=mx.array([0])
        )

    def attend(
        native: Callable[..., Any], q: Any, k: Any, v: Any, *, cache: Any, scale: float, mask: Any
    ) -> Any:
        nonlocal calls
        calls += 1
        return _attention(mx, native, prefix, causal, q, k, v, scale)

    with (
        plan.use(("qmm",), qmm_override=project) if projection else nullcontext(),
        attention_override(plan.attention_module, attend) if attention else nullcontext(),
    ):
        logits = model(mx.array([prompt + emitted[:-1]]))[0, prefix:]
        plan.check_generation()
        if attention and calls != model.args.num_hidden_layers:
            raise RuntimeError("teacher replay did not observe attention in every layer")
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)
