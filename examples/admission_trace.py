"""Locate the first changed Qwen2 projection in one verified paged prefill."""

from __future__ import annotations

import hashlib
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from typing import Any, cast
from unittest.mock import patch

import numpy as np
from mbi.hooks import find_layers, observe_layer_calls


@dataclass(frozen=True)
class Observation:
    name: str
    before: str
    after: str


def first_change(reference: Sequence[Observation], current: Sequence[Observation]) -> str | None:
    """Distinguish an inherited input change from differing results on equal inputs."""
    if not reference or [op.name for op in reference] != [op.name for op in current]:
        raise ValueError("incomplete or misaligned worker trace")
    for left, right in zip(reference, current, strict=True):
        if left.before != right.before:
            return f"input of {left.name}"
        if left.after != right.after:
            return f"{left.name} output on identical input"
    return None


def _operations(model: Any) -> dict[str, Any]:
    """Follow Qwen2's projection order through the native paged SDPA wrapper."""
    _, layers = find_layers(model)
    operations = {}
    for i, layer in enumerate(cast(list[Any], layers)):
        if type(layer).__module__ != "mlx_lm.models.qwen2":
            raise ValueError("the admission trace requires Qwen2 with paged SDPA")
        attention = layer.self_attn._inner
        prefix = f"layer {i}"
        operations[f"{prefix} input norm"] = layer.input_layernorm
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            operations[f"{prefix} {name}"] = getattr(attention, name)
        operations[f"{prefix} post-attention norm"] = layer.post_attention_layernorm
        for name in ("gate_proj", "up_proj", "down_proj"):
            operations[f"{prefix} {name}"] = getattr(layer.mlp, name)
    return operations


def _digest(row: Any) -> str:
    data = hashlib.sha256(str((row.shape, row.dtype)).encode())
    data.update(np.asarray(row.view(import_module("mlx.core").uint8)).tobytes())
    return data.hexdigest()


def prefill_span(requests: Sequence[Any], target: str) -> tuple[slice, tuple[int, ...]]:
    """Count backwards past later prompt chunks, independently of the decode prefix."""
    trailing = 0
    for request in reversed(requests):
        size = len(request.token_ids)
        if request.req_id == target:
            if not size or request.prompt_len != size:
                raise ValueError("the admission trace requires one complete prefill")
            return slice(-trailing - size, -trailing or None), tuple(request.token_ids)
        trailing += size
    raise ValueError("target missing from worker prefill")


class PrefillTrace:
    """Retain only short fingerprints across replays. No activations go to disk."""

    def __init__(self, slot: int) -> None:
        self.slot = slot
        self.tokens: tuple[int, ...] = ()
        self.observations: tuple[Observation, ...] = ()

    @contextmanager
    def observe(self, runner: Any, target: str) -> Generator[None]:
        # Remove the runner hook when worker output exposes packed prefill spans.
        original = runner._start_paged_forward

        def forward(batch: Any, prefill_reqs: Any, decode_reqs: Any, scheduler_output: Any) -> None:
            span, self.tokens = prefill_span(prefill_reqs, target)
            ops = _operations(runner._forward_model)

            def submit() -> None:
                original(batch, prefill_reqs, decode_reqs, scheduler_output)

            def select(args: tuple[Any, ...], output: Any) -> tuple[Any, Any]:
                before, after = args[0], output
                if (
                    before.ndim != 3
                    or before.shape[0] != 1
                    or after.shape[:2] != before.shape[:2]
                    or before.shape[1] < -span.start
                ):
                    raise ValueError("traced operation does not cover the packed request")
                return before[0, span], after[0, span]

            pairs = observe_layer_calls(tuple(ops.values()), submit, select)
            # Wait only after the complete worker forward has submitted its graph.
            self.observations = tuple(
                Observation(name, _digest(before), _digest(after))
                for name, (before, after) in zip(ops, pairs, strict=True)
            )

        with patch.object(runner, "_start_paged_forward", forward):
            yield
        if not self.observations:
            raise RuntimeError("worker skipped the traced prefill")
