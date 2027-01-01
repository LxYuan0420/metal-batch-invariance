"""Wrap transformer blocks and keep the last real token's vector.

The wrapper is restored even when the forward raises. A tuple output uses the
first element that looks like a hidden state. This is the mechanism the
mlx-lm bisect uses; the tests drive it with ordinary Python objects.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from typing import Any, TypeVar, cast

_Observed = TypeVar("_Observed")


def trace_layers(
    layers: Sequence[Any],
    forward: Callable[[], object],
    *,
    batch_index: int = 0,
    position: int = -1,
) -> tuple[tuple[float, ...], ...]:
    """Record each layer's output.

    `__call__` is looked up on the class, so the wrapper is installed there
    and filters by instance identity. Every class is restored afterwards.
    """
    return observe_layer_outputs(
        layers, forward, lambda out: hidden_vector(out, batch_index=batch_index, position=position)
    )


def observe_layer_outputs(
    layers: Sequence[Any], forward: Callable[[], object], select: Callable[[Any], _Observed]
) -> tuple[_Observed, ...]:
    """Select from each block's real return value while preserving its call and bindings."""
    return observe_layer_calls(layers, forward, lambda _args, out: select(out))


def observe_layer_calls(
    layers: Sequence[Any],
    forward: Callable[[], object],
    select: Callable[[tuple[Any, ...], Any], _Observed],
) -> tuple[_Observed, ...]:
    """Observe inputs and outputs without replacing the modules a worker inspects."""
    targets = {id(layer) for layer in layers}
    captured: dict[int, _Observed] = {}
    originals = {type(layer): type(layer).__call__ for layer in layers}
    with ExitStack() as stack:
        for cls, original in originals.items():
            local = "__call__" in vars(cls)
            cls.__call__ = _recording(original, targets, captured, select)
            if local:
                stack.callback(setattr, cls, "__call__", original)
            else:
                stack.callback(delattr, cls, "__call__")
        forward()
    if len(captured) != len(targets):
        raise RuntimeError("model forward skipped a requested transformer block")
    return tuple(captured[id(layer)] for layer in layers)


def pad_tokens(rows: Sequence[Sequence[int]]) -> tuple[list[list[int]], tuple[int, ...]]:
    if not rows or any(len(row) == 0 for row in rows):
        raise ValueError("no token rows")
    width = max(len(row) for row in rows)
    padded = [list(row) + [0] * (width - len(row)) for row in rows]
    return padded, tuple(len(row) for row in rows)


def capture_mlx_prefill(
    model: object,
    token_rows: Sequence[Sequence[int]],
    *,
    slot: int,
) -> tuple[tuple[float, ...], ...]:
    """One prefill. The measured row is `slot`; its last real token is kept.

    Requires MLX. Not executed in the Ubuntu tests.
    """
    if not callable(model):
        raise TypeError("model is not callable")
    if not 0 <= slot < len(token_rows):
        raise ValueError("slot is outside the token rows")
    mx = importlib.import_module("mlx.core")
    padded, lengths = pad_tokens(token_rows)
    _path, layers = find_layers(model)

    def forward() -> object:
        return model(mx.array(padded))

    return trace_layers(
        layers,
        forward,
        batch_index=slot,
        position=lengths[slot] - 1,
    )


def find_layers(model: object) -> tuple[str, list[object]]:
    for path in ("layers", "model.layers", "model.model.layers", "transformer.h"):
        found = _walk(model, path)
        if isinstance(found, list | tuple) and found:
            return path, list(found)
    raise LookupError("model has no transformer layers")


def hidden_vector(
    value: object,
    *,
    batch_index: int = 0,
    position: int = -1,
) -> tuple[float, ...]:
    if isinstance(value, tuple) and value:
        return hidden_vector(value[0], batch_index=batch_index, position=position)
    if isinstance(value, list) and value and _is_number(value[0]):
        return tuple(float(item) for item in value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        if value[0] and isinstance(value[0][0], list):
            row = value[batch_index][position]
            return tuple(float(item) for item in row)
        return tuple(float(item) for item in value[position])
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        # A real prefill has shape [batch, sequence, hidden]. Transfer only the probe vector.
        if getattr(value, "ndim", None) == 3:
            return tuple(cast(Any, value)[batch_index, position].tolist())
        return hidden_vector(tolist(), batch_index=batch_index, position=position)
    raise TypeError("layer output has no hidden vector")


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _recording(
    original: Callable[..., object],
    targets: set[int],
    captured: dict[int, _Observed],
    select: Callable[[tuple[Any, ...], Any], _Observed],
) -> Callable[..., object]:
    def wrapped(self: object, *args: object, **kwargs: object) -> object:
        out = original(self, *args, **kwargs)
        if id(self) in targets:
            captured[id(self)] = select(args, out)
        return out

    return wrapped


def _walk(model: object, path: str) -> object:
    current = model
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current
