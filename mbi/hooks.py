"""Wrap transformer blocks and keep the last real token's vector.

The wrapper is restored even when the forward raises. A tuple output uses the
first element that looks like a hidden state. This is the mechanism the
mlx-lm bisect uses; the tests drive it with ordinary Python objects.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def trace_layers(
    layers: Sequence[Any],
    forward: Callable[[], object],
) -> tuple[tuple[float, ...], ...]:
    """Record each layer's output.

    `__call__` is looked up on the class, so the wrapper is installed there
    and filters by instance identity. Every class is restored afterwards.
    """
    targets = {id(layer) for layer in layers}
    captured: dict[int, tuple[float, ...]] = {}
    originals: dict[type[Any], Callable[..., object]] = {}
    for layer in layers:
        cls = type(layer)
        if cls in originals:
            continue
        original = cls.__call__
        originals[cls] = original
        cls.__call__ = _recording(original, targets, captured)
    try:
        forward()
    finally:
        for cls, original in originals.items():
            cls.__call__ = original
    return tuple(captured[id(layer)] for layer in layers)


def find_layers(model: object) -> tuple[str, list[object]]:
    for path in ("layers", "model.layers", "model.model.layers", "transformer.h"):
        found = _walk(model, path)
        if isinstance(found, list | tuple) and found:
            return path, list(found)
    raise LookupError("model has no transformer layers")


def hidden_vector(value: object) -> tuple[float, ...]:
    if isinstance(value, tuple) and value:
        return hidden_vector(value[0])
    if isinstance(value, list) and value and isinstance(value[0], list | float | int):
        if isinstance(value[0], list):
            row = value[-1]
            return tuple(float(item) for item in row)
        return tuple(float(item) for item in value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return hidden_vector(tolist())
    raise TypeError("layer output has no hidden vector")


def _recording(
    original: Callable[..., object],
    targets: set[int],
    captured: dict[int, tuple[float, ...]],
) -> Callable[..., object]:
    def wrapped(self: object, *args: object, **kwargs: object) -> object:
        out = original(self, *args, **kwargs)
        if id(self) in targets:
            captured[id(self)] = hidden_vector(out)
        return out

    return wrapped


def _walk(model: object, path: str) -> object:
    current = model
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current
