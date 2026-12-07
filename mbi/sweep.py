"""Expand a declarative sweep into distinct model, quantization and batch shapes."""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from mbi.batch import slots_for

_T = TypeVar("_T")


@dataclass(frozen=True)
class SweepModel:
    name: str
    checkpoints: tuple[str, ...]  # One model ID or path per quantization, in axis order.


@dataclass(frozen=True)
class Cell:
    model: str
    quantization: str
    checkpoint: str
    length: int
    batch_size: int
    slot: int


@dataclass(frozen=True)
class SweepSpec:
    backend: str
    models: tuple[SweepModel, ...]
    quantizations: tuple[str, ...]
    batch_sizes: tuple[int, ...]
    slots: tuple[str, ...]
    length_buckets: tuple[int, ...]
    max_tokens: int
    prompt_count: int

    def cells(self) -> Iterator[Cell]:
        """Expand the axes once per physical slot. At batch one every slot resolves to zero."""
        for model in self.models:
            for quant, checkpoint in zip(self.quantizations, model.checkpoints, strict=True):
                for length in self.length_buckets:
                    for size in self.batch_sizes:
                        for slot in slots_for(",".join(self.slots), size):
                            yield Cell(model.name, quant, checkpoint, length, size, slot)


def _axis(table: dict[str, object], key: str, kind: type[_T]) -> tuple[_T, ...]:
    values = table.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"{key} must be a nonempty array")
    if any(type(v) is not kind or not v for v in values):
        raise ValueError(f"{key} expects nonempty {kind.__name__} values")
    if len(set(values)) != len(values):
        raise ValueError(f"{key} contains duplicates")
    return tuple(values)


def _positive(value: object, key: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def load_spec(path: Path) -> SweepSpec:
    """Load a TOML specification and validate every axis before opening a backend."""
    with path.open("rb") as handle:
        table = tomllib.load(handle)
    backend = table.get("backend")
    if backend not in ("fake", "mlx-lm", "vllm-metal"):
        raise ValueError("backend must be fake, mlx-lm or vllm-metal")
    quantizations = _axis(table, "quantizations", str)
    sizes = _axis(table, "batch_sizes", int)
    lengths = _axis(table, "length_buckets", int)
    if min(*sizes, *lengths) < 1:
        raise ValueError("batch_sizes and length_buckets must be positive")
    slots = _axis(table, "slots", str)
    if any(s not in ("mid", "last") and not (s.isascii() and s.isdecimal()) for s in slots):
        raise ValueError("slots must contain numeric positions, mid or last")
    for size in sizes:
        if any(s.isdecimal() and int(s) >= size for s in slots):
            raise ValueError(f"numeric slot out of range for batch size {size}")
    models_table = table.get("models")
    if not isinstance(models_table, dict) or not models_table:
        raise ValueError("models must be a nonempty table of checkpoints")
    models = []
    for name, variants in models_table.items():
        if not isinstance(variants, dict) or set(variants) != set(quantizations):
            raise ValueError(f"model {name} needs one checkpoint per quantization")
        checkpoints = tuple(variants[q] for q in quantizations)
        if not name or any(not isinstance(c, str) or not c.strip() for c in checkpoints):
            raise ValueError("model names and checkpoints must be nonempty strings")
        models.append(SweepModel(name, checkpoints))
    count = _positive(table.get("prompt_count"), "prompt_count")
    if count < 2 and max(sizes) > 1:
        raise ValueError("batched sweeps need at least two prompts")
    return SweepSpec(
        backend,
        tuple(models),
        quantizations,
        sizes,
        slots,
        lengths,
        _positive(table.get("max_tokens"), "max_tokens"),
        count,
    )
