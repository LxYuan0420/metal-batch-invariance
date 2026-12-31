"""Expand a declarative sweep into distinct model, quantization and batch shapes."""

from __future__ import annotations

import hashlib
import importlib
import json
import tomllib
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from mbi.backends.base import ReportsInvariant
from mbi.backends.open import open_backend, resolve_checkpoint
from mbi.backends.vllm_metal import DEFAULT_MAX_NUM_SEQS
from mbi.batch import complete_placements, slots_for
from mbi.manifest import RunManifest, collect_manifest
from mbi.prompts import build_bucket_prompts, dumps_prompts
from mbi.runner import sweep, with_backend_settings
from mbi.store import read_run, write_run
from mbi.types import Generation, Sampling

_T = TypeVar("_T")
_CACHE_AXES = {"prefix_caching", "kv_cache_dtype"}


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
    max_num_seqs: int | None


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

    @property
    def max_num_seqs(self) -> int | None:
        return (
            max(DEFAULT_MAX_NUM_SEQS, max(self.batch_sizes))
            if self.backend == "vllm-metal"
            else None
        )

    def cells(self) -> Iterator[Cell]:
        """Expand the axes once per physical slot. At batch one every slot resolves to zero."""
        for model in self.models:
            for quant, source in zip(self.quantizations, model.checkpoints, strict=True):
                checkpoint = resolve_checkpoint(self.backend, source)
                for length in self.length_buckets:
                    for size in self.batch_sizes:
                        for slot in slots_for(",".join(self.slots), size):
                            yield Cell(
                                model.name, quant, checkpoint, length, size, slot, self.max_num_seqs
                            )


def _axis(table: dict[str, object], key: str, kind: type[_T]) -> tuple[_T, ...]:
    values = table.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"{key} must be a nonempty array")
    if any(type(v) is not kind or (kind is not bool and not v) for v in values):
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
    return _matrix(_read_table(path))


def _read_table(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def run_config(path: Path, out: Path) -> str:
    """Keep paired cache trials separate from resumable, uncached batch cells."""
    table = _read_table(path)
    if _CACHE_AXES.intersection(table):
        from mbi.cache_sweep import run_cache_sweep

        if table.keys() != _CACHE_AXES | {"backend", "model", "revision"}:
            raise ValueError(
                "cache sweeps require only backend, model, revision, "
                "prefix_caching and kv_cache_dtype"
            )
        if table["backend"] != "vllm-metal":
            raise ValueError("cache sweeps require backend vllm-metal")
        return run_cache_sweep(
            out,
            table["model"],
            table["revision"],
            _axis(table, "prefix_caching", bool),
            _axis(table, "kv_cache_dtype", str),
        )
    measured, reused = execute(_matrix(table), out)
    return f"{measured} cells measured, {reused} reused in {out}"


def _matrix(table: dict[str, object]) -> SweepSpec:
    if _CACHE_AXES.intersection(table):
        raise ValueError("cache sweeps use run_config instead of a batch matrix")
    backend = table.get("backend")
    if not isinstance(backend, str) or backend not in ("fake", "mlx-lm", "vllm-metal"):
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
        if size > 1 and any(s.isdecimal() and int(s) >= size for s in slots):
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


def manifest_hash(cell: Cell, manifest: RunManifest) -> str:
    """Fingerprint the cell, inputs and runtime; time and engine observations vary per run."""
    # A reader can normalize a schema version or add optional observation fields.
    # Only measurement inputs and the runtime identify previously measured cells.
    fields = (
        "mbi_version",
        "backend",
        "model",
        "quantization",
        "batch_sizes",
        "slots",
        "limit",
        "sampling",
        "prompt_seed",
        "prompt_count",
        "prompts_sha256",
        "python",
        "platform",
        "system",
        "machine",
        "chip",
        "packages",
        "env",
    )
    recorded = asdict(manifest)
    inputs = {key: recorded[key] for key in fields}
    if manifest.target_id is not None:
        inputs["target_id"] = manifest.target_id
    if manifest.invariant.enabled:
        inputs["invariant"] = recorded["invariant"]
    encoded = json.dumps([asdict(cell), inputs], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def complete_cell(manifest: RunManifest, rows: tuple[Generation, ...], cell: Cell) -> bool:
    """Require one reference and one candidate per prompt (only a reference at B=1)."""
    shapes = {(1, 0), (cell.batch_size, cell.slot)}
    return manifest.target_id is None and complete_placements(rows, manifest.prompt_count, shapes)


def _can_resume(path: Path, cell: Cell, digest: str) -> bool:
    if not path.is_file():
        return False
    try:
        manifest, rows = read_run(path)
    except (ValueError, KeyError, TypeError):
        # A truncated run can be repaired from its inputs.
        return False
    if manifest.backend == "vllm-metal":
        plugin = manifest.package("vllm-metal")
        if plugin is None or plugin.label() is None:
            # Different source exports can have the same unknown revision.
            return False
    return manifest_hash(cell, manifest) == digest and complete_cell(manifest, rows, cell)


def execute(spec: SweepSpec, out: Path) -> tuple[int, int]:
    """Publish complete JSONLs atomically. Return the numbers measured and reused."""
    out.mkdir(parents=True, exist_ok=True)
    prompt_dir = out / "prompts"
    prompt_dir.mkdir(exist_ok=True)
    sampling = Sampling(max_tokens=spec.max_tokens)
    index = []
    measured = 0
    runtime: RunManifest | None = None
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        variants = groupby(spec.cells(), key=attrgetter("model", "quantization", "checkpoint"))
        for (_, quant, checkpoint), variant_cells in variants:
            model = None if spec.backend == "fake" else checkpoint
            with closing(
                open_backend(
                    spec.backend, model=model, diverge_at=None, max_num_seqs=spec.max_num_seqs
                )
            ) as backend:
                tokenizer = (
                    importlib.import_module("transformers").AutoTokenizer.from_pretrained(model)
                    if model is not None
                    else None
                )
                for length, cells in groupby(variant_cells, key=attrgetter("length")):
                    prompts = build_bucket_prompts(length, spec.prompt_count, tokenizer=tokenizer)
                    data = dumps_prompts(prompts).encode()
                    prompt_hash = hashlib.sha256(data).hexdigest()
                    prompt_file = prompt_dir / f"{prompt_hash}.jsonl"
                    (stage / "prompts").write_bytes(data)
                    (stage / "prompts").replace(prompt_file)
                    if runtime is None:
                        # Engine startup can set env vars and expose package commit metadata.
                        # Use the same pre-generation runtime for every cell in this invocation.
                        runtime = collect_manifest(
                            backend=spec.backend,
                            model=model,
                            quantization=quant,
                            batch_sizes=(1,),
                            slots="0",
                            limit=None,
                            sampling=sampling,
                            prompt_count=len(prompts),
                            prompts_sha256=prompt_hash,
                        )
                    # Worker replacements are resolved per checkpoint. Include them in the
                    # resume key before checking the first cell, preserving the startup snapshot.
                    if runtime.invariant.enabled and isinstance(backend, ReportsInvariant):
                        runtime = replace(runtime, invariant=backend.invariant_manifest())
                    for cell in cells:
                        sizes = (1,) if cell.batch_size == 1 else (1, cell.batch_size)
                        manifest = replace(
                            runtime,
                            model=model,
                            quantization=quant,
                            prompts_sha256=prompt_hash,
                            batch_sizes=sizes,
                            slots=str(cell.slot),
                        )
                        digest = manifest_hash(cell, manifest)
                        target = out / f"{digest}.jsonl"
                        index.append({"cell": asdict(cell), "manifest_hash": digest})
                        if _can_resume(target, cell, digest):
                            continue
                        rows = sweep(
                            backend,
                            prompts,
                            batch_sizes=sizes,
                            slot_spec=manifest.slots,
                            sampling=sampling,
                            bucket_length=length,
                        )
                        manifest = with_backend_settings(manifest, backend, rows)
                        write_run(stage / "cell", manifest, rows)
                        (stage / "cell").replace(target)
                        measured += 1
        (stage / "index").write_text(
            json.dumps({"cells": index}, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "index").replace(out / "index.json")
    return measured, len(index) - measured
