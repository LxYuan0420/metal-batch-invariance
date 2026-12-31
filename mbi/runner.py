"""Run a prompt at several batch sizes and slots."""

from __future__ import annotations

import time
from array import array
from collections.abc import Sequence
from dataclasses import replace
from itertools import chain
from pathlib import Path

from mbi.backends.base import (
    Backend,
    PreparesSweep,
    ReportsEngine,
    ReportsFake,
    ReportsHttp,
    ReportsInvariant,
)
from mbi.backends.vllm_metal import VllmMetalBackend
from mbi.batch import (
    assemble_batch,
    check_prompt_count,
    slots_for,
    validate_batch_sizes,
    validate_limit,
)
from mbi.manifest import RunManifest, collect_manifest
from mbi.prompts import PromptCorpus
from mbi.store import write_run
from mbi.types import (
    Generation,
    HttpCompletion,
    ObservedCompletion,
    Prompt,
    RepeatControl,
    Sampling,
)


def sweep(
    backend: Backend,
    prompts: Sequence[Prompt],
    *,
    batch_sizes: Sequence[int],
    slot_spec: str,
    sampling: Sampling,
    limit: int | None = None,
    repeat_control: int = 0,
    bucket_length: int | None = None,
) -> tuple[Generation, ...]:
    if repeat_control < 0:
        raise ValueError("repeat_control must be nonnegative")
    validate_limit(limit)
    batch_sizes = validate_batch_sizes(batch_sizes)
    largest = max(batch_sizes)
    check_prompt_count(prompts, largest)
    placements = [(size, slots_for(slot_spec, size)) for size in batch_sizes]
    targets = tuple(prompts if limit is None else prompts[:limit])
    if isinstance(backend, PreparesSweep):
        backend.prepare(largest, sampling)
    records: list[Generation] = []
    for batch_size, slots in placements:
        for prompt in targets:
            for slot in slots:
                batch = assemble_batch(prompts, prompt.index, batch_size, slot)
                inputs = list(batch)
                started = time.perf_counter()
                completions = _generate(backend, inputs, sampling)
                latency = time.perf_counter() - started
                control = None
                if repeat_control:
                    original = _batch_key(completions)
                    matches = sum(
                        _batch_key(_generate(backend, inputs, sampling)) == original
                        for _ in range(repeat_control)
                    )
                    control = RepeatControl(matches, repeat_control)
                chosen = completions[slot]
                records.append(
                    Generation(
                        prompt_id=prompt.prompt_id,
                        prompt_index=prompt.index,
                        slot=slot,
                        batch_size=batch_size,
                        completion=chosen,
                        latency_s=latency,
                        output_tokens=chosen.output_count,
                        prompt_tokens=bucket_length,
                        repeat_control=control,
                    )
                )
    return tuple(records)


def _generate(
    backend: Backend, prompts: list[str], sampling: Sampling
) -> tuple[ObservedCompletion, ...]:
    rows = backend.generate(prompts, sampling=sampling)
    if len(rows) != len(prompts):
        raise RuntimeError(f"{backend.name} returned {len(rows)} rows for {len(prompts)} prompts")
    return rows


def _batch_key(
    rows: tuple[ObservedCompletion, ...],
) -> tuple[tuple[ObservedCompletion, bytes], ...]:
    # Completion equality checks row order, text, IDs and top-k groupings. Native
    # double bytes also distinguish signed zero in the normalized Python logprobs.
    return tuple(
        (
            row,
            array(
                "d",
                chain(
                    (lp for lp in row.chosen_logprobs if lp is not None),
                    (t.logprob for step in row.top_logprobs for t in step),
                    (lp for step in row.top_piece_logprobs for _, lp in step)
                    if isinstance(row, HttpCompletion)
                    else (),
                ),
            ).tobytes(),
        )
        for row in rows
    )


def run_to_path(
    backend: Backend,
    *,
    prompts_path: Path | PromptCorpus,
    out: Path,
    model: str | None,
    quantization: str | None,
    batch_sizes: Sequence[int],
    slot_spec: str,
    sampling: Sampling,
    limit: int | None,
    created_at: str | None = None,
    repeat_control: int = 0,
    bucket_length: int | None = None,
) -> tuple[RunManifest, tuple[Generation, ...]]:
    """Run from a path or reuse a corpus verified before opening the backend."""
    corpus = (
        prompts_path if isinstance(prompts_path, PromptCorpus) else PromptCorpus.read(prompts_path)
    )
    prompts = corpus.rows
    records = sweep(
        backend,
        prompts,
        batch_sizes=batch_sizes,
        slot_spec=slot_spec,
        sampling=sampling,
        limit=limit,
        repeat_control=repeat_control,
        bucket_length=bucket_length,
    )
    counted = len(prompts if limit is None else prompts[:limit])
    manifest = collect_manifest(
        backend=backend.name,
        model=model,
        quantization=quantization,
        batch_sizes=tuple(batch_sizes),
        slots=slot_spec,
        limit=limit,
        sampling=sampling,
        prompt_count=counted,
        prompts_sha256=corpus.sha256,
        created_at=created_at,
        repeat_control=repeat_control,
    )
    manifest = with_backend_settings(manifest, backend, records)
    if isinstance(backend, VllmMetalBackend):
        manifest = replace(manifest, env=backend.limits.manifest_env(manifest.env))
    write_run(out, manifest, records)
    return manifest, records


def with_backend_settings(
    manifest: RunManifest, backend: Backend, records: Sequence[Generation]
) -> RunManifest:
    """Record resolved generation settings after the backend has run."""
    return replace(
        manifest,
        invariant=backend.invariant_manifest()
        if isinstance(backend, ReportsInvariant)
        else manifest.invariant,
        engine=backend.engine_manifest(records, manifest.sampling)
        if isinstance(backend, ReportsEngine)
        else None,
        fake=backend.fake_manifest() if isinstance(backend, ReportsFake) else None,
        http=backend.http_manifest() if isinstance(backend, ReportsHttp) else None,
    )
