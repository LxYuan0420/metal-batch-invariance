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
from mbi.batch import assemble_batch, plan_batches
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
    target_id: str | None = None,
    repeat_control: int = 0,
    bucket_length: int | None = None,
) -> tuple[Generation, ...]:
    targets, placements = plan_batches(
        prompts, batch_sizes, slot_spec, limit, repeat_control, target_id
    )
    if isinstance(backend, PreparesSweep):
        backend.prepare(max(batch_sizes), sampling)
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
                    matches = target_matches = 0
                    for _ in range(repeat_control):
                        repeated = _batch_key(_generate(backend, inputs, sampling))
                        matches += repeated == original
                        target_matches += repeated[slot] == original[slot]
                    control = RepeatControl(matches, repeat_control, target_matches)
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
    out: Path | None,
    model: str | None,
    quantization: str | None,
    batch_sizes: Sequence[int],
    slot_spec: str,
    sampling: Sampling,
    limit: int | None,
    target_id: str | None = None,
    created_at: str | None = None,
    repeat_control: int = 0,
    bucket_length: int | None = None,
) -> tuple[RunManifest, tuple[Generation, ...]]:
    """Measure the verified corpus. Pass out=None to keep the run in memory."""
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
        target_id=target_id,
        repeat_control=repeat_control,
        bucket_length=bucket_length,
    )
    manifest = collect_manifest(
        backend=backend.name,
        model=model,
        quantization=quantization,
        batch_sizes=tuple(batch_sizes),
        slots=slot_spec,
        limit=limit,
        target_id=target_id,
        sampling=sampling,
        prompt_count=len({row.prompt_index for row in records}),
        prompts_sha256=corpus.sha256,
        created_at=created_at,
        repeat_control=repeat_control,
    )
    manifest = with_backend_settings(manifest, backend, records)
    if isinstance(backend, VllmMetalBackend):
        manifest = replace(manifest, env=backend.limits.manifest_env(manifest.env))
    if out is not None:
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
