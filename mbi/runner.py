"""Run a prompt at several batch sizes and slots."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from mbi.backends.base import Backend, PreparesSweep, ReportsEngine, ReportsFake
from mbi.batch import assemble_batch, slots_for
from mbi.manifest import RunManifest, collect_manifest
from mbi.prompts import file_sha256, load_prompts
from mbi.store import write_run
from mbi.types import Generation, Prompt, Sampling


def sweep(
    backend: Backend,
    prompts: Sequence[Prompt],
    *,
    batch_sizes: Sequence[int],
    slot_spec: str,
    sampling: Sampling,
    limit: int | None = None,
) -> tuple[Generation, ...]:
    targets = tuple(prompts if limit is None else prompts[:limit])
    if not targets:
        raise ValueError("no prompts to run")
    if batch_sizes and isinstance(backend, PreparesSweep):
        backend.prepare(max(batch_sizes), sampling)
    records: list[Generation] = []
    for batch_size in batch_sizes:
        for prompt in targets:
            for slot in slots_for(slot_spec, batch_size):
                batch = assemble_batch(prompts, prompt.index, batch_size, slot)
                started = time.perf_counter()
                completions = backend.generate(list(batch), sampling=sampling)
                latency = time.perf_counter() - started
                if len(completions) != len(batch):
                    raise RuntimeError(
                        f"{backend.name} returned {len(completions)} rows for {len(batch)} prompts"
                    )
                chosen = completions[slot]
                records.append(
                    Generation(
                        prompt_id=prompt.prompt_id,
                        prompt_index=prompt.index,
                        slot=slot,
                        batch_size=batch_size,
                        completion=chosen,
                        latency_s=latency,
                        output_tokens=len(chosen.token_ids),
                        prompt_tokens=None,
                    )
                )
    return tuple(records)


def run_to_path(
    backend: Backend,
    *,
    prompts_path: Path,
    out: Path,
    model: str | None,
    quantization: str | None,
    batch_sizes: Sequence[int],
    slot_spec: str,
    sampling: Sampling,
    limit: int | None,
    created_at: str | None = None,
) -> tuple[RunManifest, tuple[Generation, ...]]:
    prompts = load_prompts(prompts_path)
    records = sweep(
        backend,
        prompts,
        batch_sizes=batch_sizes,
        slot_spec=slot_spec,
        sampling=sampling,
        limit=limit,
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
        prompts_sha256=file_sha256(prompts_path),
        created_at=created_at,
    )
    manifest = with_backend_settings(manifest, backend, records)
    write_run(out, manifest, records)
    return manifest, records


def with_backend_settings(
    manifest: RunManifest, backend: Backend, records: Sequence[Generation]
) -> RunManifest:
    """Record resolved generation settings after the backend has run."""
    return replace(
        manifest,
        engine=backend.engine_manifest(records, manifest.sampling)
        if isinstance(backend, ReportsEngine)
        else None,
        fake=backend.fake_manifest() if isinstance(backend, ReportsFake) else None,
    )
