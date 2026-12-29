"""Measure stock and every subset of a checkpoint's MLX-LM projection replacements."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from pathlib import Path

from mbi import invariant
from mbi.ablation_report import render_ablation, subsets
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.batch import slots_for
from mbi.invariant.ops import parse_ops
from mbi.prompts import parse_prompts
from mbi.runner import run_to_path
from mbi.types import Sampling


def ablate(
    *,
    model: str,
    ops: str,
    prompts: Path,
    batch_size: int,
    slot: int,
    sampling: Sampling,
    limit: int | None,
    out: Path,
) -> Path:
    """Write one replayable JSONL per arm and a report after the full matrix succeeds."""
    requested = parse_ops(ops)
    if batch_size <= 1:
        raise ValueError("ablation requires --batch-size greater than one")
    slots_for(str(slot), batch_size)
    if invariant.is_enabled() or invariant.env_requested():
        raise ValueError("ablation requires stock sampling, unset VLLM_BATCH_INVARIANT")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("ablation needs a new or empty output directory")
    if not prompts.is_file():
        raise ValueError(f"missing prompt corpus: {prompts}")
    payload = prompts.read_bytes()
    corpus = parse_prompts(payload, prompts)
    if len({p.prompt_id for p in corpus}) != len(corpus):
        raise ValueError("ablation requires unique prompt IDs")
    if len(corpus) < 2 or any(p.index != i for i, p in enumerate(corpus)):
        raise ValueError("ablation needs at least two prompts indexed in order from zero")
    if limit is not None and not 1 <= limit <= len(corpus):
        raise ValueError("--limit must be between one and the number of prompts")

    with closing(MlxLmBackend(model)) as backend:
        plan = backend.projections()
        operators = plan.select(requested)
        snapshot = out / "prompts" / f"{sha256(payload).hexdigest()}.jsonl"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(payload)
        runs = {}
        for arm in subsets(operators):
            name = "-".join(arm) or "stock"
            with plan.use(arm):
                _, runs[arm] = run_to_path(
                    backend,
                    prompts_path=snapshot,
                    out=out / f"{name}.jsonl",
                    model=model,
                    quantization=None,
                    batch_sizes=(1, batch_size),
                    slot_spec=str(slot),
                    sampling=sampling,
                    limit=limit,
                )
    report = out / "ablation.md"
    report.write_text(render_ablation(operators, runs), encoding="utf-8")
    return report
