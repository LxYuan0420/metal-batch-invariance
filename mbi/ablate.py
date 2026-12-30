"""Measure stock and every subset of the checkpoint's applicable operator replacements."""

from __future__ import annotations

from contextlib import closing, nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path

from mbi import invariant
from mbi.ablation_report import render_ablation, subsets
from mbi.backends.base import Backend
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.vllm_metal import DEFAULT_MAX_NUM_SEQS, VllmMetalBackend, worker_operators
from mbi.batch import slots_for
from mbi.invariant.ops import parse_ops
from mbi.prompts import parse_prompts
from mbi.runner import run_to_path
from mbi.types import Generation, Sampling


def ablate(
    *,
    backend: str = "mlx-lm",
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
    requested = parse_ops(ops, backend=backend)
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

    snapshot = out / "prompts" / f"{sha256(payload).hexdigest()}.jsonl"
    runs: dict[tuple[str, ...], tuple[Generation, ...]] = {}

    def measure(engine: Backend, arm: tuple[str, ...]) -> None:
        if not runs:
            snapshot.parent.mkdir(parents=True)
            snapshot.write_bytes(payload)
        name = "-".join(arm) or "stock"
        _, runs[arm] = run_to_path(
            engine,
            prompts_path=snapshot,
            out=out / f"{name}.jsonl",
            model=model,
            quantization=None,
            batch_sizes=(1, batch_size),
            slot_spec=str(slot),
            sampling=sampling,
            limit=limit,
        )

    if backend == "vllm-metal":
        open_worker = partial(
            VllmMetalBackend, model, max_num_seqs=max(DEFAULT_MAX_NUM_SEQS, batch_size)
        )
        # Only the loaded worker knows which projections exist. Measure the
        # largest subset during discovery to avoid an extra engine startup.
        with (
            invariant.use_invariant(),
            closing(open_worker(worker_ops=requested)) as worker,
        ):
            operators = worker_operators(worker.invariant_manifest().swapped_ops)
            if not operators:
                raise ValueError("ablation requires a supported model with active worker bindings")
            measure(worker, operators)
        for arm in subsets(operators):
            if arm == operators:
                continue
            with (
                invariant.use_invariant() if arm else nullcontext(),
                closing(open_worker(worker_ops=arm)) as worker,
            ):
                measure(worker, arm)
    elif backend == "mlx-lm":
        with closing(MlxLmBackend(model)) as mlx:
            plan = mlx.projections()
            operators = plan.select(requested)
            for arm in subsets(operators):
                with plan.use(arm):
                    measure(mlx, arm)
    else:
        raise ValueError(f"unsupported ablation backend {backend!r}")
    report = out / "ablation.md"
    report.write_text(render_ablation(operators, runs), encoding="utf-8")
    return report
