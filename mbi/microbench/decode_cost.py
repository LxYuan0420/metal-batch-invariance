"""Time MLX-LM projections against one complete cached greedy decoding step."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from importlib import import_module, metadata
from typing import Any

from mbi import invariant
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.invariant.ops import ProjectionPlan, project
from mbi.metal_probe import metal_status
from mbi.microbench.cost import CostCell, ProjectionCost, ProjectionShape
from mbi.microbench.paired import PairedLatency, measure_group, measure_pair
from mbi.microbench.runtime import collect_runtime
from mbi.prompts import PromptCorpus, repo_prompts_path


@dataclass
class _Group:
    calls: list[tuple[Any, Any]] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)


@dataclass
class _Inventory:
    """Group the actual calls by shape without substituting weights between layers."""

    size: int
    owners: dict[int, str]
    groups: dict[ProjectionShape, _Group] = field(default_factory=dict)

    def observe(self, layer: Any, op: str, x: Any) -> None:
        if x.size != self.size * x.shape[-1]:
            raise RuntimeError(f"expected one row per request, got {x.shape} for batch {self.size}")
        shape = ProjectionShape(
            op,
            x.shape[-1],
            layer.weight.shape[0],
            str(x.dtype),
            "bias" in layer,
            layer.bits if op == "qmm" else None,
            layer.group_size if op == "qmm" else None,
            layer.mode if op == "qmm" else None,
        )
        group = self.groups.setdefault(shape, _Group())
        group.calls.append((layer, x))
        group.counts[self.owners.get(id(layer), "readout")] += 1


def _time_projection(mx: Any, shape: ProjectionShape, group: _Group, repeats: int) -> PairedLatency:
    """Time every observed weight and activation with one synchronization per group."""
    nn = import_module("mlx.nn")
    embeddings = (nn.Embedding, nn.QuantizedEmbedding)
    stock = [
        partial(layer.as_linear if isinstance(layer, embeddings) else layer, x)
        for layer, x in group.calls
    ]
    fixed = [partial(project, layer, shape.op, x) for layer, x in group.calls]
    return measure_group(
        stock, fixed, evaluate=mx.eval, synchronize=mx.synchronize, repeats=repeats
    )


def measure_cell(
    model: Any, plan: ProjectionPlan, encoded: list[list[int]], repeats: int
) -> CostCell:
    """Trace one untimed decode to count actual calls and collect examples by shape."""
    mx = import_module("mlx.core")
    generation = import_module("mlx_lm.generate")
    cache = import_module("mlx_lm.models.cache")
    ops = plan.select(())
    size = len(encoded)
    owners = {id(m): str(i) for i, block in enumerate(model.layers) for m in block.modules()}
    inventory = _Inventory(size, owners)

    @contextmanager
    def prepare(fixed: bool, *, trace: bool = False) -> Generator[Callable[[], None]]:
        # generate() primes the first token. Keep the prompt cache and the next
        # input identical by doing that work with stock projections in both arms.
        batch = generation.PromptProcessingBatch(
            model, list(range(size)), [cache.make_prompt_cache(model) for _ in encoded]
        ).generate(encoded)

        def run() -> None:
            # next() returns the primed token and queues one more complete step.
            # The timer synchronizes that step before reading the stop clock.
            if len(batch.next()) != size:
                raise RuntimeError("MLX-LM changed the batch size during the decode step")

        with plan.use(ops if fixed else (), observe=inventory.observe if trace else None):
            yield run
            plan.check_generation()

    # We call GenerationBatch directly. BatchGenerator normally selects this
    # stream on behalf of its caller, including async work queued by next().
    stream = generation.generation_stream

    def synchronize() -> None:
        mx.synchronize(stream)

    with mx.stream(stream):
        with prepare(True, trace=True) as trace_step:
            trace_step()
            mx.eval([x for group in inventory.groups.values() for _, x in group.calls])
            synchronize()
        step = measure_pair(prepare, repeats=repeats, synchronize=synchronize)
    costs = tuple(
        ProjectionCost(shape, dict(group.counts), _time_projection(mx, shape, group, repeats))
        for shape, group in inventory.groups.items()
    )
    return CostCell(size, costs, step)


def measure(
    model_id: str, sizes: Sequence[int], repeats: int
) -> tuple[dict[str, Any], tuple[CostCell, ...]]:
    """Measure both arms on the same model with stock sampling and stock attention."""
    if invariant.is_enabled():
        raise ValueError("projection costs require stock sampling and no global replacements")
    corpus = PromptCorpus.read(repo_prompts_path())
    rows = corpus.rows
    if not sizes or min(sizes) < 1 or max(sizes) > len(rows) or len(set(sizes)) != len(sizes):
        raise ValueError(f"choose distinct batch sizes from 1 to {len(rows)}")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"projection costs require Metal: {reason}")
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu), closing(MlxLmBackend(model_id)) as backend:
        model, _, encoded = backend.prefill_inputs([p.text for p in rows[: max(sizes)]])
        plan = backend.projections()
        cells = tuple(measure_cell(model, plan, encoded[:size], repeats) for size in sizes)
        info = {
            "model": model_id,
            "mlx_lm": metadata.version("mlx-lm"),
            "runtime": asdict(collect_runtime(mx.device_info(mx.gpu))),
            "prompts_sha256": corpus.sha256,
            "prompt_lengths": [len(row) for row in encoded],
            "repeats": repeats,
        }
    return info, cells
