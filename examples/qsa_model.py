"""Exercise QSA in vllm-metal's seeded Qwen4 model, without downloading weights.

Needs the patched checkout and its test fixtures on PYTHONPATH. See the QSA guide.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from itertools import pairwise
from typing import Any

import numpy as np
from mbi.invariant.qsa import request_attention

# Enter sparse selection before the first decode and fill the grid with a second prompt.
_BUDGET, _PROMPT, _NEIGHBOR = 256, 272, 95
_PAGE, _TOKENS = 16, 8
_SEED = 8007  # The upstream Qwen4 integration fixture's initialization.
_SPARSE_TOP_K = 2  # Exercise expert selection as well as the all-experts fixture.
# Fixed vocabulary ranges. The neighbor joins the target's first decode step.
_PROMPTS = {"target": (0, range(5, 5 + _PROMPT)), "neighbor": (1, range(66, 66 + _NEIGHBOR))}


def _per_request(mx: Any, operation: Callable[[Any], Any], x: Any, offsets: Sequence[int]) -> Any:
    """Split packed tokens or GDN decode rows, preserving already separated segments."""
    if len(offsets) == 2:
        return operation(x)
    # GDN can project [requests, 1, hidden] during decode. Other projections
    # see [1, tokens, hidden] or a segment the wrapper already separated.
    axis = 0 if x.shape[0] == offsets[-1] else 1
    if x.shape[axis] != offsets[-1]:
        if x.shape[0] == 1 and any(x.shape[1] == hi - lo for lo, hi in pairwise(offsets)):
            return operation(x)
        raise ValueError(f"unexpected projection shape {x.shape} for QSA offsets {offsets}")
    parts = mx.split(x, offsets[1:-1], axis=axis)
    return mx.concatenate([operation(part) for part in parts], axis=axis)


def _isolate_projections(model: Any, mx: Any) -> None:
    """Keep dense and expert reductions at their solo widths on this model only."""
    nn = import_module("mlx.nn")
    get_context = import_module("vllm_metal.attention.context").get_context

    class PerRequest(nn.Module):
        def __init__(self, operation: Any) -> None:
            super().__init__()
            self.operation = operation

        def __call__(self, x: Any) -> Any:
            return _per_request(mx, self.operation, x, get_context().cu_seqlens)

    # Wrap each expert block as a whole so its router and grouped projections
    # see the same tokens. Leave the paged attention and state updates packed.
    modules = dict(model.named_modules())
    for path, operation in modules.items():
        parent, _, name = path.rpartition(".")
        if name == "mlp" or (type(operation) is nn.Linear and ".mlp." not in path):
            setattr(modules[parent], name, PerRequest(operation))


def _generate(
    fixture: Any, build: Callable[[], Any], *, solo: str | None, planned: bool, isolated: bool
) -> dict[str, np.ndarray]:
    """Generate greedily with fresh pages and identical weights in each arm."""
    mx, torch = fixture.mx, fixture.torch
    mx.random.seed(_SEED)
    reference = build()
    fixture._randomize(reference)
    model = build()
    model.update(reference.parameters())
    args = model.args
    plan = fixture.build_hybrid_runtime_plan(
        asdict(args), args.num_hidden_layers, (torch.float32, torch.float32)
    )
    runtime = fixture.HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
    # Each request gets a contiguous, disjoint range in every cache group.
    pages = (_PROMPT + _TOKENS + _PAGE - 1) // _PAGE
    # Reserve for at most one group per attention layer or state tensor.
    blocks = pages * len(plan.layers.attention_indices) + sum(
        len(kind.layer_names) for kind in plan.state_kinds
    )
    fixture.initialize_hybrid_runtime(
        runtime,
        blocks * len(_PROMPTS),
        block_size=_PAGE,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        qsa_pages=True,
    )
    groups = len(runtime.kv_scheduler_group_indices())
    states = len(runtime.state_scheduler_group_indices())
    first_state = pages * groups * len(_PROMPTS)
    if isolated:
        _isolate_projections(model, mx)
    runtime.patch_model(model)
    calls = 0

    def attend(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return request_attention(*args, **kwargs)

    if planned:
        for layer in model.model.layers:
            if not layer.is_linear:
                layer.self_attn.attend = attend
    kv = {}
    state = {}
    for i, owner in enumerate(_PROMPTS):
        starts = [pages * (len(_PROMPTS) * g + i) for g in range(groups)]
        kv[owner] = [list(range(start, start + pages)) for start in starts]
        state[owner] = [first_state + i * states + g for g in range(states)]
    steps = fixture._PagedQwen4Steps(
        reference, model, runtime, kv_blocks=kv, state_blocks=state, block_size=_PAGE
    )
    active: list[str] = []
    segments: list[list[int]] = []
    logits: dict[str, list[np.ndarray]] = {}
    for step in range(_TOKENS):
        decode = len(active)
        for name, (arrival, tokens) in _PROMPTS.items():
            if step == arrival and solo in (None, name):
                active.append(name)
                segments.append(list(tokens))
                logits[name] = []
        if not active:
            continue
        outputs = steps.run(tuple(active), segments, decode)
        segments = []
        for name, (_, actual) in zip(active, outputs, strict=True):
            row = actual[0, -1]
            logits[name].append(row)
            segments.append([int(row.argmax())])
    expected_steps = _TOKENS if solo is None else _TOKENS - _PROMPTS[solo][0]
    if planned and calls != len(plan.layers.attention_indices) * expected_steps:
        raise RuntimeError(f"Unexpected QSA dispatch count {calls}")
    return {name: np.stack(rows) for name, rows in logits.items()}


def _agreement(solo: np.ndarray, batch: np.ndarray) -> tuple[int, int]:
    """Count whole-vocabulary FP32 words, including the sign of zero."""
    if solo.shape != batch.shape or solo.dtype != np.float32 or batch.dtype != np.float32:
        raise ValueError("expected matching FP32 logits")
    if not np.isfinite(solo).all() or not np.isfinite(batch).all():
        raise ValueError("nonfinite model output")
    tokens = np.count_nonzero(batch.argmax(-1) == solo.argmax(-1))
    words = np.count_nonzero(batch.view(np.uint32) == solo.view(np.uint32))
    return int(tokens), int(words)


def main() -> None:
    """Check the solo baseline first, then report end-to-end batch drift."""
    try:
        fixture = import_module("tests.attention.test_qwen4_qsa")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing {exc.name}. Use a vllm-metal test checkout on PYTHONPATH."
        ) from exc
    if "num_splits" not in inspect.signature(fixture.paged_qsa_attention).parameters:
        raise SystemExit("Apply patches/vllm-metal-e9015f6c-qsa.patch in the test checkout first.")
    settings = fixture.TINY_INDEXER | {"indexer_budget": _BUDGET}
    template = fixture._tiny_qwen4_language_model(**settings)
    for args in (template.args, replace(template.args, num_experts_per_tok=_SPARSE_TOP_K)):
        print(f"Experts per token: {args.num_experts_per_tok}/{args.num_experts}")
        _check(fixture, partial(type(template), args))


def _check(fixture: Any, build: Callable[[], Any]) -> None:
    """Compare both packed requests to their own stock solo runs."""
    generate = partial(_generate, fixture, build)
    references = {}
    for name in _PROMPTS:
        stock = generate(solo=name, planned=False, isolated=False)[name]
        checked = generate(solo=name, planned=True, isolated=True)[name]
        if _agreement(stock, checked)[1] != stock.size:
            raise SystemExit(f"The combined configuration changed the solo output for {name}")
        references[name] = stock

    print("QSA      Projections   Request    Exact tokens   Exact logits")
    failed = []
    for isolated in (False, True):
        for planned in (False, True):
            batch = generate(solo=None, planned=planned, isolated=isolated)
            for name, solo in references.items():
                tokens, words = _agreement(solo, batch[name])
                attention = "planned" if planned else "native"
                projections = "per request" if isolated else "packed"
                print(
                    f"{attention:8} {projections:13} {name:10} "
                    f"{tokens}/{len(solo):<12} {words}/{solo.size}"
                )
                if planned and isolated and words != solo.size:
                    failed.append(name)
    if failed:
        raise SystemExit(f"Combined configuration changed logits for {', '.join(failed)}")


if __name__ == "__main__":
    main()
