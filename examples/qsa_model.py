"""Exercise QSA in vllm-metal's seeded Qwen4 model, without downloading weights.

Needs the patched checkout and its test fixtures on PYTHONPATH. See the QSA guide.
"""

from __future__ import annotations

import inspect
from dataclasses import asdict
from importlib import import_module
from typing import Any

import numpy as np
from mbi.invariant.qsa import request_attention

# Enter sparse selection before the first decode and fill the grid with a second prompt.
_BUDGET, _PROMPT, _NEIGHBOR = 256, 272, 95
_PAGE, _TOKENS = 16, 8
_SEED = 8007  # The upstream Qwen4 integration fixture's initialization.


def _generate(fixture: Any, *, packed: bool, planned: bool) -> np.ndarray:
    """Generate greedily with fresh pages and identical weights in each arm."""
    mx, torch = fixture.mx, fixture.torch
    mx.random.seed(_SEED)
    settings = fixture.TINY_INDEXER | {"indexer_budget": _BUDGET}
    reference = fixture._tiny_qwen4_language_model(**settings)
    fixture._randomize(reference)
    model = fixture._tiny_qwen4_language_model(**settings)
    model.update(reference.parameters())
    args = model.args
    plan = fixture.build_hybrid_runtime_plan(
        asdict(args), args.num_hidden_layers, (torch.float32, torch.float32)
    )
    runtime = fixture.HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
    owners = ("a", "b")
    # Each request gets a contiguous, disjoint range in every cache group.
    pages = (_PROMPT + _TOKENS + _PAGE - 1) // _PAGE
    # Reserve for at most one group per attention layer or state tensor.
    blocks = pages * len(plan.layers.attention_indices) + sum(
        len(kind.layer_names) for kind in plan.state_kinds
    )
    fixture.initialize_hybrid_runtime(
        runtime,
        blocks * len(owners),
        block_size=_PAGE,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        qsa_pages=True,
    )
    groups = len(runtime.kv_scheduler_group_indices())
    states = len(runtime.state_scheduler_group_indices())
    first_state = pages * groups * len(owners)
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
    for i, owner in enumerate(owners):
        starts = [pages * (len(owners) * g + i) for g in range(groups)]
        kv[owner] = [list(range(start, start + pages)) for start in starts]
        state[owner] = [first_state + i * states + g for g in range(states)]
    steps = fixture._PagedQwen4Steps(
        reference, model, runtime, kv_blocks=kv, state_blocks=state, block_size=_PAGE
    )
    active = owners[:1]
    segments = [list(range(5, 5 + _PROMPT))]
    logits = []
    for step in range(_TOKENS):
        decode = 0 if step == 0 else len(active)
        if packed and step == 1:
            active = owners
            segments.append(list(range(66, 66 + _NEIGHBOR)))
        outputs = steps.run(active, segments, decode)
        scores = [actual[0, -1] for _, actual in outputs]
        logits.append(scores[0])
        segments = [[int(row.argmax())] for row in scores]
    if planned and calls != len(plan.layers.attention_indices) * _TOKENS:
        raise RuntimeError(f"Unexpected QSA dispatch count {calls}")
    return np.stack(logits)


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
    print("Target request, alone vs with a second prompt")
    for planned in (False, True):
        solo = _generate(fixture, packed=False, planned=planned)
        batch = _generate(fixture, packed=True, planned=planned)
        if not np.isfinite(solo).all() or not np.isfinite(batch).all():
            raise RuntimeError("nonfinite model output")
        if not planned:
            baseline = solo
        else:
            np.testing.assert_array_equal(solo.view(np.uint32), baseline.view(np.uint32))
        ids = int(np.count_nonzero(batch.argmax(-1) == solo.argmax(-1)))
        exact = int(np.count_nonzero(batch.view(np.uint32) == solo.view(np.uint32)))
        arm = "planned" if planned else "native"
        print(f"{arm}  exact tokens {ids}/{len(solo)}  exact logits {exact}/{solo.size}")


if __name__ == "__main__":
    main()
