"""Exercise QSA in vllm-metal's seeded Qwen4 model, without downloading weights.

Use --native or --solo with an unmodified test checkout on PYTHONPATH. See the QSA guide.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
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
# FP16 cases selected for a greedy change and an expert change on the M2 Max.
_FP16_SEEDS = (8092, 8115)
_CHUNKED_SEEDS = (8145, 8227)
_SPARSE_TOP_K = 2  # Exercise expert selection as well as the all-experts fixture.
_PROMPTS = {"target": range(5, 5 + _PROMPT), "neighbor": range(66, 66 + _NEIGHBOR)}


def _prefill(chunked: bool) -> tuple[range, dict[str, tuple[int, range]]]:
    """Return the cached prefix and each prompt's arrival step and remaining input."""
    target = _PROMPTS["target"]
    prefix = target[:_BUDGET] if chunked else target[:0]
    return prefix, {
        "target": (0, target[len(prefix) :]),
        "neighbor": (0 if chunked else 1, _PROMPTS["neighbor"]),
    }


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


@dataclass(frozen=True)
class _Trace:
    """One request's next-token logits and expert sets [input position, layer, expert]."""

    logits: np.ndarray
    experts: np.ndarray


def _digest(tensors: Sequence[tuple[str, Any]]) -> str:
    """Hash named arrays in a fixed order, including shape, dtype and exact bits."""
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors, key=lambda item: item[0]):
        array = np.asarray(tensor)
        digest.update(repr((name, array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _print_solo(seed: int, name: str, parameters: Sequence[tuple[str, Any]], trace: _Trace) -> None:
    """Print one field per line so a diff identifies which control changed."""
    label = f"FP16 {seed} {name}"
    sets = trace.experts.shape[0] * trace.experts.shape[1]
    print(f"{label} weights {_digest(parameters)}")
    print(f"{label} IDs {trace.logits.argmax(-1).tolist()}")
    print(f"{label} expert sets {sets} {_digest([('experts', trace.experts)])}")
    print(f"{label} logits {_digest([('logits', trace.logits)])}")


def _capture_experts(model: Any) -> list[list[Any]]:
    """Observe the router's actual choices before the grouped MLP reorders them."""
    nn = import_module("mlx.nn")
    calls: list[list[Any]] = [[] for _ in model.model.layers]

    class Capture(nn.Module):
        def __init__(self, operation: Any, index: int) -> None:
            super().__init__()
            self.operation = operation
            self.index = index

        def __call__(self, x: Any, indices: Any) -> Any:
            calls[self.index].append(indices)
            return self.operation(x, indices)

    for i, layer in enumerate(model.model.layers):
        layer.mlp.switch_mlp = Capture(layer.mlp.switch_mlp, i)
    return calls


def _expert_sets(calls: list[list[Any]], lengths: Sequence[int], k: int) -> list[np.ndarray]:
    """Join per-request or packed calls in execution order, then restore request boundaries."""
    layers = []
    for i, parts in enumerate(calls):
        if not parts or any(p.shape[-1] != k for p in parts):
            raise ValueError(f"missing or invalid expert selections at layer {i}")
        rows = np.concatenate([np.asarray(p).reshape(-1, k) for p in parts])
        if len(rows) != sum(lengths):
            raise ValueError(f"unexpected number of expert selections at layer {i}")
        layers.append(rows)
        parts.clear()
    # argpartition returns an unordered selection. Ignore permutations of the same set.
    choices = np.sort(np.stack(layers, axis=1), axis=-1)
    return np.split(choices, np.cumsum(lengths)[:-1])


def _next_input(row: np.ndarray, reference: _Trace | None, step: int) -> int:
    """Replay native solo decisions to keep the input history fixed after a disagreement."""
    return int(np.argmax(row if reference is None else reference.logits[step]))


def _new_runtime(fixture: Any, args: Any, dtype: Any, pages: int, page: int) -> tuple[Any, Any]:
    """Reserve disjoint cache pages for two requests and their recurrent states."""
    bridge = import_module("vllm_metal.tensor_bridge")
    plan = fixture.build_hybrid_runtime_plan(
        asdict(args),
        args.num_hidden_layers,
        (bridge.MLX_TO_TORCH_DTYPE[dtype], fixture.torch.float32),
    )
    runtime = fixture.HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=dtype)
    # Each request gets a contiguous, disjoint range in every cache group.
    # Reserve for at most one group per attention layer or state tensor.
    blocks = pages * len(plan.layers.attention_indices) + sum(
        len(kind.layer_names) for kind in plan.state_kinds
    )
    fixture.initialize_hybrid_runtime(
        runtime,
        blocks * len(_PROMPTS),
        block_size=page,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        qsa_pages=True,
    )
    return runtime, plan


def _generate(
    fixture: Any,
    build: Callable[[], Any],
    seed: int,
    fp16: bool,
    *,
    solo: str | None,
    chunked: bool,
    isolated: bool,
    attention: Callable[..., Any] | None = None,
    replay: dict[str, _Trace] | None = None,
    show_solo: bool = False,
) -> dict[str, _Trace]:
    """Start from fresh pages and identical weights. Replay only when given a trace."""
    mx = fixture.mx
    mx.random.seed(seed)
    reference = build()
    fixture._randomize(reference)
    if fp16:
        reference.set_dtype(mx.float16)
    model = build()
    model.update(reference.parameters())
    args = model.args
    pages = (_PROMPT + _TOKENS + _PAGE - 1) // _PAGE
    runtime, plan = _new_runtime(fixture, args, mx.float16 if fp16 else mx.float32, pages, _PAGE)
    groups = len(runtime.kv_scheduler_group_indices())
    states = len(runtime.state_scheduler_group_indices())
    first_state = pages * groups * len(_PROMPTS)
    calls_by_layer = _capture_experts(model)
    if isolated:
        _isolate_projections(model, mx)
    runtime.patch_model(model)
    calls = 0

    if attention is not None:

        def attend(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return attention(*args, **kwargs)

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
    experts: dict[str, list[np.ndarray]] = {name: [] for name in _PROMPTS}
    prefix, prompts = _prefill(chunked)
    cache_prefix = bool(prefix) and solo != "neighbor"
    if cache_prefix:
        # Include the prefix in routing history, but only predict at the end of the prompt.
        steps.run(("target",), [list(prefix)], 0)
        experts["target"] = _expert_sets(calls_by_layer, [len(prefix)], args.num_experts_per_tok)
    for step in range(_TOKENS):
        decode = len(active)
        for name, (arrival, tokens) in prompts.items():
            if step == arrival and solo in (None, name):
                active.append(name)
                segments.append(list(tokens))
                logits[name] = []
        if not active:
            continue
        outputs = steps.run(tuple(active), segments, decode)
        selections = _expert_sets(
            calls_by_layer, [len(s) for s in segments], args.num_experts_per_tok
        )
        segments = []
        for name, (_, actual), ids in zip(active, outputs, selections, strict=True):
            # FP16 widens exactly, including signed zeros.
            row = actual[0, -1].astype(np.float32, copy=False)
            baseline = None if replay is None else replay[name]
            segments.append([_next_input(row, baseline, len(logits[name]))])
            logits[name].append(row)
            experts[name].append(ids)
    expected_steps = _TOKENS + cache_prefix - (prompts[solo][0] if solo else 0)
    if attention is not None and calls != len(plan.layers.attention_indices) * expected_steps:
        raise RuntimeError(f"Unexpected QSA dispatch count {calls}")
    traces = {
        name: _Trace(np.stack(rows), np.concatenate(experts[name])) for name, rows in logits.items()
    }
    if show_solo and solo is not None:
        flatten = import_module("mlx.utils").tree_flatten
        _print_solo(seed, solo, flatten(reference.parameters()), traces[solo])
    return traces


def _agreement(solo: np.ndarray, batch: np.ndarray) -> tuple[int, int]:
    """Count whole-vocabulary FP32 words, including the sign of zero."""
    if solo.shape != batch.shape or solo.dtype != np.float32 or batch.dtype != np.float32:
        raise ValueError("expected matching FP32 logits")
    if not np.isfinite(solo).all() or not np.isfinite(batch).all():
        raise ValueError("nonfinite model output")
    tokens = np.count_nonzero(batch.argmax(-1) == solo.argmax(-1))
    words = np.count_nonzero(batch.view(np.uint32) == solo.view(np.uint32))
    return int(tokens), int(words)


def main(argv: Sequence[str] | None = None) -> None:
    """Check the solo baseline first, then report end-to-end batch drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--native",
        action="store_true",
        help="run only native QSA with packed and per-request projections (no patch required)",
    )
    mode.add_argument(
        "--solo",
        action="store_true",
        help="print native FP16 solo IDs and SHA-256 fingerprints for comparing checkouts",
    )
    options = parser.parse_args(argv)
    try:
        fixture = import_module("tests.attention.test_qwen4_qsa")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing {exc.name}. Use a vllm-metal test checkout on PYTHONPATH."
        ) from exc
    settings = fixture.TINY_INDEXER | {"indexer_budget": _BUDGET}
    template = fixture._tiny_qwen4_language_model(**settings)
    sparse = replace(template.args, num_experts_per_tok=_SPARSE_TOP_K)
    if options.solo:
        build = partial(type(template), sparse)
        for seed in (*_FP16_SEEDS, *_CHUNKED_SEEDS):
            for name in _PROMPTS:
                _generate(
                    fixture,
                    build,
                    seed,
                    True,
                    solo=name,
                    chunked=seed in _CHUNKED_SEEDS,
                    isolated=False,
                    show_solo=True,
                )
        return
    if options.native:
        print("Native QSA only. Split overrides and combined checks are disabled.")
    elif "num_splits" not in inspect.signature(fixture.paged_qsa_attention).parameters:
        raise SystemExit(
            "Use --native for an unmodified checkout or apply "
            "patches/vllm-metal-e9015f6c-qsa.patch for the full comparison."
        )
    check = partial(_check, fixture, type(template), native=options.native)
    for args in (template.args, sparse):
        check(args, _SEED, fp16=False)
    for seed in _FP16_SEEDS:
        check(sparse, seed, fp16=True)
    for seed in _CHUNKED_SEEDS:
        check(sparse, seed, fp16=True, chunked=True)


def _route_diff(solo: np.ndarray, batch: np.ndarray) -> tuple[int, str]:
    """Count changed sets and locate the first difference, in input order."""
    if solo.shape != batch.shape:
        raise ValueError("expected matching expert trace shapes")
    changed = np.argwhere(np.any(solo != batch, axis=-1))
    if not len(changed):
        return 0, ""
    pos, layer = changed[0]
    return len(changed), (
        f"input {pos}, layer {layer}: {solo[pos, layer].tolist()} -> {batch[pos, layer].tolist()}"
    )


def _single_split_control(
    attention: Callable[..., Any], *inputs: Any, host_query_ends: np.ndarray, **options: Any
) -> Any:
    """Change only the final target chunk in an otherwise native solo run."""
    if len(host_query_ends) == _PROMPT - _BUDGET:
        options["num_splits"] = 1
    return attention(*inputs, host_query_ends=host_query_ends, **options)


def _report_request(label: str, solo: _Trace, replay: _Trace, generated: _Trace) -> bool:
    """Show both histories and require exact logits and expert sets on each."""
    predictions, words = _agreement(solo.logits, replay.logits)
    tokens, generated_words = _agreement(solo.logits, generated.logits)
    changed, first = _route_diff(solo.experts, replay.experts)
    downstream, _ = _route_diff(solo.experts, generated.experts)
    steps = len(solo.logits)
    sets = solo.experts.shape[0] * solo.experts.shape[1]
    print(
        f"{label} {predictions}/{steps:<9} {tokens}/{steps:<12} "
        f"{words}/{solo.logits.size:<10} {changed}/{sets}"
    )
    if first:
        print(f"  First changed replay set at {first}")
    if predictions != steps:
        left, right = solo.logits.argmax(-1), replay.logits.argmax(-1)
        i = np.flatnonzero(left != right)[0]
        print(f"  First changed prediction at step {i}: {left[i]} -> {right[i]}")
    if tokens != steps:
        moved = np.flatnonzero(solo.logits.argmax(-1) != generated.logits.argmax(-1))
        print(f"  Changed generation steps {moved.tolist()}, {downstream}/{sets} changed sets")
    return words == generated_words == solo.logits.size and not (changed or downstream)


def _check(
    fixture: Any,
    model_type: type,
    args: Any,
    seed: int,
    *,
    fp16: bool,
    native: bool,
    chunked: bool = False,
) -> None:
    """Compare both packed requests to their own stock solo runs."""
    print(
        f"{'FP16' if fp16 else 'FP32'} seed {seed}, "
        f"experts {args.num_experts_per_tok}/{args.num_experts}, "
        f"{'chunked prefill' if chunked else 'mixed decode'}"
    )
    generate = partial(_generate, fixture, partial(model_type, args), seed, fp16, chunked=chunked)
    references = {}
    for name in _PROMPTS:
        stock = generate(solo=name, isolated=False)[name]
        references[name] = stock
        if native:
            continue
        checked = generate(
            solo=name, attention=request_attention, isolated=True, replay=references
        )[name]
        if _agreement(stock.logits, checked.logits)[1] != stock.logits.size or not np.array_equal(
            stock.experts, checked.experts
        ):
            raise SystemExit(f"The combined configuration changed the solo output for {name}")

    print(
        "QSA      Projections   Request    Replay IDs  Generated IDs  Replay logits  "
        "Changed replay sets"
    )
    failed = []
    callbacks = (None,) if native else (None, request_attention)
    for isolated in (False, True):
        for callback in callbacks:
            packed_run = partial(generate, solo=None, attention=callback, isolated=isolated)
            batch = packed_run(replay=references)
            generated = packed_run()
            attention = "planned" if callback is not None else "native"
            projections = "per request" if isolated else "packed"
            for name, solo in references.items():
                label = f"{attention:8} {projections:13} {name:10}"
                exact = _report_request(label, solo, batch[name], generated[name])
                if callback is not None and isolated and not exact:
                    failed.append(name)
            if not native and chunked and isolated and callback is None:
                one_split = partial(_single_split_control, fixture.paged_qsa_attention)
                forced = generate(
                    solo="target", attention=one_split, isolated=False, replay=references
                )["target"]
                packed = batch["target"]
                _, words = _agreement(forced.logits, packed.logits)
                changed, _ = _route_diff(forced.experts, packed.experts)
                print(
                    f"  One-split solo vs native QSA at fixed projection widths: "
                    f"{words}/{packed.logits.size} target logits, {changed} changed sets"
                )
    if failed:
        raise SystemExit(
            f"Combined configuration changed logits or experts for {', '.join(failed)}"
        )


if __name__ == "__main__":
    main()
