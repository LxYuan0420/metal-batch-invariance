"""Check a trained Qwen4 next-token prediction with short and long neighbors."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from itertools import accumulate, pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from examples.qsa_model import _capture_experts, _expert_sets, _new_runtime, _per_request
from examples.qwen4_weights import DEPTH, PERIOD, periods
from mbi.invariant.qsa import QsaBatch
from mbi.microbench.qsa import BLOCK, GROUP, TOPK

# One cached prefix just at the selection budget. Complete four more groups
# during the final prefill. Two pages fit even the longest request.
_PREFIX = [16] * (TOPK * GROUP)
_SUFFIX = [17] * 15 + [18]
_PAGES = 2
_EXPERTS_PER_TOKEN = 8
_VOCABULARY = 248320  # Qwen4-35B-A3B text readout.
_SCHEDULES = {"solo": [], "short": [17] * 95, "long": [18] * (BLOCK * _PAGES), "repeat": []}


@dataclass
class Trace:
    """Target observations for one schedule, plus the two residual streams between periods."""

    hidden: list[Any] = field(default_factory=lambda: [None, None])
    experts: list[np.ndarray] = field(default_factory=list)
    groups: list[np.ndarray] = field(default_factory=list)
    logits: np.ndarray | None = None


def _context(worker: Any, runtime: Any, lengths: list[int], starts: list[int]) -> Any:
    """Place requests in distinct KV and recurrent state pages for a prefill step."""
    positions = [
        (i, pos)
        for i, (start, size) in enumerate(zip(starts, lengths, strict=True))
        for pos in range(start, start + size)
    ]
    requests = range(len(lengths))
    groups = len(runtime.kv_scheduler_group_indices())
    states = len(runtime.state_scheduler_group_indices())
    stride = _PAGES * 2
    tables = tuple(
        worker.PagedKVGroupContext(
            slot_mapping=[(stride * g + _PAGES * i) * BLOCK + pos for i, pos in positions],
            block_tables=[
                list(range(stride * g + _PAGES * i, stride * g + _PAGES * (i + 1)))
                for i in requests
            ],
            block_size=BLOCK,
        )
        for g in range(groups)
    )
    ctx = worker.PagedAttentionContext(
        slot_mapping=tables[0].slot_mapping,
        block_tables=tables[0].block_tables,
        kv_groups=tables,
        context_lens=[a + b for a, b in zip(starts, lengths, strict=True)],
        offsets=starts,
        cu_seqlens=list(accumulate(lengths, initial=0)),
        num_decode_requests=0,
    )
    runtime.populate_step_context(
        req_ids=[str(i) for i in requests],
        ctx=ctx,
        state_block_ids=[
            [[stride * groups + i * states + g] for g in range(states)] for i in requests
        ],
        step_positions=list(zip(starts, lengths, strict=True)),
    )
    return ctx


def _split_calls(scope: ExitStack, model: Any, mx: Any, offsets: list[int]) -> None:
    """Keep the engine's module types intact while replaying each request's widths."""

    # Replacing QuantizedLinear modules can change the engine's own dispatch.
    # Intercept calls only in this single-threaded example until the engine
    # supports per-request projections. Split the entire MoE before expert sorting.
    def split(cls: type) -> None:
        original = cls.__call__

        def project(layer: Any, x: Any) -> Any:
            return _per_request(mx, partial(original, layer), x, offsets)

        scope.enter_context(patch.object(cls, "__call__", project))

    split(type(model.model.layers[0].mlp))
    split(import_module("mlx.nn").QuantizedLinear)


def _run(
    fixture: Any,
    model: Any,
    start: int,
    neighbor: list[int],
    trace: Trace,
    routers: list[list[Any]],
    *,
    isolate: bool = False,
) -> None:
    """Keep cache writes from the prefix through the final prefill for these four layers."""
    worker = import_module("tests.attention.test_qwen4_hybrid")
    qsa = import_module("vllm_metal.attention.impls.qsa")
    mx = fixture.mx
    runtime, _ = _new_runtime(fixture, model.args, mx.bfloat16, _PAGES, BLOCK)
    runtime.patch_model(model)
    native = qsa.paged_qsa_attention
    selected = []
    experts = []

    def attend(*args: Any, **kwargs: Any) -> Any:
        # Observe the selected groups at the actual kernel boundary until the runner
        # exposes them. This also detects a fallback that skips the sparse launcher.
        selected.append(args[5])
        if not isolate or len(segments) == 1:
            return native(*args, **kwargs)
        batch = QsaBatch(*args, **kwargs)
        launcher = SimpleNamespace(paged_qsa_attention=native)
        return mx.concatenate(
            [batch.prepare(mx, launcher, slice(a, b))() for a, b in pairwise(ctx.cu_seqlens)]
        )

    final = [_SUFFIX, neighbor] if neighbor else [_SUFFIX]
    for step, segments in enumerate(([_PREFIX], final)):
        lengths = list(map(len, segments))
        starts = [0] * len(lengths)
        if step:
            starts[0] = len(_PREFIX)
        ctx = _context(worker, runtime, lengths, starts)
        ids = mx.array([[token for tokens in segments for token in tokens]])
        positions = mx.array(
            [[p for a, n in zip(starts, lengths, strict=True) for p in range(a, a + n)]]
        )
        state = trace.hidden[step]
        if start == 0:
            state = mx.tile(model.model.embed_tokens(ids), (1, 1, model.args.hc_count))
        worker.set_context(ctx)
        try:
            with ExitStack() as scope:
                # The optional engine patch binds the launcher on the QSA
                # wrapper at construction. Stock resolves it from the module.
                sparse = model.model.layers[-1].self_attn
                if hasattr(sparse, "attend"):
                    scope.enter_context(patch.object(sparse, "attend", attend))
                else:
                    scope.enter_context(patch.object(qsa, "paged_qsa_attention", attend))
                if isolate and len(segments) > 1:
                    _split_calls(scope, model, mx, ctx.cu_seqlens)
                for layer in model.model.layers:
                    state = layer(
                        state,
                        ids,
                        mask=None,
                        cache=worker.OffsetCache(max(starts)),
                        position_ids=positions,
                    )
                    mx.eval(state)
            outputs = [state]
            runtime.extend_forward_eval_outputs(outputs)
            mx.eval(*outputs)
        finally:
            worker.clear_context()
        if len(selected) != step + 1 or not mx.all(mx.isfinite(state)).item():
            raise ValueError("missing QSA call or nonfinite hidden state")
        selected[-1] = np.asarray(selected[-1][: lengths[0]])
        experts.append(_expert_sets(routers, lengths, model.args.num_experts_per_tok)[0])
        trace.hidden[step] = state
        if step and start + PERIOD == DEPTH:
            # The mixer and readout run outside the paged context. Only the
            # target prediction is observed, so keep its native solo width.
            target = state[:, : lengths[0]] if isolate else state
            mixed = model.model.hyper_connection_mixer(target)
            last = mx.array(ctx.cu_seqlens[1:2] if isolate else ctx.cu_seqlens[1:]) - 1
            trace.logits = np.asarray(model.lm_head(mixed[:, last])[0, 0].astype(mx.float32))
    trace.experts.append(np.concatenate(experts))
    trace.groups.append(np.concatenate(selected))


def _changes(solo: np.ndarray, other: np.ndarray, stride: int) -> str:
    """Report the first difference in layer order, then in target token order."""
    indices = np.argwhere(np.any(solo != other, axis=-1).T)
    if not len(indices):
        return "none"
    layer, position = indices[0]
    return f"layer {(layer + 1) * stride - 1}, position {position}"


def report(traces: dict[str, Trace]) -> bool:
    """Reject missing layers or an unstable solo repeat before reporting neighbor effects."""
    if traces.keys() != _SCHEDULES.keys():
        raise ValueError("expected solo, short, long and repeat traces")
    routers = {k: np.concatenate(t.experts, axis=1) for k, t in traces.items()}
    choices = {k: np.stack(t.groups, axis=1) for k, t in traces.items()}
    length = len(_PREFIX) + len(_SUFFIX)
    for name, t in traces.items():
        if (
            routers[name].shape != (length, DEPTH, _EXPERTS_PER_TOKEN)
            or choices[name].shape != (length, DEPTH // PERIOD, TOPK)
            or np.any(choices[name][len(_PREFIX) :, :, 0] < 0)
            or t.logits is None
            or t.logits.shape != (_VOCABULARY,)
            or not np.isfinite(t.logits).all()
        ):
            raise ValueError(f"incomplete target evidence for {name}")
    solo = traces["solo"].logits
    for data in (routers, choices):
        prefix = data["solo"][: len(_PREFIX)]
        if any(not np.array_equal(prefix, rows[: len(_PREFIX)]) for rows in data.values()):
            raise ValueError("routing changed before the neighbor joined")
        if not np.array_equal(data["solo"], data["repeat"]):
            raise ValueError("solo routing changed on repeat")
    if solo is None or solo.tobytes() != np.asarray(traces["repeat"].logits).tobytes():
        raise ValueError("solo logits changed on repeat")
    stable = True
    for name, t in traces.items():
        scores = np.asarray(t.logits, dtype=np.float64)
        winner = int(np.argmax(scores))
        chosen = -np.log(np.exp(scores - scores[winner]).sum())
        first_expert = _changes(routers["solo"], routers[name], 1)
        first_group = _changes(choices["solo"], choices[name], PERIOD)
        changed = np.count_nonzero(solo.view(np.uint32) != np.asarray(t.logits).view(np.uint32))
        print(
            f"{name}   token {winner}   logprob {chosen:.12g}   changed logits {changed}"
            f"   experts {first_expert}   groups {first_group}"
        )
        stable &= first_expert == first_group == "none" and changed == 0
    return stable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--require-invariant",
        action="store_true",
        help="Fail if native batching changes the target.",
    )
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="Check per-request projections, experts and sparse reads against native solo.",
    )
    args = parser.parse_args()
    for name in ("config.json", "model.safetensors.index.json"):
        if not (args.model / name).is_file():
            parser.error(f"expected {name} in {args.model}")
    try:
        fixture = import_module("tests.attention.test_qwen4_qsa")
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Use a vLLM-Metal checkout with its test dependencies on PYTHONPATH.")
    mx = fixture.mx
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        parser.error("the checkpoint replay requires Metal as the default device")
    traces = {name: Trace() for name in _SCHEDULES}
    isolated = {name: Trace() for name, other in _SCHEDULES.items() if other and args.isolate}
    for start, model in periods(mx, args.model):
        routers = _capture_experts(model)
        for name, other in _SCHEDULES.items():
            _run(fixture, model, start, other, traces[name], routers)
            if name in isolated:
                _run(fixture, model, start, other, isolated[name], routers, isolate=True)
        print(f"Layers {start + PERIOD}/{DEPTH}", flush=True)
        del model, routers
        mx.clear_cache()
    print(f"Peak MLX allocation {mx.get_peak_memory() / 1024**3:.2f} GiB")
    print("Native batching")
    stable = report(traces)
    if isolated:
        print("Per-request control against native solo")
        if not report(traces | isolated):
            return 3
    return 0 if stable or not args.require_invariant else 3


if __name__ == "__main__":
    raise SystemExit(main())
