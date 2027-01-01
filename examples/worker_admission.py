"""Replay the same eight requests with different first worker steps.

Run in a fresh process with a local Qwen2.5-0.5B-Instruct-4bit checkpoint.
"""

from __future__ import annotations

import argparse
import os
from contextlib import closing, nullcontext
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

from examples.admission_trace import PrefillTrace, first_change
from mbi import invariant
from mbi.backends.vllm_metal import VllmMetalBackend, completion_from_output
from mbi.invariant.ops import parse_ops
from mbi.prompts import load_prompts, repo_prompts_path
from mbi.runner import _batch_key
from mbi.types import Completion, Prompt, Sampling

# Observed first-step widths, plus joint admission and a repeat of the reference.
WIDTHS = (1, 2, 3, 8, 1)
SAMPLE = Sampling(max_tokens=16)


def verify_steps(
    steps: list[dict[str, int]],
    request_ids: tuple[str, ...],
    lengths: tuple[int, ...],
    first: int,
    *,
    rollover: bool = False,
) -> None:
    """Require full initial prefills followed by decode and all remaining prefills."""
    prefills = dict(zip(request_ids, lengths, strict=True))
    early = {key: prefills[key] for key in request_ids[:first]}
    mixed = {**prefills, **dict.fromkeys(early, 1)}
    work = [step for step in steps if step]
    expected = [early, mixed]
    if rollover:
        last = request_ids[-1]
        mixed.pop(last)
        continuing = dict.fromkeys(request_ids[1:-1], 1)
        # A pipelined engine can launch a decode while returning the completion.
        if len(work) > 2 and work[2] == continuing:
            expected.append(continuing)
        expected.append({**continuing, last: prefills[last]})
    if work[: len(expected)] != expected:
        raise ValueError(
            f"worker did not run the requested split at {first}: {work[: len(expected)]}"
        )


def replay(
    engine: Any,
    prompts: tuple[Prompt, ...],
    first: int,
    trace: PrefillTrace | None = None,
    *,
    rollover: bool = False,
) -> tuple[Completion, ...]:
    """Submit the second group after one step, then collect completions in prompt order."""
    params = import_module("vllm").SamplingParams(
        temperature=SAMPLE.temperature,
        seed=SAMPLE.seed,
        max_tokens=SAMPLE.max_tokens,
        logprobs=SAMPLE.top_logprobs,
        output_kind=import_module("vllm.sampling_params").RequestOutputKind.FINAL_ONLY,
    )
    worker = import_module("vllm_metal.v1.worker").MetalWorker
    execute = worker.execute_model
    steps: list[dict[str, int]] = []

    def observe(self: Any, scheduler_output: Any) -> Any:
        steps.append(dict(scheduler_output.num_scheduled_tokens))
        if trace and not trace.observations and trace.slot < len(ids):
            target = ids[trace.slot]
            if target in steps[-1]:
                with trace.observe(self.model_runner, target):
                    return execute(self, scheduler_output)
        return execute(self, scheduler_output)

    inputs = engine.renderer.render_cmpl([{"prompt": p.text} for p in prompts])
    ids: list[str] = []
    pending = {p.prompt_id for p in prompts}
    results: dict[str, Any] = {}

    def step() -> None:
        for row in engine.step():
            if not row.finished or row.request_id not in pending:
                raise ValueError(f"unexpected result for {row.request_id}")
            pending.remove(row.request_id)
            results[row.request_id] = row

    # Offline generate does not expose the admitted requests. Observe the local
    # worker until vLLM reports per-step counts, keeping instrumentation out of timings.
    with patch.object(worker, "execute_model", observe):
        for index, (prompt, data) in enumerate(zip(prompts, inputs, strict=True)):
            if index == first:
                step()
                if results:
                    raise ValueError("unexpected completion before the second group arrived")
            if rollover and index == len(prompts) - 1:
                step()
                if not results:
                    step()  # Drain a pending asynchronous completion.
                if set(results) != {prompts[0].prompt_id}:
                    raise ValueError(
                        f"expected only the lead request to finish, got {list(results)}"
                    )
            request_params = params
            if rollover and index == 0:
                request_params = params.clone()
                request_params.max_tokens = 2  # Finish after the first mixed step.
            ids.append(engine.add_request(prompt.prompt_id, data, request_params))
        for _ in range(SAMPLE.max_tokens + 1):
            step()
            if not pending:
                break
        if pending or engine.has_unfinished_requests() or engine.step():
            raise RuntimeError("worker did not drain the eight requests")
    rows = [results[p.prompt_id] for p in prompts]
    verify_steps(
        steps, tuple(ids), tuple(len(r.prompt_token_ids) for r in rows), first, rollover=rollover
    )
    if trace and trace.tokens != tuple(rows[trace.slot].prompt_token_ids):
        raise ValueError("traced prefill does not match the returned prompt tokens")
    return tuple(completion_from_output(row) for row in rows)


def main() -> int:
    """Compare every request against the first run, including the top-k scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--invariant", action="store_true", help="require exact replay")
    mode.add_argument("--ops", choices=("solo_qmm", "solo_paged", "solo_qmm,solo_paged"))
    parser.add_argument("--trace", metavar="PROMPT", help="trace one complete prefill, e.g. p001")
    parser.add_argument(
        "--rollover", action="store_true", help="replace a completed request during decode"
    )
    args = parser.parse_args()
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local checkpoint directory")
    enabled = args.invariant or args.ops is not None
    selected = parse_ops(args.ops, backend="vllm-metal") if args.ops else ()
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_BATCH_INVARIANT=str(int(enabled)),
        VLLM_METAL_MULTIMODAL_MODE="text-only",
        HF_HUB_OFFLINE="1",
        # The eight prompts fit in one step. Bound the KV pool for this small model.
        MBI_VLLM_MAX_MODEL_LEN="512",
        MBI_VLLM_MAX_NUM_BATCHED_TOKENS="512",
        MBI_VLLM_KV_CACHE_MEMORY_BYTES=str(64 * 1024**2),
    )
    prompts = load_prompts(repo_prompts_path())[: max(WIDTHS)]
    prompt_ids = [p.prompt_id for p in prompts]
    if args.trace is not None and args.trace not in prompt_ids:
        parser.error("--trace must name one of " + ", ".join(prompt_ids))

    def new_trace() -> PrefillTrace | None:
        return PrefillTrace(prompt_ids.index(args.trace)) if args.trace else None

    widths = (1, 2, 3, len(prompts) - 1, 1) if args.rollover else WIDTHS
    changed = False
    with (
        invariant.use_invariant() if enabled else nullcontext(),
        closing(VllmMetalBackend(str(args.model.resolve()), worker_ops=selected)) as backend,
    ):
        backend.prepare(len(prompts), SAMPLE)
        ops = backend.invariant_manifest().swapped_ops
        if enabled and not ops:
            raise RuntimeError("worker did not confirm invariant operations")
        print("Worker", ", ".join(ops) or "stock")
        engine = backend._engine().llm_engine
        baseline = new_trace()
        reference = _batch_key(replay(engine, prompts, widths[0], baseline, rollover=args.rollover))
        print(f"Reference starts with {widths[0]} request")
        for first in widths[1:]:
            trace = new_trace()
            current = _batch_key(replay(engine, prompts, first, trace, rollover=args.rollover))
            if trace and baseline:
                if baseline.tokens != trace.tokens:
                    raise ValueError("traced request token IDs changed")
                drift = first_change(baseline.observations, trace.observations)
                print(f"First {first}   {args.trace}   {drift or 'all observed operations match'}")
            tokens, other = [], []
            for prompt, left, right in zip(prompts, reference, current, strict=True):
                if left[0].token_ids != right[0].token_ids:
                    tokens.append(prompt.prompt_id)
                elif left != right:
                    other.append(prompt.prompt_id)
            print(f"First {first}   token changes {tokens}   other changes {other}")
            changed |= bool(tokens or other)
    return 3 if changed and enabled else 0


if __name__ == "__main__":
    raise SystemExit(main())
