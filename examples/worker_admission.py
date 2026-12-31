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

from mbi import invariant
from mbi.backends.vllm_metal import VllmMetalBackend, completion_from_output
from mbi.prompts import load_prompts, repo_prompts_path
from mbi.runner import _batch_key
from mbi.types import Completion, Prompt, Sampling

# Observed first-step widths, plus joint admission and a repeat of the reference.
WIDTHS = (1, 2, 3, 8, 1)
SAMPLE = Sampling(max_tokens=16)


def verify_steps(
    steps: list[dict[str, int]], request_ids: tuple[str, ...], lengths: tuple[int, ...], first: int
) -> None:
    """Require full initial prefills followed by decode and all remaining prefills."""
    prefills = dict(zip(request_ids, lengths, strict=True))
    early = {key: prefills[key] for key in request_ids[:first]}
    mixed = {**prefills, **dict.fromkeys(early, 1)}
    work = [step for step in steps if step]
    if work[:2] != [early, mixed]:
        raise ValueError(f"worker did not run the requested split at {first}: {work[:2]}")


def replay(engine: Any, prompts: tuple[Prompt, ...], first: int) -> tuple[Completion, ...]:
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
        return execute(self, scheduler_output)

    inputs = engine.renderer.render_cmpl([{"prompt": p.text} for p in prompts])
    ids: list[str] = []
    pending = {p.prompt_id for p in prompts}
    results: dict[str, Any] = {}
    # Offline generate does not expose the admitted requests. Observe the local
    # worker until vLLM reports per-step counts, keeping instrumentation out of timings.
    with patch.object(worker, "execute_model", observe):
        for index, (prompt, data) in enumerate(zip(prompts, inputs, strict=True)):
            if index == first and engine.step():
                raise ValueError("unexpected completion before the second group arrived")
            ids.append(engine.add_request(prompt.prompt_id, data, params))
        # One extra step for the second group and one to flush finished requests.
        for _ in range(SAMPLE.max_tokens + 2):
            for row in engine.step():
                if not row.finished or row.request_id not in pending:
                    raise ValueError(f"unexpected result for {row.request_id}")
                pending.remove(row.request_id)
                results[row.request_id] = row
            if not pending:
                break
        if pending or engine.has_unfinished_requests() or engine.step():
            raise RuntimeError("worker did not drain the eight requests")
    rows = [results[p.prompt_id] for p in prompts]
    verify_steps(steps, tuple(ids), tuple(len(r.prompt_token_ids) for r in rows), first)
    return tuple(completion_from_output(row) for row in rows)


def main() -> int:
    """Compare every request against the first run, including the top-k scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--invariant", action="store_true", help="require exact replay")
    args = parser.parse_args()
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local checkpoint directory")
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_BATCH_INVARIANT=str(int(args.invariant)),
        VLLM_METAL_MULTIMODAL_MODE="text-only",
        HF_HUB_OFFLINE="1",
        # The eight prompts fit in one step. Bound the KV pool for this small model.
        MBI_VLLM_MAX_MODEL_LEN="512",
        MBI_VLLM_MAX_NUM_BATCHED_TOKENS="512",
        MBI_VLLM_KV_CACHE_MEMORY_BYTES=str(64 * 1024**2),
    )
    prompts = load_prompts(repo_prompts_path())[: max(WIDTHS)]
    changed = False
    with (
        invariant.use_invariant() if args.invariant else nullcontext(),
        closing(VllmMetalBackend(str(args.model.resolve()))) as backend,
    ):
        backend.prepare(len(prompts), SAMPLE)
        ops = backend.invariant_manifest().swapped_ops
        if args.invariant and not ops:
            raise RuntimeError("worker did not confirm invariant operations")
        print("Worker", ", ".join(ops) or "stock")
        engine = backend._engine().llm_engine
        reference = _batch_key(replay(engine, prompts, WIDTHS[0]))
        print(f"Reference starts with {WIDTHS[0]} request")
        for first in WIDTHS[1:]:
            current = _batch_key(replay(engine, prompts, first))
            tokens, other = [], []
            for prompt, left, right in zip(prompts, reference, current, strict=True):
                if left[0].token_ids != right[0].token_ids:
                    tokens.append(prompt.prompt_id)
                elif left != right:
                    other.append(prompt.prompt_id)
            print(f"First {first}   token changes {tokens}   other changes {other}")
            changed |= bool(tokens or other)
    return 3 if changed and args.invariant else 0


if __name__ == "__main__":
    raise SystemExit(main())
