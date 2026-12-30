"""Compare one greedy request alone and with arrivals during chunked prefill and decode.

Run in a fresh process with a local Qwen2.5-0.5B-Instruct 4-bit checkpoint:
    python -m examples.staggered --model PATH --out runs/staggered.jsonl
Replay one failure with --seed N --scenarios 1 and a new output path.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import sys
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mbi import invariant
from mbi.backends.vllm_metal import _open_engine
from mbi.manifest import apple_chip, installed_packages
from mbi.prompts import file_sha256

BUDGETS = (16, 32, 48)
MODEL_LIMIT = 128
# Allow two minutes for model startup and a minute per paired probe on slower Macs.
STARTUP_SECONDS = 120
SECONDS_PER_CASE = 60
# A 12-token probe outlives both neighbors, including a late two-chunk prefill.
PROBE_OUTPUT = 12
# Use ordinary IDs in the shared text vocabulary. No tokenizer or chat template.
TOKEN_RANGE = range(256, 32000)


@dataclass(frozen=True)
class Request:
    name: str
    arrival: int
    tokens: tuple[int, ...]
    output: int


def scenario(seed: int) -> tuple[int, tuple[Request, ...]]:
    """Generate a self-contained case. Arrivals are zero-based scheduler steps."""
    rng = random.Random(seed)
    budget = BUDGETS[seed % len(BUDGETS)]

    def prompt(low: int, high: int) -> tuple[int, ...]:
        return tuple(rng.choice(TOKEN_RANGE) for _ in range(rng.randint(low, high)))

    # The first neighbor takes part of the target's initial token budget. The
    # second consumes at least two steps even if admitted as soon as it arrives.
    return budget, (
        Request("early", 0, prompt(2, budget - 2), rng.randint(2, 3)),
        Request("probe", 0, prompt(budget + 1, 2 * budget - 1), PROBE_OUTPUT),
        Request("late", rng.randint(3, 5), prompt(budget, 2 * budget - 2), rng.randint(2, 4)),
    )


@dataclass(frozen=True)
class Step:
    """Work observed at the paged forward boundary, keyed by external request name."""

    prefill: dict[str, int]
    decode: tuple[str, ...]


def verify_layout(requests: tuple[Request, ...], steps: list[Step], budget: int) -> None:
    """Reject serial execution, incomplete work and ineffective chunk settings."""
    for step in steps:
        if sum(step.prefill.values()) + len(step.decode) > budget:
            raise ValueError("worker exceeded the selected token budget")
    for request in requests:
        sizes = [s.prefill[request.name] for s in steps if request.name in s.prefill]
        # The final prompt chunk produces the first output token.
        decoded = sum(request.name in s.decode for s in steps)
        if sum(sizes) != len(request.tokens) or decoded != request.output - 1:
            raise ValueError(f"incomplete worker trace for {request.name}")
    if len(requests) == 1:
        if steps[0].prefill["probe"] != budget:
            raise ValueError("solo prefill did not exercise the requested chunk size")
        return
    if steps[0].prefill.keys() != {"early", "probe"}:
        raise ValueError("missing shared initial prefill")
    if not any("early" in s.decode and "probe" in s.prefill for s in steps):
        raise ValueError("early request never decoded during probe prefill")
    if sum("probe" in s.decode and "late" in s.prefill for s in steps) < 2:
        raise ValueError("late prefill did not span two probe decode steps")
    if not any(set(s.decode) == {"probe", "late"} for s in steps):
        raise ValueError("late request never decoded with the probe")
    if steps[-1] != Step({}, ("probe",)):
        raise ValueError("probe did not finish alone")


def generate(engine: Any, requests: tuple[Request, ...], tag: str) -> tuple[list[int], list[Step]]:
    """Submit at step boundaries and drain the entire batch, including the neighbors."""
    vllm = import_module("vllm")
    tokens_input = import_module("vllm.inputs").tokens_input
    final = import_module("vllm.sampling_params").RequestOutputKind.FINAL_ONLY
    runner = import_module("vllm_metal.v1.model_runner").MetalModelRunner
    forward = runner._start_paged_forward
    steps: list[Step] = []
    names: dict[str, str] = {}
    pending: dict[str, Request] = {}
    output: list[int] = []

    def observe(worker: Any, batch: Any, prefill: Any, decode: Any, scheduler_output: Any) -> None:
        steps.append(
            Step(
                {names[p.req_id]: len(p.token_ids) for p in prefill},
                tuple(names[rid] for rid, _ in decode),
            )
        )
        forward(worker, batch, prefill, decode, scheduler_output)

    # The 0.34 worker does not expose per-request chunk sizes in its metrics.
    # Observe the actual packed rows until that information is public.
    limit = max(r.arrival for r in requests) + sum(len(r.tokens) + r.output for r in requests)
    with patch.object(runner, "_start_paged_forward", observe):
        for index in range(limit):
            for r in requests:
                if r.arrival != index:
                    continue
                key = f"{tag}-{r.name}"
                params = vllm.SamplingParams(
                    temperature=0,
                    seed=0,
                    max_tokens=r.output,
                    ignore_eos=True,
                    detokenize=False,
                    output_kind=final,
                )
                internal = engine.add_request(key, tokens_input(list(r.tokens)), params)
                names[internal] = r.name
                pending[key] = r
            for result in engine.step():
                request = pending.pop(result.request_id)
                ids = list(result.outputs[0].token_ids)
                if not result.finished or len(ids) != request.output:
                    raise ValueError(f"unexpected completion for {result.request_id}")
                if request.name == "probe":
                    output = ids
            if not pending and len(names) == len(requests):
                break
        else:
            raise RuntimeError(f"{tag} exceeded {limit} engine steps")
        # Forward finished IDs to the worker before the next independent run.
        if engine.has_unfinished_requests() or engine.step():
            raise RuntimeError(f"{tag} left pending requests")
    return output, steps


def run_group(model: Path, budget: int, seeds: range, out: Path) -> None:
    """Use one fresh engine per budget, with synchronous steps in this process."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        VLLM_BATCH_INVARIANT="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_METAL_BACKEND="mlx",
        VLLM_METAL_MULTIMODAL_MODE="text-only",
        VLLM_MLX_DEVICE="gpu",
        VLLM_NO_USAGE_STATS="1",
    )
    llm = import_module("vllm").LLM
    with ExitStack() as cleanup:
        invariant.init_batch_invariance()
        cleanup.callback(invariant.disable)
        worker, ops = _open_engine(
            llm,
            str(model),
            max_num_seqs=2,
            max_model_len=MODEL_LIMIT,
            max_num_batched_tokens=budget,
            block_size=16,
            num_gpu_blocks_override=32,
            async_scheduling=False,
            enable_chunked_prefill=True,
            skip_tokenizer_init=True,
        )
        engine = worker.llm_engine
        cleanup.callback(engine.engine_core.shutdown)
        config = engine.vllm_config.scheduler_config
        if not config.enable_chunked_prefill or config.max_num_batched_tokens != budget:
            raise RuntimeError("engine changed the requested chunking configuration")
        if set(ops) != {"vllm_metal.qmm_tile32", "vllm_metal.paged_decode"}:
            raise RuntimeError(f"unexpected worker bindings: {ops}")
        runtime = {
            "chip": apple_chip(),
            "checkpoint": model.name,
            "config_sha256": file_sha256(model / "config.json"),
            "first_worker_seed": seeds.start,
            "packages": {k: asdict(v) for k, v in installed_packages().items()},
            "operators": ops,
            "max_num_batched_tokens": budget,
        }
        stream = cleanup.enter_context(out.open("a", encoding="utf-8"))
        for seed in seeds:
            print(f"budget={budget} seed={seed}", file=sys.stderr, flush=True)
            _, requests = scenario(seed)
            probe = (requests[1],)
            solo, alone = generate(engine, probe, f"{seed}-solo")
            mixed, together = generate(engine, requests, f"{seed}-mixed")
            verify_layout(probe, alone, budget)
            verify_layout(requests, together, budget)
            record = {
                **runtime,
                "seed": seed,
                "requests": [asdict(r) for r in requests],
                "solo_steps": [asdict(s) for s in alone],
                "mixed_steps": [asdict(s) for s in together],
                "solo": solo,
                "mixed": mixed,
            }
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def failed_seeds(path: Path, expected: range) -> list[int]:
    """Require one comparison per seed, regardless of the order of chunk budgets."""
    failures = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            seed = row["seed"]
            if seed in seen or seed not in expected:
                raise ValueError(f"unexpected or duplicate seed {seed}")
            seen.add(seed)
            if row["solo"] != row["mixed"]:
                failures.append(seed)
    if len(seen) != len(expected):
        raise ValueError("missing scenario seeds")
    return sorted(failures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenarios", type=int, default=200)
    args = parser.parse_args()
    if args.seed < 0 or args.scenarios < 1:
        parser.error("seed must be nonnegative and scenarios must be positive")
    if not (args.model / "config.json").is_file():
        parser.error("expected a local 4-bit checkpoint directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.touch(exist_ok=False)
    context = multiprocessing.get_context("spawn")
    for offset in range(min(args.scenarios, len(BUDGETS))):
        first = args.seed + offset
        seeds = range(first, args.seed + args.scenarios, len(BUDGETS))
        budget = BUDGETS[first % len(BUDGETS)]
        process = context.Process(
            target=run_group, args=(args.model.resolve(), budget, seeds, args.out)
        )
        process.start()
        process.join(STARTUP_SECONDS + len(seeds) * SECONDS_PER_CASE)
        if process.is_alive():
            process.kill()
            process.join()
            raise SystemExit(f"worker timed out at budget {budget}")
        if process.exitcode:
            raise SystemExit(f"worker failed at budget {budget} (exit {process.exitcode})")

    failed = failed_seeds(args.out, range(args.seed, args.seed + args.scenarios))
    if failed:
        raise SystemExit(f"replay with --scenarios 1 and --seed from {failed}")
    print(f"{args.scenarios}/{args.scenarios} probes matched")


if __name__ == "__main__":
    main()
