"""Compare plain and speculative greedy decoding on a fixed Metal worker.

Run each method in a fresh process. See results/spec-decode-m2-max.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from mbi import invariant
from mbi.backends.vllm_metal import _admission_limits, _check_uncached, _open_engine, _vllm_symbols

BATCH = 8
OUTPUT_TOKENS = 24
DRAFT_TOKENS = 3
# Eight 32-token prompts fit together, including the speculative lookahead.
TOKEN_BUDGET = 320
MODEL_LIMIT = 192
CACHE_BYTES = 2 * 1024**3


def _prompts() -> list[list[int]]:
    # Repeat four-token phrases to give the n-gram proposer exact continuations.
    return [[1000 + i, 220, 2000 + i, 198] * 8 for i in range(BATCH)]


def _options(method: str, draft: Path | None) -> dict[str, Any]:
    if (method == "draft_model") != (draft is not None):
        raise ValueError("only draft_model takes and requires --draft")
    if method == "plain":
        return {}
    spec: dict[str, Any] = {"method": method, "num_speculative_tokens": DRAFT_TOKENS}
    if draft is None:
        spec.update(prompt_lookup_min=2, prompt_lookup_max=5)
    else:
        spec["model"] = str(draft.resolve(strict=True))
    return {"speculative_config": spec, "per_request_spec_decode_metrics": "detailed"}


def _record(output: Any, *, speculative: bool) -> dict[str, Any]:
    _check_uncached(output)
    (choice,) = output.outputs
    if len(choice.token_ids) != OUTPUT_TOKENS:
        raise ValueError("incomplete greedy output")
    digest = hashlib.sha256(json.dumps(list(choice.token_ids)).encode()).hexdigest()
    if not speculative:
        return {"digest": digest, "accepted": 0, "drafted": 0}
    metrics = choice.spec_decode_metrics
    if metrics is None:
        raise ValueError("missing speculative decoding metrics")
    counts = metrics.to_dict()
    accepted = counts["num_accepted_draft_tokens"]
    drafted = counts["num_draft_tokens"]
    if not 0 < accepted <= drafted:
        raise ValueError("probe requires accepted draft tokens")
    if sum(counts["per_step_drafted"]) != drafted:
        raise ValueError("incomplete per-step draft counts")
    return {
        "digest": digest,
        "accepted": accepted,
        "drafted": drafted,
        "drafts_per_step": counts["per_step_drafted"],
    }


def _cases(engine: Any, params: Any, *, speculative: bool) -> list[dict[str, Any]]:
    prompts = _prompts()
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    active, tokens = _admission_limits(scheduler)
    if min(active, scheduler.max_num_seqs) < BATCH or tokens < sum(map(len, prompts)):
        raise RuntimeError("scheduler cannot admit the full probe batch")
    cases = []
    for size in (1, BATCH):
        for start in range(0, BATCH, size):
            batch = prompts[start : start + size]
            requests = [{"prompt_token_ids": ids} for ids in batch]
            outputs = engine.generate(requests, params, use_tqdm=False)
            if [out.prompt_token_ids for out in outputs] != batch:
                raise ValueError("missing or reordered probe")
            for index, output in enumerate(outputs, start):
                record = _record(output, speculative=speculative)
                cases.append({"batch": size, "index": index, **record})
    return cases


def measure(target: Path, method: str, draft: Path | None) -> dict[str, Any]:
    """Capture the same eight requests individually and in one batch."""
    options = _options(method, draft)
    factory, sampling = _vllm_symbols()
    # On Metal even logprobs=0 makes the request ineligible for drafting.
    params = sampling(
        temperature=0, max_tokens=OUTPUT_TOKENS, seed=0, ignore_eos=True, detokenize=False
    )
    with invariant.use_invariant():
        engine, ops = _open_engine(
            factory,
            str(target.resolve(strict=True)),
            max_num_seqs=BATCH,
            max_model_len=MODEL_LIMIT,
            max_num_batched_tokens=TOKEN_BUDGET,
            kv_cache_memory_bytes=CACHE_BYTES,
            block_size=16,
            async_scheduling=False,
            skip_tokenizer_init=True,
            **options,
        )
        try:
            if set(ops) != {"vllm_metal.paged_decode", "vllm_metal.qmm_tile32"}:
                raise RuntimeError(f"expected fixed paged decode and 32-row QMM, got {ops}")
            return {"operations": ops, "cases": _cases(engine, params, speculative=bool(options))}
        finally:
            engine.llm_engine.engine_core.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--method", choices=("plain", "ngram", "draft_model"), required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(
        VLLM_BATCH_INVARIANT="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_METAL_SPEC_VERIFY_WINDOW="0",
        VLLM_METAL_MULTIMODAL_MODE="text-only",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
    )
    result = measure(args.target, args.method, args.draft)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump({args.method: result}, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
