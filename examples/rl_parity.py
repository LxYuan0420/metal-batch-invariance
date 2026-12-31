"""Compare MLX-LM decode with a full-sequence forward on the same token IDs.

Run from the checkout with the Metal extra installed:
    python -m examples.rl_parity --model PATH
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass
from importlib import import_module, metadata
from pathlib import Path
from statistics import median
from typing import Any, Protocol, cast

import numpy as np
from examples.rl_metrics import ParityMetrics, compare_scores
from mbi import invariant
from mbi.backends import mlx_sampling
from mbi.backends.mlx_lm import MlxLmBackend, generation_steps
from mbi.invariant.sampling import greedy_sample
from mbi.prompts import file_sha256, load_prompts, repo_prompts_path
from mbi.types import Sampling

# Cap any one full-vocabulary float32 tensor at 256 MiB, excluding model weights.
_MAX_SCORE_ELEMENTS = 256 * 1024**2 // np.dtype(np.float32).itemsize


class _ModelArgs(Protocol):
    vocab_size: int


class _CausalModel(Protocol):
    args: _ModelArgs

    def __call__(self, tokens: Any, /) -> Any: ...


@dataclass(frozen=True)
class Measurement:
    """One on-policy comparison. Timings exclude host conversion and KL."""

    operations: tuple[str, ...]
    score_dtype: str
    prompt_lengths: tuple[int, ...]
    token_ids: list[list[int]]
    sample_seconds: float
    forward_seconds: float
    metrics: ParityMetrics


def teacher_inputs(
    prompts: list[list[int]], emitted: list[list[int]]
) -> tuple[list[list[int]], list[slice]]:
    """Align each nonempty prompt's final token with the first prediction in its row."""
    rows = []
    spans = []
    for prompt, tokens in zip(prompts, emitted, strict=True):
        rows.append(prompt + tokens[:-1])
        start = len(prompt) - 1
        spans.append(slice(start, start + len(tokens)))
    width = max(map(len, rows))
    # Right padding cannot affect an earlier causal position. Never score it.
    return [row + [0] * (width - len(row)) for row in rows], spans


def check_score_size(encoded: list[list[int]], sampling: Sampling, vocab_size: int) -> None:
    """Keep a single full-vocabulary score tensor within the experiment's limit."""
    width = max(map(len, encoded)) + sampling.max_tokens - 1
    if len(encoded) * width * vocab_size > _MAX_SCORE_ELEMENTS:
        raise ValueError("full vocabulary tensor exceeds 256 MiB, reduce batch size or max tokens")


def measure(
    backend: MlxLmBackend, prompts: list[str], sampling: Sampling, *, enabled: bool
) -> Measurement:
    """Compare the actual sampler output with an uncached teacher-forced pass."""
    mx = import_module("mlx.core")
    checkpoint, tokenizer, encoded = backend.generation_inputs(prompts)
    model = cast(_CausalModel, checkpoint)
    check_score_size(encoded, sampling, model.args.vocab_size)
    if invariant.is_enabled():
        raise ValueError("start the parity comparison outside any active invariant scope")
    tokens: list[list[int]] = [[] for _ in encoded]
    scores: list[list[Any]] = [[] for _ in encoded]
    with invariant.use_invariant() if enabled else nullcontext(()) as operations:
        if enabled and operations != (mlx_sampling.OPERATION,):
            raise ValueError(f"expected only MLX-LM greedy sampling, found {operations}")
        mx.synchronize()
        start = time.perf_counter()
        with closing(generation_steps(model, tokenizer, encoded, sampling)) as steps:
            for row, token, logprobs in steps:
                tokens[row].append(token)
                scores[row].append(logprobs)
        if not any(tokens):
            raise ValueError("all requests stopped before emitting a token")
        sampled = mx.stack([vector for row in scores for vector in row])
        mx.eval(sampled)
        mx.synchronize()
        sampled_at = time.perf_counter()

        rows, spans = teacher_inputs(encoded, tokens)
        logits = model(mx.array(rows))
        aligned = mx.concatenate([logits[i, span] for i, span in enumerate(spans) if tokens[i]])
        # Apply the same score precision and normalization as MLX-LM GenerationBatch.
        if enabled:
            aligned = greedy_sample(aligned).centered_logits
        trainer = aligned - mx.logsumexp(aligned, axis=-1, keepdims=True)
        mx.eval(trainer)
        mx.synchronize()
        finished = time.perf_counter()
    if sampled.dtype != trainer.dtype:
        raise ValueError(f"score dtype mismatch: {sampled.dtype} vs {trainer.dtype}")
    metrics = compare_scores(
        [token for row in tokens for token in row],
        np.asarray(sampled.astype(mx.float32)),
        np.asarray(trainer.astype(mx.float32)),
    )
    return Measurement(
        operations,
        str(sampled.dtype).removeprefix("mlx.core."),
        tuple(map(len, encoded)),
        tokens,
        sampled_at - start,
        finished - sampled_at,
        metrics,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="MLX-LM checkpoint with args.vocab_size")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    source = repo_prompts_path()
    corpus = load_prompts(source)
    if not 1 <= args.batch_size <= len(corpus) or args.max_tokens < 1:
        parser.error(f"use 1..{len(corpus)} prompts and a positive token count")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    sampling = Sampling(max_tokens=args.max_tokens)
    prompts = [p.text for p in corpus[: args.batch_size]]
    with closing(MlxLmBackend(args.model)) as backend:
        runs: dict[str, list[Measurement]] = {"off": [], "on": []}
        # Warm both paths before alternating their order to reduce timing bias.
        for trial in range(args.repeats + 1):
            for label in runs if trial % 2 else reversed(runs):
                run = measure(backend, prompts, sampling, enabled=label == "on")
                if trial:
                    runs[label].append(run)
    measurements = {}
    for label, samples in runs.items():
        first = samples[0]
        if any(s.token_ids != first.token_ids or s.metrics != first.metrics for s in samples):
            raise RuntimeError(f"{label}: generated IDs or parity metrics changed between repeats")
        measurements[label] = {
            "operations": first.operations,
            "score_dtype": first.score_dtype,
            "prompt_lengths": first.prompt_lengths,
            "emitted_lengths": [len(row) for row in first.token_ids],
            "metrics": asdict(first.metrics),
            "median_sample_seconds": median(s.sample_seconds for s in samples),
            "median_forward_seconds": median(s.forward_seconds for s in samples),
        }
    report = {
        "model": args.model,
        "device": import_module("mlx.core").device_info()["device_name"],
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repeats": args.repeats,
        "same_token_ids": runs["off"][0].token_ids == runs["on"][0].token_ids,
        "prompts_sha256": file_sha256(source),
        "max_tokens": sampling.max_tokens,
        "versions": {name: metadata.version(name) for name in ("mlx", "mlx-lm", "numpy")},
        "measurements": measurements,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
