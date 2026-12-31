"""Compare four full-sequence schedules against one unchanged MLX-LM decode."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from contextlib import closing
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from examples.rl_parity import check_score_size
from mbi import invariant
from mbi.backends.mlx_lm import MlxLmBackend, generation_steps
from mbi.prompts import parse_prompts, repo_prompts_path
from mbi.rl.forward import teacher_scores
from mbi.types import Prompt, Sampling

_ARMS = {
    "stock": (False, False),
    "projection": (True, False),
    "attention": (False, True),
    "combined": (True, True),
}


def measure(backend: MlxLmBackend, prompt: Prompt, sampling: Sampling) -> dict[str, Any]:
    """Keep one prompt's distributions on device and save only IDs, scores and counts."""
    mx = import_module("mlx.core")
    model, tokenizer, encoded = backend.generation_inputs([prompt.text])
    plan = backend.projections()
    if plan.active or invariant.is_enabled():
        raise ValueError("teacher comparison requires a stock sampler")
    check_score_size(encoded, sampling, cast(Any, model).args.vocab_size)
    with closing(generation_steps(model, tokenizer, encoded, sampling)) as steps:
        sampled = [(token, scores) for _, token, scores in steps]
    ids = [token for token, _ in sampled]
    arms: dict[str, Any] = {}
    if not ids:
        arms = {name: {"chosen": [], "exact_vectors": 0} for name in _ARMS}
        return {"prompt_id": prompt.prompt_id, "token_ids": [], "sampler": [], "arms": arms}
    reference = mx.stack([scores for _, scores in sampled])
    index = mx.arange(len(ids)), mx.array(ids)
    if not mx.all(mx.isfinite(reference)).item():
        raise ValueError("sampler returned non-finite scores")
    for name, (projection, attention) in _ARMS.items():
        scores = teacher_scores(
            model, plan, encoded[0], ids, projection=projection, attention=attention
        )
        if scores.shape != reference.shape or scores.dtype != reference.dtype:
            raise ValueError("teacher and sampler score layouts differ")
        if not mx.all(mx.isfinite(scores)).item():
            raise ValueError(f"{name} returned non-finite scores")
        equal = mx.all(reference.view(mx.uint8) == scores.view(mx.uint8), axis=-1)
        arms[name] = {"chosen": scores[index].tolist(), "exact_vectors": mx.sum(equal).item()}
    return {
        "prompt_id": prompt.prompt_id,
        "token_ids": ids,
        "sampler": reference[index].tolist(),
        "arms": arms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="affine quantized Qwen2 checkpoint")
    parser.add_argument("--out", required=True, type=Path, help="compressed .json.gz measurements")
    args = parser.parse_args()
    if args.out.suffixes[-2:] != [".json", ".gz"]:
        parser.error("--out must end in .json.gz")
    corpus = repo_prompts_path()
    payload = corpus.read_bytes()
    prompts = parse_prompts(payload, corpus)
    sampling = Sampling(max_tokens=64)
    mx = import_module("mlx.core")
    with closing(MlxLmBackend(args.model)) as backend:
        rows = [measure(backend, prompt, sampling) for prompt in prompts]
    total = sum(len(row["token_ids"]) for row in rows)
    if not total:
        raise ValueError("all prompts stopped before emitting a token")
    result = {
        "model": Path(args.model).name if Path(args.model).is_dir() else args.model,
        "device": mx.device_info()["device_name"],
        "versions": {name: metadata.version(name) for name in ("mlx", "mlx-lm")},
        "prompts_sha256": hashlib.sha256(payload).hexdigest(),
        "max_tokens": sampling.max_tokens,
        "rows": rows,
    }
    compressed = gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        staged = Path(directory) / args.out.name
        staged.write_bytes(compressed)
        staged.replace(args.out)
    for name in _ARMS:
        exact = sum(row["arms"][name]["exact_vectors"] for row in rows)
        print(f"{name}: {exact}/{total} exact vocabulary vectors")


if __name__ == "__main__":
    main()
