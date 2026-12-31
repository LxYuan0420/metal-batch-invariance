"""Ask the same question alone and with seven neighbors on MLX-LM."""

from __future__ import annotations

import argparse
from array import array
from contextlib import closing
from importlib import import_module
from typing import Any, cast

from mbi.backends.mlx_lm import MlxLmBackend
from mbi.batch import assemble_batch
from mbi.metal_probe import metal_status
from mbi.metrics import first_divergence
from mbi.prompts import load_prompts, repo_prompts_path
from mbi.types import Completion, Sampling

_MODEL = "mlx-community/Qwen3.5-0.8B-4bit"
_REVISION = "da28692b5f139cb0ec58a356b437486b7dac7462"
_TARGET = 4  # p004 followed by p005 through p011 from the bundled corpus.
_BATCH_SIZE = 8
_OPS = ("solo_qmm", "unpad")


def difference(solo: Completion, batch: Completion) -> str:
    """Compare emitted IDs first, then the bits of their chosen logprobs."""
    index = first_divergence(solo.token_ids, batch.token_ids)
    if index is not None:
        return f"first difference at token {index + 1}"
    if not solo.token_ids:
        return "neither run emitted tokens"
    if array("d", solo.chosen_logprobs).tobytes() != array("d", batch.chosen_logprobs).tobytes():
        return "same tokens, different scores"
    return "same tokens and scores"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="replace the example question")
    parser.add_argument("--model", help=f"local checkpoint to use instead of {_MODEL}")
    args = parser.parse_args(argv)
    if args.question is not None and not args.question.strip():
        parser.error("the question cannot be blank")
    available, reason = metal_status()
    if not available:
        parser.error(f"run on Apple Silicon with the metal extra ({reason})")

    prompts = load_prompts(repo_prompts_path())
    question, *neighbors = assemble_batch(prompts, _TARGET, _BATCH_SIZE, 0)
    question = args.question or question
    print(f"Question: {question!r}")
    sampling = Sampling(max_tokens=16)
    model = args.model or import_module("huggingface_hub").snapshot_download(
        _MODEL, revision=_REVISION, allow_patterns=["*.json", "*.jinja", "*.safetensors"]
    )
    with closing(MlxLmBackend(model)) as backend:
        _, tokenizer, _ = backend.prefill_inputs(())
        batch = [
            cast(Any, tokenizer).apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for text in (question, *neighbors)
        ]
        solo = backend.generate(batch[:1], sampling=sampling)[0]
        print(f"Stock solo: {solo.text!r}")
        stock = backend.generate(batch, sampling=sampling)[0]
        print(f"Stock batch: {stock.text!r} ({difference(solo, stock)})")
        with backend.use_ops(_OPS):
            selected = backend.generate(batch, sampling=sampling)[0]
        print(f"{','.join(_OPS)} batch: {selected.text!r} ({difference(solo, selected)})")


if __name__ == "__main__":
    main()
