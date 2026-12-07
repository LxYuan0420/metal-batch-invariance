"""Adapter for mlx-lm batch_generate.

mlx-lm's public batch API returns the sampled token's logprob, not a top-k
distribution, so partial KL is empty for this backend. The rows are tokenized
here and passed with completion_batch_size equal to the batch so they can
share a step. Not executed against a downloaded model in CI.
"""

from __future__ import annotations

import importlib
import importlib.util
import math

from mbi.backends import mlx_sampling
from mbi.backends.base import batch_size
from mbi.types import Completion, Sampling

_PREFILL_STEP_SIZE = 2048  # mlx-lm's default maximum tokens per row in a prefill step.


class MlxLmBackend:
    name = "mlx-lm"

    def __init__(self, model: str) -> None:
        if not model:
            raise ValueError("mlx-lm requires a model id")
        if importlib.util.find_spec("mlx_lm") is None:
            raise RuntimeError("mlx-lm is not installed. This backend runs on Apple Silicon.")
        self.model_id = model
        self._model: object | None = None
        self._tokenizer: object | None = None
        self._sampling_binding = mlx_sampling.bind(self)

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        batch_size(prompts)
        model, tokenizer = self._loaded()
        encoded = [_encode(tokenizer, prompt) for prompt in prompts]
        # BatchGenerator begins decoding a row as soon as its prefill completes.
        # Its last prompt token is processed separately on the first decode forward.
        prefill_steps = {len(range(0, len(ids) - 1, _PREFILL_STEP_SIZE)) for ids in encoded}
        if len(prefill_steps) > 1:
            raise ValueError(
                "mlx-lm prompts need different numbers of prefill steps; "
                "these rows cannot start decoding in one batch"
            )
        response = _batch_generate(model, tokenizer, encoded, sampling)
        return completions_from_batch(
            getattr(response, "token_ids", None),
            getattr(response, "logprobs", None),
            getattr(response, "texts", None),
        )

    def close(self) -> None:
        self._sampling_binding()
        if self._model is None:
            return
        self._model = None
        self._tokenizer = None
        importlib.import_module("mlx.core").clear_cache()

    def prepare(self, batch_size: int, sampling: Sampling) -> None:
        """Load weights and the tokenizer before timing the first batch."""
        self._loaded()

    def _loaded(self) -> tuple[object, object]:
        if not self._sampling_binding.alive:
            self._sampling_binding = mlx_sampling.bind(self)
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        module = importlib.import_module("mlx_lm")
        load = getattr(module, "load", None)
        if not callable(load):
            raise RuntimeError("mlx_lm.load is missing")
        loaded = load(self.model_id)
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise RuntimeError("mlx_lm.load did not return model, tokenizer")
        self._model, self._tokenizer = loaded
        return self._model, self._tokenizer


def completions_from_batch(
    token_ids: object,
    logprobs: object,
    texts: object,
) -> tuple[Completion, ...]:
    ids = _rows_of_ints(token_ids, "token ids")
    lps = _rows_of_floats(logprobs, "logprobs")
    words = _row_of_strings(texts, "texts")
    if not (len(ids) == len(lps) == len(words)):
        raise ValueError("mlx-lm batch fields differ in length")
    rows: list[Completion] = []
    for tokens, values, text in zip(ids, lps, words, strict=True):
        if len(tokens) != len(values):
            raise ValueError("mlx-lm token ids and logprobs differ in length")
        rows.append(Completion(tokens, values, (), text))
    return tuple(rows)


def _rows_of_ints(value: object, name: str) -> list[tuple[int, ...]]:
    if not isinstance(value, list):
        raise ValueError(f"mlx-lm batch did not return {name}")
    rows: list[tuple[int, ...]] = []
    for row in value:
        if not isinstance(row, list):
            raise ValueError(f"mlx-lm {name} row is not a list")
        rows.append(tuple(int(item) for item in row))
    return rows


def _rows_of_floats(value: object, name: str) -> list[tuple[float, ...]]:
    if not isinstance(value, list):
        raise ValueError(f"mlx-lm batch did not return {name}")
    rows: list[tuple[float, ...]] = []
    for row in value:
        if not isinstance(row, list):
            raise ValueError(f"mlx-lm {name} row is not a list")
        values = tuple(float(item) for item in row)
        if not all(math.isfinite(item) for item in values):
            raise ValueError(f"mlx-lm returned a non-finite value in {name}")
        rows.append(values)
    return rows


def _row_of_strings(value: object, name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"mlx-lm batch did not return {name}")
    return [str(item) for item in value]


def _encode(tokenizer: object, prompt: str) -> list[int]:
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise RuntimeError("tokenizer has no encode")
    bos = getattr(tokenizer, "bos_token", None)
    raw = encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
    if not isinstance(raw, list):
        raise RuntimeError("tokenizer.encode did not return a list")
    if not raw:
        raise ValueError("mlx-lm cannot generate from an empty tokenized prompt")
    return [int(token) for token in raw]


def _batch_generate(
    model: object,
    tokenizer: object,
    prompts: list[list[int]],
    sampling: Sampling,
) -> object:
    module = importlib.import_module("mlx_lm")
    batch_generate = getattr(module, "batch_generate", None)
    if not callable(batch_generate):
        raise RuntimeError("mlx_lm.batch_generate is missing")
    return batch_generate(
        model,
        tokenizer,
        prompts,
        max_tokens=sampling.max_tokens,
        verbose=False,
        return_token_ids=True,
        return_logprobs=True,
        completion_batch_size=len(prompts),
        prefill_batch_size=len(prompts),
        prefill_step_size=_PREFILL_STEP_SIZE,
        **mlx_sampling.batch_options(),
    )
