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
from collections.abc import Callable, Sequence
from contextlib import closing
from typing import Protocol, cast

from mbi import invariant
from mbi.backends import mlx_sampling
from mbi.backends.base import batch_size
from mbi.invariant.ops import ProjectionPlan
from mbi.manifest import InvariantManifest
from mbi.types import Completion, Sampling

_PREFILL_STEP_SIZE = 2048  # mlx-lm's default maximum tokens per row in a prefill step.


class _BatchTokenizer(Protocol):
    eos_token_ids: Sequence[int]

    def decode(self, tokens: list[int], /) -> str: ...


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
        self._projections: ProjectionPlan | None = None
        self._sampling_binding = mlx_sampling.bind(self)

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        model, tokenizer, encoded = self._prepare_inputs(prompts)
        response = _batch_generate(model, tokenizer, encoded, sampling)
        if self._projections is not None:
            self._projections.check_generation()
        return completions_from_batch(
            getattr(response, "token_ids", None),
            getattr(response, "logprobs", None),
            getattr(response, "texts", None),
        )

    def generate_timed(
        self, prompts: list[str], *, sampling: Sampling, on_first_token: Callable[[], None]
    ) -> tuple[Completion, ...]:
        """Notify once when the batch emits its first output token; an all-stop batch emits none."""
        model, tokenizer, encoded = self._prepare_inputs(prompts)
        # batch_generate returns after all rows finish. Its public BatchGenerator
        # exposes the same decode stream one step at a time, after token IDs reach the host.
        generator_type = importlib.import_module("mlx_lm.generate").BatchGenerator
        with closing(
            generator_type(
                model,
                stop_tokens=[[token] for token in tokenizer.eos_token_ids],
                **_batch_options(len(encoded)),
            )
        ) as generator:
            uids = generator.insert(encoded, [sampling.max_tokens] * len(encoded))
            tokens: dict[int, list[int]] = {uid: [] for uid in uids}
            logprobs: dict[int, list[float]] = {uid: [] for uid in uids}
            first_token_pending = True
            while responses := generator.next_generated():
                for response in responses:
                    if response.finish_reason == "stop":
                        continue
                    if first_token_pending:
                        on_first_token()
                        first_token_pending = False
                    tokens[response.uid].append(response.token)
                    logprobs[response.uid].append(response.logprobs[response.token].item())
        ids = [tokens[uid] for uid in uids]
        return completions_from_batch(
            ids, [logprobs[uid] for uid in uids], [tokenizer.decode(row) for row in ids]
        )

    def _prepare_inputs(
        self, prompts: list[str]
    ) -> tuple[object, _BatchTokenizer, list[list[int]]]:
        batch_size(prompts)
        model, tokenizer, encoded = self.prefill_inputs(prompts)
        # BatchGenerator begins decoding a row as soon as its prefill completes.
        # Its last prompt token is processed separately on the first decode forward.
        prefill_steps = {len(range(0, len(ids) - 1, _PREFILL_STEP_SIZE)) for ids in encoded}
        if len(prefill_steps) > 1:
            raise ValueError(
                "mlx-lm prompts need different numbers of prefill steps; "
                "these rows cannot start decoding in one batch"
            )
        return model, tokenizer, encoded

    def prefill_inputs(
        self, prompts: Sequence[str]
    ) -> tuple[object, _BatchTokenizer, list[list[int]]]:
        """Load the checkpoint and tokenize rows using the generation path's BOS policy."""
        model, tokenizer = self._loaded()
        return model, cast(_BatchTokenizer, tokenizer), [_encode(tokenizer, p) for p in prompts]

    def projections(self) -> ProjectionPlan:
        """Discover swap points on the same checkpoint used by batch_generate."""
        if self._projections is None:
            self._projections = ProjectionPlan(self._loaded()[0])
        return self._projections

    def invariant_manifest(self) -> InvariantManifest:
        if self._projections is not None and self._projections.active:
            return InvariantManifest(True, tuple(f"mlx_lm.{op}" for op in self._projections.active))
        return InvariantManifest(*invariant.snapshot())

    def close(self) -> None:
        self._projections = None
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


def _batch_options(size: int) -> dict[str, object]:
    """Share physical scheduling and greedy-sampling options across both generation APIs."""
    return {
        "completion_batch_size": size,
        "prefill_batch_size": size,
        "prefill_step_size": _PREFILL_STEP_SIZE,
        **mlx_sampling.batch_options(),
    }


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
        **_batch_options(len(prompts)),
    )
