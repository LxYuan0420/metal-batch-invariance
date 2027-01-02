"""Adapter for mlx-lm batch_generate.

MLX-LM's batch_generate returns only the chosen logprob, so regular runs
leave partial KL empty. The lower-level BatchGenerator exposes full vectors
for the parity probe. Both paths use the same tokenizer, batch size and
sampler options. CI uses a tiny local checkpoint.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager, nullcontext
from typing import Any, Protocol, cast

from mbi import invariant
from mbi.backends import mlx_sampling
from mbi.backends.base import batch_size
from mbi.backends.mlx_unpad import SoloQMM, unpadded_attention
from mbi.invariant.ops import ProjectionPlan
from mbi.manifest import InvariantManifest
from mbi.types import Completion, Sampling

PREFILL_STEP_SIZE = 2048  # mlx-lm's default maximum tokens per row in a prefill step.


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
        self._arm: tuple[str, ...] = ()
        self._solo_qmm: SoloQMM | None = None
        self._sampling_binding = mlx_sampling.bind(self)

    @contextmanager
    def _generation(self, encoded: list[list[int]]) -> Generator[None]:
        """Apply the same model-local plan to timed and recorded batches."""
        if self._solo_qmm is not None:
            self._solo_qmm.prepare(encoded)
        plan = self._projections
        with (
            plan.generation() if plan is not None and (self._arm or plan.active) else nullcontext(),
            unpadded_attention(encoded, self.projections().attention_module)
            if "unpad" in self._arm
            else nullcontext(),
        ):
            yield

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        model, tokenizer, encoded = self.generation_inputs(prompts)
        with self._generation(encoded):
            response = _batch_generate(model, tokenizer, encoded, sampling)
        return completions_from_batch(
            getattr(response, "token_ids", None),
            getattr(response, "logprobs", None),
            getattr(response, "texts", None),
        )

    def generate_timed(
        self, prompts: list[str], *, sampling: Sampling, on_first_token: Callable[[], None]
    ) -> tuple[Completion, ...]:
        """Notify once when the batch emits its first output token; an all-stop batch emits none."""
        model, tokenizer, encoded = self.generation_inputs(prompts)
        ids: list[list[int]] = [[] for _ in encoded]
        scores: list[list[float]] = [[] for _ in encoded]
        first_token_pending = True
        with (
            self._generation(encoded),
            closing(generation_steps(model, tokenizer, encoded, sampling)) as steps,
        ):
            for row, token, logprobs in steps:
                if first_token_pending:
                    on_first_token()
                    first_token_pending = False
                ids[row].append(token)
                scores[row].append(logprobs[token].item())
        return completions_from_batch(ids, scores, [tokenizer.decode(row) for row in ids])

    def generation_inputs(
        self, prompts: list[str]
    ) -> tuple[object, _BatchTokenizer, list[list[int]]]:
        """Require rows that can start decoding together on this checkpoint."""
        batch_size(prompts)
        model, tokenizer, encoded = self.prefill_inputs(prompts)
        # BatchGenerator begins decoding a row as soon as its prefill completes.
        # Its last prompt token is processed separately on the first decode forward.
        prefill_steps = {len(range(0, len(ids) - 1, PREFILL_STEP_SIZE)) for ids in encoded}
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

    def _projection_ops(self, names: tuple[str, ...]) -> tuple[str, ...]:
        # Llama's rotating caches can drop keys before attention sees the prompt.
        if (
            "unpad" in names
            and self.projections().attention_module == "mlx_lm.models.llama"
            and "sliding_attention" in cast(Any, self._loaded()[0]).args.layer_types
        ):
            raise ValueError("unpad requires full attention without a sliding window")
        return tuple("qmm" if name == "solo_qmm" else name for name in names if name != "unpad")

    def select_ops(self, requested: tuple[str, ...]) -> tuple[str, ...]:
        """Discover projections and supported expert blocks. Keep attention opt-in."""
        plan = self.projections()
        projections = self._projection_ops(requested)
        if not requested:
            return plan.select(plan.available)
        if projections:
            plan.select(projections)
        return requested

    @contextmanager
    def use_ops(self, names: tuple[str, ...]) -> Generator[None]:
        """Activate one offline operator selection for measurement or replay."""
        if self._arm:
            raise ValueError("an MLX-LM ablation is already active")
        plan = self.projections()
        projections = self._projection_ops(names)
        solo = SoloQMM() if "solo_qmm" in names else None
        with plan.use(projections, qmm_override=solo):
            self._arm, self._solo_qmm = names, solo
            try:
                yield
            finally:
                self._arm, self._solo_qmm = (), None

    def invariant_manifest(self) -> InvariantManifest:
        active = self._arm or (self._projections.active if self._projections is not None else ())
        if active:
            return InvariantManifest(True, tuple(f"mlx_lm.{op}" for op in active))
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


def generation_steps(
    model: object, tokenizer: _BatchTokenizer, encoded: list[list[int]], sampling: Sampling
) -> Generator[tuple[int, int, Any], None, None]:
    """Yield original row, emitted token and its full MLX-LM logprob vector.

    The public BatchGenerator exposes each distribution before batch_generate
    reduces it to the chosen score. Its active rows can change after a stop.
    """
    generator_type = importlib.import_module("mlx_lm.generate").BatchGenerator
    with closing(
        generator_type(
            model,
            stop_tokens=[[token] for token in tokenizer.eos_token_ids],
            **_batch_options(len(encoded)),
        )
    ) as generator:
        uids = generator.insert(encoded, [sampling.max_tokens] * len(encoded))
        positions = {uid: row for row, uid in enumerate(uids)}
        while responses := generator.next_generated():
            for response in responses:
                if response.finish_reason != "stop":
                    yield positions[response.uid], response.token, response.logprobs


def _batch_options(size: int) -> dict[str, object]:
    """Share physical scheduling and greedy-sampling options across both generation APIs."""
    return {
        "completion_batch_size": size,
        "prefill_batch_size": size,
        "prefill_step_size": PREFILL_STEP_SIZE,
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
