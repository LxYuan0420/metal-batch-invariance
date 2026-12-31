"""Records for one measured generation.

JSON is not part of this module. The store at the edge is the only serializer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


class PromptCategory(StrEnum):
    SHORT = "short"
    ARITHMETIC = "arithmetic"
    INSTRUCTION = "instruction"
    SHARED_PREFIX = "shared_prefix"
    LONG = "long"


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    index: int
    category: PromptCategory
    text: str

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("prompt index must be >= 0")
        if not self.prompt_id:
            raise ValueError("prompt id is empty")
        if not self.text:
            raise ValueError("prompt text is empty")


@dataclass(frozen=True)
class Sampling:
    """Greedy decoding. Temperature other than 0 is rejected."""

    temperature: float = 0.0
    max_tokens: int = 64
    top_logprobs: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.temperature != 0.0:
            raise ValueError("this harness decodes greedily; temperature must be 0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.top_logprobs < 1:
            raise ValueError("top_logprobs must be >= 1")


@dataclass(frozen=True)
class TokenLogprob:
    token_id: int
    logprob: float


@dataclass(frozen=True)
class ObservedCompletion:
    """A generated response and the probability observations available for its steps."""

    token_ids: tuple[int, ...]
    chosen_logprobs: tuple[float | None, ...]
    top_logprobs: tuple[tuple[TokenLogprob, ...], ...]
    text: str

    @property
    def output_count(self) -> int:
        return len(self.token_ids)

    @property
    def comparison_basis(self) -> Literal["token_ids", "token_pieces", "text"]:
        return "token_ids"

    @property
    def observed_tokens(self) -> tuple[int, ...] | tuple[str, ...]:
        return self.token_ids


@dataclass(frozen=True)
class Completion(ObservedCompletion):
    """Native backends report one chosen logprob for each generated token ID."""

    chosen_logprobs: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.token_ids) != len(self.chosen_logprobs):
            raise ValueError("token ids and chosen logprobs differ in length")
        if self.top_logprobs and len(self.top_logprobs) not in (0, len(self.token_ids)):
            raise ValueError("top logprobs must be empty or one step per token")


@dataclass(frozen=True)
class HttpCompletion(ObservedCompletion):
    """Preserve the evidence the endpoint returned without inventing model token IDs."""

    token_pieces: tuple[str, ...] | None = None
    text_token_count: int | None = None
    top_piece_logprobs: tuple[tuple[tuple[str, float], ...], ...] = ()

    def __post_init__(self) -> None:
        if self.text_token_count is not None:
            if self.text_token_count < 0 or self.token_pieces is not None or self.token_ids:
                raise ValueError("invalid token count or conflicting text-only evidence")
            if self.chosen_logprobs or self.top_logprobs or self.top_piece_logprobs:
                raise ValueError("text-only completions cannot contain token logprobs")
        if self.token_pieces is not None and self.token_ids:
            raise ValueError("the completion has two sources of token identity")
        if self.top_piece_logprobs and self.top_logprobs:
            raise ValueError("the completion has two sources of top logprobs")
        for values in (self.chosen_logprobs, self.top_logprobs, self.top_piece_logprobs):
            if values and len(values) != self.output_count:
                raise ValueError("HTTP logprob steps differ from the observed output length")

    @property
    def comparison_basis(self) -> Literal["token_ids", "token_pieces", "text"]:
        if self.text_token_count is not None:
            return "text"
        return "token_pieces" if self.token_pieces is not None else "token_ids"

    @property
    def observed_tokens(self) -> tuple[int, ...] | tuple[str, ...]:
        return self.token_ids if self.token_pieces is None else self.token_pieces

    @property
    def output_count(self) -> int:
        if self.text_token_count is not None:
            return self.text_token_count
        return len(self.observed_tokens)


@dataclass(frozen=True)
class RepeatControl:
    """Whole-batch and selected-row matches against the original call."""

    matches: int
    trials: int
    target_matches: int | None = None

    def __post_init__(self) -> None:
        if self.trials < 1 or not 0 <= self.matches <= self.trials:
            raise ValueError("repeat control requires 0 <= matches <= trials and trials >= 1")
        if (
            self.target_matches is not None
            and not self.matches <= self.target_matches <= self.trials
        ):
            raise ValueError("repeat control requires matches <= target_matches <= trials")


@dataclass(frozen=True)
class Generation:
    """One target prompt measured inside one batch."""

    prompt_id: str
    prompt_index: int
    slot: int
    batch_size: int
    completion: ObservedCompletion
    latency_s: float
    output_tokens: int
    prompt_tokens: int | None = None
    repeat_control: RepeatControl | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0 <= self.slot < self.batch_size:
            raise ValueError("slot is outside the batch")
        if self.output_tokens != self.completion.output_count:
            raise ValueError("output_tokens does not match the completion")
        if self.latency_s < 0:
            raise ValueError("latency must be >= 0")
