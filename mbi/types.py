"""Records for one measured generation.

JSON is not part of this module. The store at the edge is the only serializer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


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
class Completion:
    token_ids: tuple[int, ...]
    chosen_logprobs: tuple[float, ...]
    top_logprobs: tuple[tuple[TokenLogprob, ...], ...]
    text: str

    def __post_init__(self) -> None:
        if len(self.token_ids) != len(self.chosen_logprobs):
            raise ValueError("token ids and chosen logprobs differ in length")
        if self.top_logprobs and len(self.top_logprobs) not in (0, len(self.token_ids)):
            raise ValueError("top logprobs must be empty or one step per token")


@dataclass(frozen=True)
class RepeatControl:
    """Additional identical-batch calls that matched the original generation bitwise."""

    matches: int
    trials: int

    def __post_init__(self) -> None:
        if self.trials < 1 or not 0 <= self.matches <= self.trials:
            raise ValueError("repeat control requires 0 <= matches <= trials and trials >= 1")


@dataclass(frozen=True)
class Generation:
    """One target prompt measured inside one batch."""

    prompt_id: str
    prompt_index: int
    slot: int
    batch_size: int
    completion: Completion
    latency_s: float
    output_tokens: int
    prompt_tokens: int | None = None
    repeat_control: RepeatControl | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0 <= self.slot < self.batch_size:
            raise ValueError("slot is outside the batch")
        if self.output_tokens != len(self.completion.token_ids):
            raise ValueError("output_tokens does not match the completion")
        if self.latency_s < 0:
            raise ValueError("latency must be >= 0")
