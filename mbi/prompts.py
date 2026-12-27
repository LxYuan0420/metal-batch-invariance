"""Deterministic prompt set.

Texts are a pure function of the seed. `data/prompts.jsonl` is that function
at the default seed, and `data/prompts.sha256` is the hash of the file bytes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mbi.types import Prompt, PromptCategory

PROMPT_SEED = 20260315
PROMPT_COUNT = 100

_SHORT = (
    "The capital of France is",
    "Water boils at a temperature of",
    "One plus one equals",
    "The largest planet in the solar system is",
    "A triangle has how many sides:",
    "The chemical symbol for gold is",
    "Light travels fastest through",
    "The author of Pride and Prejudice is",
    "Photosynthesis produces",
    "The Pacific Ocean is",
)
_TASKS = (
    "Name three prime numbers greater than ten.",
    "Give a one-sentence definition of a hash table.",
    "List the colors in a rainbow in order.",
    "Explain what a stack does, in one sentence.",
    "Write a haiku about a quiet harbor.",
    "State the Pythagorean theorem.",
    "Name the four seasons.",
    "Describe a binary search in one sentence.",
    "What is the boiling point of water in Celsius?",
    "Translate 'good morning' into French.",
)
_WORDS = (
    "amber",
    "bridge",
    "cedar",
    "drift",
    "ember",
    "field",
    "grain",
    "harbor",
    "ink",
    "juniper",
    "keel",
    "lantern",
    "marble",
    "north",
    "orchard",
    "paper",
    "quartz",
    "river",
    "signal",
    "timber",
    "umbrella",
    "valley",
    "window",
    "yarn",
)
_SHARED_PREFIX = "The following notes were taken during a single afternoon in a quiet library. "


def lcg(seed: int) -> Iterator[int]:
    """Numerical Recipes LCG. The sequence does not depend on the Python version."""
    state = seed & 0xFFFFFFFF
    while True:
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        yield state


def build_prompts(count: int = PROMPT_COUNT, seed: int = PROMPT_SEED) -> tuple[Prompt, ...]:
    if count < 1:
        raise ValueError("prompt count must be >= 1")
    rng = lcg(seed)
    prompts: list[Prompt] = []
    for index in range(count):
        kind = next(rng) % 5
        category, text = _render(index, kind, rng)
        prompts.append(Prompt(f"p{index:03d}", index, category, text))
    return tuple(prompts)


def _render(index: int, kind: int, rng: Iterator[int]) -> tuple[PromptCategory, str]:
    if kind == 0:
        return PromptCategory.SHORT, f"{_SHORT[index % len(_SHORT)]} Answer #{index}."
    if kind == 1:
        left = (index * 3) % 50
        right = (index * 7) % 20
        text = f"Compute {left} + {right} * 2. Reply with the number only."
        return PromptCategory.ARITHMETIC, text
    if kind == 2:
        return PromptCategory.INSTRUCTION, f"Prompt {index}. {_TASKS[index % len(_TASKS)]}"
    if kind == 3:
        stem = _SHORT[index % len(_SHORT)]
        return PromptCategory.SHARED_PREFIX, f"{_SHARED_PREFIX}Question {index}: {stem}"
    if kind == 4:
        draw = next(rng) % 40 + 60
        words = " ".join(_WORDS[next(rng) % len(_WORDS)] for _ in range(draw))
        return PromptCategory.LONG, f"Read the list and repeat the last word only. {words}"
    raise ValueError(f"unknown prompt kind {kind}")


def dumps_prompts(prompts: tuple[Prompt, ...] | list[Prompt]) -> str:
    lines = [
        json.dumps(
            {
                "prompt_id": prompt.prompt_id,
                "index": prompt.index,
                "category": prompt.category.value,
                "text": prompt.text,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for prompt in prompts
    ]
    return "\n".join(lines) + "\n"


def load_prompts(path: Path) -> tuple[Prompt, ...]:
    prompts: list[Prompt] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ValueError(f"{path}:{line_no} is not an object")
        prompts.append(
            Prompt(
                prompt_id=str(raw["prompt_id"]),
                index=int(raw["index"]),
                category=PromptCategory(str(raw["category"])),
                text=str(raw["text"]),
            )
        )
    return tuple(prompts)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_data_dir() -> Path:
    """Locate the bundled wheel data or the canonical data directory in a checkout."""
    package = Path(__file__).resolve().parent
    bundled = package / "data"
    return bundled if bundled.is_dir() else package.parent / "data"


def repo_prompts_path() -> Path:
    return repo_data_dir() / "prompts.jsonl"


def build_bucket_prompts(
    target_tokens: int, count: int, *, tokenizer: Any = None
) -> tuple[Prompt, ...]:
    """Build exact-length prompts. The fake backend uses whitespace as its token unit."""
    if target_tokens < 1:
        raise ValueError("target_tokens must be positive")
    prompts = []
    for prompt in build_prompts(count):
        # Different leading words keep short buckets distinct as well.
        stem = f"{_WORDS[prompt.index % len(_WORDS)]} {prompt.text}"
        if tokenizer is None:
            words = stem.split()
            text = " ".join((words * (target_tokens // len(words) + 1))[:target_tokens])
        else:
            text = _clip_tokens(stem, target_tokens, tokenizer)
        prompts.append(Prompt(prompt.prompt_id, prompt.index, prompt.category, text))
    return tuple(prompts)


def _clip_tokens(stem: str, target: int, tokenizer: Any) -> str:
    raw = tokenizer.encode(stem, add_special_tokens=False)
    payload = target - (len(tokenizer.encode(stem)) - len(raw))
    if not raw or payload < 1:
        raise ValueError(f"cannot fit prompt text and special tokens in a {target}-token bucket")
    # A space-prefixed repetition may use fewer BPE tokens than the first stem.
    repeats = payload // len(raw) + 2
    while True:
        source = " ".join([stem] * repeats)
        encoded = tokenizer(
            source, add_special_tokens=False, return_offsets_mapping=tokenizer.is_fast
        )
        if len(encoded["input_ids"]) >= payload:
            break
        if repeats >= payload + 1:
            raise ValueError(f"tokenizer produced too few tokens for a {target}-token bucket")
        repeats = min(repeats * 2, payload + 1)
    if tokenizer.is_fast:
        end = encoded["offset_mapping"][payload - 1][1]
        text = source[:end]
    else:
        text = tokenizer.decode(encoded["input_ids"][:payload], clean_up_tokenization_spaces=False)
    if len(tokenizer.encode(text)) != target:
        raise ValueError(f"prompt text does not round-trip to exactly {target} tokens")
    return text
