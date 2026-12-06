"""Deterministic prompt set.

Texts are a pure function of the seed. `data/prompts.jsonl` is that function
at the default seed, and `data/prompts.sha256` is the hash of the file bytes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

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
    return Path(__file__).resolve().parents[1] / "data"


def repo_prompts_path() -> Path:
    return repo_data_dir() / "prompts.jsonl"
