"""Place one prompt at a fixed slot inside a batch.

Filler order is a function of the target index and the prompt list. It does not
depend on the clock or on which kernel will run.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from mbi.types import Prompt


def parse_batch_sizes(text: str) -> tuple[int, ...]:
    return validate_batch_sizes(int(part) for part in text.split(",") if part.strip())


def validate_batch_sizes(values: Iterable[object]) -> tuple[int, ...]:
    """Preserve the requested order and reject duplicate or noninteger widths."""
    sizes: list[int] = []
    for value in values:
        if type(value) is not int or value < 1:
            raise ValueError("batch sizes must be positive integers")
        sizes.append(value)
    if not sizes:
        raise ValueError("batch sizes are empty")
    if len(set(sizes)) != len(sizes):
        raise ValueError("batch sizes must be unique")
    return tuple(sizes)


def validate_limit(value: object) -> int | None:
    """A missing target cap uses the full prompt corpus."""
    if value is not None:
        if type(value) is not int:
            raise ValueError("limit must be an integer or null")
        if value < 1:
            raise ValueError("--limit must be positive")
    return value


def slots_for(spec: str, batch_size: int) -> tuple[int, ...]:
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if batch_size == 1:
        return (0,)
    chosen: list[int] = []
    for part in spec.split(","):
        key = part.strip()
        if not key:
            continue
        if key == "mid":
            chosen.append(batch_size // 2)
        elif key == "last":
            chosen.append(batch_size - 1)
        else:
            chosen.append(int(key))
    unique = tuple(sorted(set(chosen)))
    if not unique:
        raise ValueError("slot spec is empty")
    if any(slot < 0 or slot >= batch_size for slot in unique):
        raise ValueError(f"slot out of range for batch size {batch_size}")
    return unique


def check_prompt_count(prompts: Sequence[Prompt], batch_size: int) -> None:
    """A batched target needs at least one other prompt, which can be reused."""
    if not prompts:
        raise ValueError("no prompts to run")
    if batch_size > 1 and len(prompts) < 2:
        raise ValueError("a batch larger than 1 needs a filler prompt")


def plan_batches(
    prompts: Sequence[Prompt],
    batch_sizes: Sequence[int],
    slot_spec: str,
    limit: int | None,
    repeat_control: int,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Resolve all physical placements before selecting model operations or generating."""
    if repeat_control < 0:
        raise ValueError("repeat_control must be nonnegative")
    validate_limit(limit)
    sizes = validate_batch_sizes(batch_sizes)
    check_prompt_count(prompts, max(sizes))
    return tuple((size, slots_for(slot_spec, size)) for size in sizes)


def assemble_batch(
    prompts: Sequence[Prompt],
    target_index: int,
    batch_size: int,
    slot: int,
) -> tuple[str, ...]:
    check_prompt_count(prompts, batch_size)
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if not 0 <= target_index < len(prompts):
        raise ValueError("target index is outside the prompt set")
    if not 0 <= slot < batch_size:
        raise ValueError("slot is outside the batch")
    if batch_size == 1:
        return (prompts[target_index].text,)
    fillers: list[str] = []
    step = 0
    while len(fillers) < batch_size - 1:
        index = (target_index + 1 + step) % len(prompts)
        step += 1
        if index != target_index:
            fillers.append(prompts[index].text)
    rows = list(fillers)
    rows.insert(slot, prompts[target_index].text)
    return tuple(rows)
