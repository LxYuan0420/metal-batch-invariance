"""Place one prompt at a fixed slot inside a batch.

Filler order is a function of the target index and the prompt list. It does not
depend on the clock or on which kernel will run.
"""

from __future__ import annotations

from collections.abc import Sequence

from mbi.types import Prompt


def parse_batch_sizes(text: str) -> tuple[int, ...]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("batch sizes are empty")
    sizes = tuple(int(part) for part in parts)
    if any(size < 1 for size in sizes):
        raise ValueError("batch sizes must be positive")
    if len(set(sizes)) != len(sizes):
        raise ValueError("batch sizes must be unique")
    return sizes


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


def assemble_batch(
    prompts: Sequence[Prompt],
    target_index: int,
    batch_size: int,
    slot: int,
) -> tuple[str, ...]:
    if not prompts:
        raise ValueError("prompt set is empty")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if not 0 <= target_index < len(prompts):
        raise ValueError("target index is outside the prompt set")
    if not 0 <= slot < batch_size:
        raise ValueError("slot is outside the batch")
    if batch_size == 1:
        return (prompts[target_index].text,)
    if len(prompts) < 2:
        raise ValueError("a batch larger than 1 needs a filler prompt")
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
