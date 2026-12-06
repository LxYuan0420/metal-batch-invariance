import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mbi.batch import assemble_batch, parse_batch_sizes, slots_for
from mbi.prompts import build_prompts


def test_parse_and_named_slots() -> None:
    assert parse_batch_sizes("1, 2, 32") == (1, 2, 32)
    assert slots_for("0,mid,last", 1) == (0,)
    assert slots_for("0,mid,last", 32) == (0, 16, 31)
    with pytest.raises(ValueError):
        parse_batch_sizes(" ")
    with pytest.raises(ValueError):
        parse_batch_sizes("0")
    with pytest.raises(ValueError):
        slots_for("40", 8)
    with pytest.raises(ValueError):
        slots_for(",,", 4)


@settings(max_examples=40, derandomize=True)
@given(
    count=st.integers(min_value=2, max_value=12),
    batch_size=st.integers(min_value=2, max_value=8),
    target=st.integers(min_value=0, max_value=11),
    slot=st.integers(min_value=0, max_value=7),
)
def test_target_occupies_the_slot_and_fillers_are_other_prompts(
    count: int,
    batch_size: int,
    target: int,
    slot: int,
) -> None:
    if target >= count or slot >= batch_size:
        return
    prompts = build_prompts(count)
    batch = assemble_batch(prompts, target, batch_size, slot)
    assert len(batch) == batch_size
    assert batch[slot] == prompts[target].text
    others = [text for index, text in enumerate(batch) if index != slot]
    assert prompts[target].text not in others
    allowed = {prompt.text for prompt in prompts if prompt.index != target}
    assert set(others) <= allowed


def test_batch_of_one_is_the_prompt_alone() -> None:
    prompts = build_prompts(4)
    assert assemble_batch(prompts, 2, 1, 0) == (prompts[2].text,)
    with pytest.raises(ValueError):
        assemble_batch(prompts, 2, 1, 1)
    with pytest.raises(ValueError):
        assemble_batch(build_prompts(1), 0, 2, 0)
    with pytest.raises(ValueError):
        assemble_batch(prompts, 9, 1, 0)
    with pytest.raises(ValueError):
        slots_for("0", 0)
