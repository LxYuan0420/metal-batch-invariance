from itertools import cycle, islice

import pytest
from hypothesis import given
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
    with pytest.raises(ValueError, match="batch sizes must be unique"):
        parse_batch_sizes("1,2,2")
    with pytest.raises(ValueError):
        slots_for("40", 8)
    with pytest.raises(ValueError):
        slots_for(",,", 4)


@given(batch_size=st.integers(2, 64), data=st.data())
def test_property_slots_resolve_aliases_to_sorted_unique_coordinates(
    batch_size: int, data: st.DataObject
) -> None:
    aliases = {"mid": batch_size // 2, "last": batch_size - 1}
    for name, slot in aliases.items():
        assert slots_for(name, batch_size) == (slot,)
    names = st.sampled_from(tuple(aliases)) | st.integers(0, batch_size - 1).map(str)
    parts = data.draw(st.lists(names, min_size=1, max_size=8))
    expected = tuple(sorted({aliases[name] if name in aliases else int(name) for name in parts}))
    spec = ",".join(parts + parts)
    assert slots_for(spec, batch_size) == expected
    assert slots_for(spec, 1) == (0,)


@given(
    count=st.integers(min_value=2, max_value=12),
    batch_size=st.integers(min_value=2, max_value=32),
    data=st.data(),
)
def test_property_moving_target_preserves_cyclic_filler_order(
    count: int, batch_size: int, data: st.DataObject
) -> None:
    target = data.draw(st.integers(0, count - 1), label="target")
    chosen_slot = data.draw(st.integers(0, batch_size - 1), label="slot")
    prompts = build_prompts(count)
    other_prompts = prompts[target + 1 :] + prompts[:target]
    fillers = tuple(islice(cycle(p.text for p in other_prompts), batch_size - 1))
    for slot in {0, chosen_slot, batch_size - 1}:
        assert assemble_batch(prompts, target, batch_size, slot) == (
            *fillers[:slot],
            prompts[target].text,
            *fillers[slot:],
        )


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
