from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mbi.sweep import SweepModel, load_spec

CONFIG = Path(__file__).resolve().parents[1] / "configs"


@given(
    sizes=st.lists(st.integers(1, 32), unique=True, min_size=1, max_size=5),
    lengths=st.lists(st.integers(4, 2048), unique=True, min_size=1, max_size=5),
    slots=st.lists(st.sampled_from(("0", "mid", "last")), unique=True, min_size=1),
)
def test_matrix_is_the_product_of_distinct_axis_values(
    sizes: list[int], lengths: list[int], slots: list[str]
) -> None:
    spec = replace(
        load_spec(CONFIG / "full.toml"),
        models=(SweepModel("A", ("a", "b", "c")), SweepModel("B", ("d", "e", "f"))),
        batch_sizes=tuple(sizes),
        length_buckets=tuple(lengths),
        slots=tuple(slots),
    )
    cells = list(spec.cells())
    coordinates = {(c.model, c.quantization, c.length, c.batch_size, c.slot) for c in cells}
    expected = {
        (model.name, quant, length, size, {"0": 0, "mid": size // 2, "last": size - 1}[slot])
        for model in spec.models
        for quant in spec.quantizations
        for length in lengths
        for size in sizes
        for slot in slots
    }
    assert coordinates == expected
    assert len(cells) == len(expected)


@pytest.mark.parametrize(
    ("original", "invalid", "error"),
    [
        ('"fake"', '"unknown"', "backend"),
        ("[1, 4]", "[]", "nonempty"),
        ("[1, 4]", "[true]", "int"),
        ("[1, 4]", "[4, 4]", "duplicates"),
        ("[16, 128]", "[-1]", "positive"),
        ('"mid"', '"all"', "positions"),
        ('"mid"', '"4"', "out of range"),
        ('["stock"]', '["missing"]', "checkpoint per quantization"),
        ("[models.synthetic]", "[unused.synthetic]", "models must"),
        ('stock = "fake"', 'stock = ""', "nonempty strings"),
        ("prompt_count = 3", "prompt_count = 1", "at least two"),
        ("max_tokens = 4", "max_tokens = 0", "positive integer"),
    ],
)
def test_invalid_spec_fails_before_execution(
    tmp_path: Path, original: str, invalid: str, error: str
) -> None:
    path = tmp_path / "bad.toml"
    path.write_text((CONFIG / "quick.toml").read_text().replace(original, invalid, 1))
    with pytest.raises(ValueError, match=error):
        load_spec(path)
