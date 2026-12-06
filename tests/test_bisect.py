import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mbi.bisect import LayerActivation, first_diverging_layer


def _layer(index: int, values: tuple[float, ...]) -> LayerActivation:
    return LayerActivation(f"layer.{index}", index, values)


def test_the_first_layer_past_tolerance_is_reported() -> None:
    left = (_layer(0, (0.0, 0.0)), _layer(1, (1.0, 1.0)))
    right = (_layer(0, (0.0, 0.0)), _layer(1, (1.0, 1.2)))
    assert first_diverging_layer(left, right, tol=0.05) == 1
    assert first_diverging_layer(left, right, tol=0.5) is None
    assert first_diverging_layer(left, left[:1], tol=0.0) == 1
    with pytest.raises(ValueError):
        first_diverging_layer(left, right, tol=-1)


@settings(max_examples=25, derandomize=True)
@given(
    width=st.integers(min_value=1, max_value=6),
    layers=st.integers(min_value=1, max_value=4),
    flip=st.integers(min_value=0, max_value=3),
)
def test_a_single_edit_is_found_at_that_layer(width: int, layers: int, flip: int) -> None:
    if flip >= layers:
        return
    base = tuple(_layer(i, tuple(float(i) for _ in range(width))) for i in range(layers))
    edited_values = list(base[flip].values)
    edited_values[0] += 1.0
    edited = list(base)
    edited[flip] = _layer(flip, tuple(edited_values))
    assert first_diverging_layer(base, tuple(edited), tol=1e-6) == flip
