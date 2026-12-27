from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mbi.reduction import ZERO, Leaf, Op, RowModel, Tree, add, fma, fold
from mbi.reduction.models import fixed_chunks, fixed_tile, sequential_dot, stock_affine_qmm


def test_stock_witness_agrees_with_measured_m2_max_case() -> None:
    model = stock_affine_qmm()
    results = Path(__file__).resolve().parents[1] / "results/qmm-m2-max-mlx-0.32.4.json.gz"
    with gzip.open(results, "rt") as file:
        study = json.load(file)
    measured = next(
        row
        for row in study["series"]
        if (row["k"], row["n"], row["bits"], row["group_size"], row["dtype"])
        == (2048, 2048, 4, 64, "float16")
    )
    assert model.first_difference() == measured["first_divergent_M"] == 14
    assert model.first_difference((32, 13, 2)) == 32
    assert model.first_difference(range(1, 14)) is None
    for tile in (1, 13, 14, 32):
        assert fixed_tile(model, tile).first_difference() is None
    with pytest.raises(ValueError, match="outside the model"):
        model.at(33)


def test_stock_groupings_cover_the_same_features_in_different_orders() -> None:
    model = stock_affine_qmm()

    def members(tree: Tree) -> list[int]:
        if isinstance(tree, Leaf):
            return [] if tree.index is None else [tree.index]
        return [i for child in tree.operands for i in members(child)]

    vector = model.at(13)
    matrix = model.at(14)
    assert isinstance(vector, Op) and isinstance(matrix, Op)
    assert len(vector.operands) == 32 and len(matrix.operands) == 8
    assert members(vector.operands[0]) == [
        base + i for base in range(0, 2048, 512) for i in range(16)
    ]
    assert sorted(members(vector)) == list(range(2048))
    assert [members(part) for part in matrix.operands] == [
        list(range(start, start + 256)) for start in range(0, 2048, 256)
    ]
    with pytest.raises(ValueError, match="outside the model"):
        model.first_difference([14, 33])


def test_invariant_plans_and_deep_tree_equality() -> None:
    k = 4097
    first = sequential_dot(k)
    equal = sequential_dot(k)
    assert RowModel(((1, first.at(1)), (2, equal.at(1)))).first_difference() is None
    assert first.at(1) is first.at(10**9)
    assert fixed_chunks(5, 2).at(1) == fold(
        (
            fold((Leaf("value", 0), Leaf("value", 1))),
            fold((Leaf("value", 2), Leaf("value", 3))),
            fold((Leaf("value", 4),)),
        )
    )
    x, w = Leaf("x", 0), Leaf("weight", 0)
    scalar = add(ZERO, Op("multiply", (x, w)))
    assert sequential_dot(1).at(1) == scalar
    assert RowModel(((1, scalar), (2, fma(x, w, ZERO)))).first_difference() == 2


@given(
    permutation=st.permutations((0, 1, 2, 3)),
    boundary=st.integers(2, 40),
    last=st.integers(41, 64),
)
def test_property_symbolic_dispatch_matches_exhaustive_tree_comparison(
    permutation: tuple[int, ...], boundary: int, last: int
) -> None:
    def tree(order: tuple[int, ...]) -> Tree:
        return fold(Leaf("x", i) for i in order)

    solo = tree((0, 1, 2, 3))
    model = RowModel(((1, solo), (boundary, tree(permutation)), (last, solo)), max_rows=64)
    observed = next((m for m in range(1, 65) if model.at(m) != solo), None)
    assert model.first_difference() == observed
    assert model.first_difference((1, last, 64)) is None


def test_model_domain_must_cover_the_solo_reference() -> None:
    for starts in ((), (0,), (2,), (1, 1), (1, 5, 3)):
        with pytest.raises(ValueError, match="start at one"):
            RowModel(tuple((m, ZERO) for m in starts))
    with pytest.raises(ValueError, match="max_rows"):
        RowModel(((1, ZERO), (3, ZERO)), max_rows=2)
    with pytest.raises(ValueError, match="outside"):
        fixed_chunks(4, 2).at(0)
    with pytest.raises(ValueError, match="positive"):
        sequential_dot(0)
