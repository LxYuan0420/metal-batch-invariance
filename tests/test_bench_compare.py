"""CPU checks for the numerical comparison and targeted bench entry point."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from mbi.cli import main
from mbi.microbench.qmm_compare import QmmCase, QmmRow, QmmSeries, QmmStudy, compare_probe
from mbi.microbench.qmm_dispatch import QmmRuntime


def test_bit_comparison_preserves_signed_zero_and_nan_payloads() -> None:
    # IEEE half encodings for zero and a quiet NaN with a non-zero payload.
    expected = np.array([0x0000, 0x7E01], dtype=np.uint16)
    actual = np.array([expected, [0x8000, 0x7E01], [0x0000, 0x7E02]], dtype=np.uint16)
    first = compare_probe(1, (0,), expected, actual[:1])
    changed = compare_probe(4, (0, 2, 3), expected, actual)
    assert changed.mismatches == (0, 1, 1)
    case = QmmCase(k=128, n=2, bits=4, group_size=64, dtype="float16")
    series = QmmSeries(
        case, vector_limit=4, rows=(*[replace(first, m=m) for m in (1, 2, 3)], changed)
    )
    runtime = QmmRuntime("0.32.4", None, "unknown", None, None)
    summary = json.loads(
        json.dumps(
            QmmStudy(runtime, (series,), input_seed=0, weight_seed=1).summary(), allow_nan=False
        )
    )
    assert summary["runtime"]["mlx_version"] == "0.32.4"
    table = summary["series"][0]
    assert table["first_divergent_M"] == 4
    assert table["bitwise_equal_M"] == [1, 2, 3]
    assert table["first_divergence_at_vector_limit"] is True
    assert table["measurements"][-1]["mismatch_fraction"] == pytest.approx(1 / 3)
    assert replace(series, vector_limit=3).summary()["first_divergence_at_vector_limit"] is False
    assert replace(series, vector_limit=None).summary()["first_divergence_at_vector_limit"] is None
    unchanged = replace(series, rows=(first,)).summary()
    assert unchanged["first_divergent_M"] is None
    assert unchanged["first_divergence_at_vector_limit"] is None


@pytest.mark.parametrize(
    "measured,divergent,limit,expected",
    [
        ([10, 11], [10, 11], 10, None),  # The earlier rows were never measured.
        ([15, 16], [15, 16], 14, None),  # The dispatch threshold was never measured.
        ([1, 3], [3], 3, None),  # An unobserved M=2 could already diverge.
        ([3, 4], [3], 8, False),  # Earlier drift disproves an onset at eight.
        ([14, 15], [15], 14, False),  # The threshold itself was bitwise equal.
        ([1, 2, 3], [3], 3, True),
    ],
)
def test_partial_windows_only_attribute_a_proven_onset(
    measured: list[int], divergent: list[int], limit: int, expected: bool | None
) -> None:
    case = QmmCase(128, 32, 4, 64, "float16")
    rows = tuple(QmmRow(m, (0,), (int(m in divergent),)) for m in measured)
    summary = QmmSeries(case, limit, rows).summary()
    assert summary["first_divergent_M"] == min(divergent)
    assert summary["first_divergence_at_vector_limit"] is expected


def test_comparison_rejects_dtype_conversion_and_implicit_broadcast() -> None:
    expected = np.array([1, 2], dtype=np.uint32)
    with pytest.raises(ValueError, match="unsigned"):
        compare_probe(1, (0,), expected, expected.astype(np.float32)[None, :])
    with pytest.raises(ValueError, match="per probe slot"):
        compare_probe(2, (0, 1), expected, expected[None, :])


@pytest.mark.parametrize(
    "flags",
    [
        ["--m-range", "1:2"],
        ["--compare-locked"],
        ["--op", "quantized_matmul", "--compare-locked"],
        ["--op", "matmul", "--m-range", "257:257"],
        ["--op", "matmul", "--repeats", "1"],
        ["--op", "quantized_matmul", "--m-range", "2"],
        ["--op", "quantized_matmul", "--m-range", "2:1"],
        ["--op", "quantized_matmul", "--m-range", "0:256"],
        ["--op", "quantized_matmul", "--m-range", "1:257"],
        ["--op", "quantized_matmul", "--repeats", "2"],
    ],
)
def test_targeted_bench_rejects_incompatible_arguments(flags: list[str], tmp_path: Path) -> None:
    assert main(["bench", *flags, "--out", str(tmp_path / "out.json")]) == 2
    assert not list(tmp_path.iterdir())
