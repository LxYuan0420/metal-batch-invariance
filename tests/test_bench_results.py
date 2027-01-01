import json
from pathlib import Path

import pytest
from mbi.microbench.results import BenchRow, timing_stats, write_rows


def test_timing_stats_report_median_and_spread() -> None:
    median, stdev = timing_stats([1.0, 3.0, 2.0])
    assert median == 2.0
    assert stdev > 0
    assert timing_stats([4.0]) == (4.0, 0.0)
    with pytest.raises(ValueError):
        timing_stats([])


def test_nonfinite_benchmark_cannot_replace_previous_results(tmp_path: Path) -> None:
    path = tmp_path / "bench.json"
    path.write_text("[]")
    invalid = BenchRow("quant", "M=2", "dispatch", True, float("nan"), 0.1, 3)
    with pytest.raises(ValueError):
        write_rows(path, [invalid])
    assert path.read_text() == "[]"


def test_rows_round_trip_through_json(tmp_path: Path) -> None:
    row = BenchRow("quant", "M=2,K=64,N=64", "dispatch", True, 1.5, 0.1, 3)
    path = tmp_path / "bench.json"
    write_rows(path, [row])
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload[0]["bitwise_equal"] is True
    assert payload[0]["median_ms"] == 1.5
    with pytest.raises(ValueError):
        BenchRow("quant", "x", "y", True, 1.0, 0.0, 0)
