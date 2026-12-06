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


def test_rows_round_trip_through_json(tmp_path: Path) -> None:
    row = BenchRow("quant", "M=2,K=64,N=64", "dispatch", True, 1.5, 0.1, 3)
    path = tmp_path / "bench.json"
    write_rows(path, [row])
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload[0]["bitwise_equal"] is True
    assert payload[0]["median_ms"] == 1.5
    with pytest.raises(ValueError):
        BenchRow("quant", "x", "y", True, 1.0, 0.0, 0)
