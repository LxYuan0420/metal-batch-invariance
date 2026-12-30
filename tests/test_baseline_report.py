"""Rebuild the published baseline from its saved measurements."""

import json
from pathlib import Path

from mbi.baseline_report import render_summary


def test_published_summary_round_trip() -> None:
    baseline = Path(__file__).resolve().parents[1] / "results/baseline-2027-01"
    report = json.loads((baseline / "summary.json").read_bytes())
    assert render_summary(report).encode() == (baseline / "summary.md").read_bytes()
