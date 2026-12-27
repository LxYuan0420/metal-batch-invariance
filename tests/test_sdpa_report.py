"""Check that the evidence table distinguishes each mask, length and batch size."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from mbi.cli import main
from mbi.microbench.sdpa_report import render_table

if TYPE_CHECKING:
    from mbi.microbench.sdpa_study import SdpaCase, SdpaStudy


def _study() -> SdpaStudy:
    def case(length: int, differences: list[int]) -> SdpaCase:
        return {
            "mode": "decode",
            "mask": "causal",
            "length": length,
            "head_dim": 64,
            "gqa": 4,
            "batch_size": len(differences),
            "row_mismatches": differences,
            "words_per_row": 256,
        }

    return {
        "runtime": {"device_name": "test device", "mlx_version": "test version"},
        "dtype": "float16",
        "seed": 181,
        "kv_heads": 1,
        "window_size": 128,
        "cases": [case(513, [0, 0]), case(512, [0, 1]), case(512, [0]), case(513, [0])],
    }


def test_table_separates_boundary_lengths_and_counts_all_rows() -> None:
    table = render_table(_study())
    assert "| decode | causal | **512** | 64 | 4 | 1 | 2 | 1/768 |" in table
    assert "| decode | causal | **513** | 64 | 4 | 1, 2 | none | 0/768 |" in table


def test_cli_saves_the_same_observations_in_both_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mbi.microbench import sdpa_study

    study = _study()

    def measure(*, quick: bool) -> SdpaStudy:
        assert quick
        return study

    monkeypatch.setattr(sdpa_study, "measure", measure)
    out = tmp_path / "sdpa.json"
    assert main(["bench", "--op", "sdpa", "--quick", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == study
    assert out.with_suffix(".md").read_text() == render_table(study)
