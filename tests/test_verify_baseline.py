"""Verify offline baseline checks on a small, synthetic measurement."""

import gzip
import json
from pathlib import Path

import pytest
from mbi.baseline_report import write_summary
from mbi.cli import main
from mbi.prompts import file_sha256
from mbi.sweep_report import write_sweep_report
from scripts import result_sources, verify_baseline


@pytest.fixture
def measurement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config = result_sources.ROOT / "configs/quick.toml"
    root = tmp_path / "measurement"
    raw = root / "raw"
    assert main(["sweep", str(config), "--out", str(raw)]) == 0
    prompts = next((raw / "prompts").glob("*.jsonl"))
    control = root / "control.jsonl"
    args = ["run", "--prompts", str(prompts), "--batch-sizes=1", "--repeat-control=2"]
    assert main([*args, "--out", str(control)]) == 0

    published = tmp_path / "results/baseline-2027-01"
    write_summary(raw, published, [control])
    write_sweep_report(raw)
    summary = published / "summary.json"
    sweep = published / "sweep-report.json.gz"
    sweep.write_bytes(gzip.compress((raw / "sweep-report.json").read_bytes()))
    (published.parent / "sources.sha256").write_text(
        "".join(f"{file_sha256(p)}  {p.relative_to(tmp_path)}\n" for p in (summary, sweep))
    )
    monkeypatch.setattr(result_sources, "ROOT", tmp_path)
    digest = verify_baseline.evidence_digest(root, json.loads(summary.read_bytes()))
    monkeypatch.setattr(verify_baseline, "_EVIDENCE_SHA256", digest)
    return root


def test_verify_rebuilds_from_measurements_without_writing_to_them(measurement: Path) -> None:
    (measurement / "raw/sweep-report.json").unlink()
    before = {p: p.read_bytes() for p in measurement.rglob("*") if p.is_file()}
    message = verify_baseline.verify(measurement)
    assert "18/18 sequences matched" in message
    assert "6/6 whole-batch repeats matched" in message
    assert {p: p.read_bytes() for p in measurement.rglob("*") if p.is_file()} == before


def test_verify_requires_all_inputs_even_if_the_statistics_are_unchanged(measurement: Path) -> None:
    raw = measurement / "raw"
    cell = next(raw.glob("*.jsonl"))
    cell.write_bytes(cell.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="evidence checksum"):
        verify_baseline.verify(measurement)
    cell.unlink()
    with pytest.raises(ValueError, match=cell.name):
        verify_baseline.verify(measurement)


@pytest.mark.parametrize("filename", ["summary.json", "sweep-report.json.gz"])
def test_verify_recomputes_the_published_statistics(measurement: Path, filename: str) -> None:
    path = result_sources.ROOT / "results/baseline-2027-01" / filename
    report = result_sources.read_json(path)
    if filename == "summary.json":
        report["repeat_controls"][0]["matches"] -= 1
        path.write_text(json.dumps(report))
    else:
        report[0]["first_divergence_histogram"] = {"1": 1}
        path.write_bytes(gzip.compress(json.dumps(report).encode()))
    sources = path.parent.parent / "sources.sha256"
    sources.write_text(
        sources.read_text() + f"{file_sha256(path)}  {path.relative_to(result_sources.ROOT)}\n"
    )
    with pytest.raises(ValueError, match=filename):
        verify_baseline.verify(measurement)
