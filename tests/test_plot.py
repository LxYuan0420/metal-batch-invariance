from pathlib import Path

import pytest
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.metrics import compare_to_reference
from mbi.plot import plot_paths, write_plots
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.types import Sampling


def test_plots_are_pngs(tmp_path: Path) -> None:
    records = sweep(
        FakeBackend(diverge_at=1),
        build_prompts(3),
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=3),
        limit=2,
    )
    paths = write_plots(tmp_path, compare_to_reference(records))
    assert len(paths) == 3
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG")


def test_report_preserves_all_files_on_late_plot_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run.jsonl"
    assert main(["check", "--backend", "fake", "--out", str(run)]) == 0
    report, document = tmp_path / "report.md", tmp_path / "report.json"
    figures = tmp_path / "figures"
    figures.mkdir()
    previous = {p: p.name.encode() for p in (report, document, *plot_paths(figures))}
    for path, data in previous.items():
        path.write_bytes(data)

    def fail_last_plot(*args: object) -> None:
        raise OSError("cannot render latency")

    with monkeypatch.context() as patch:
        patch.setattr("mbi.plot._latency", fail_last_plot)
        args = [
            "report",
            str(run),
            "--report",
            str(report),
            "--json",
            str(document),
            "--plots",
            str(figures),
        ]
        assert main(args) == 1
    assert {p: p.read_bytes() for p in previous} == previous
    assert main(args) == 0
    assert all(p.read_bytes() != data for p, data in previous.items())
    assert set(figures.iterdir()) == set(plot_paths(figures))
