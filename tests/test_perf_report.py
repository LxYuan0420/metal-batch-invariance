from dataclasses import replace
from pathlib import Path

import pytest
from mbi.perf import Comparison, ModeResult, PerfRun
from mbi.perf_stats import Trial, slowdown, summarize
from mbi.plot import plot_slowdown
from mbi.report import render_perf_markdown
from mbi.types import Sampling


@pytest.fixture
def measured() -> PerfRun:
    stock = (Trial(1.0, 8, None, None),) * 6
    active = (Trial(2.0, 8, 0.5, 2 * 1024**2),) * 6
    return PerfRun(
        backend="fake",
        model=None,
        warmups=2,
        sampling=Sampling(),
        modes=(
            ModeResult("off", 8, (), stock, summarize(stock)),
            ModeResult("on", 8, ("matmul",), active, summarize(active)),
        ),
        comparisons=(Comparison(8, slowdown(stock, active)),),
    )


def test_paired_report_prints_units_measurements_and_interval(measured: PerfRun) -> None:
    table = render_perf_markdown(measured)
    assert "Discarded warm-ups per mode and batch size: 2" in table
    assert "Median first token (s) | Peak MLX memory (MiB)" in table
    assert "| 8 | off | none | 6 | 8 | 1 | 1 | 1 | 0 | n/a | n/a |" in table
    assert "| 8 | on | matmul | 6 | 4 | 2 | 2 | 2 | 0 | 0.5 | 2 |" in table
    assert "Exact 95% median CI" in table
    assert "| 8 | 6 | 2 | 2 to 2 |" in table


def test_plot_slowdown_writes_png_with_zero_width_interval(
    measured: PerfRun, tmp_path: Path
) -> None:
    path = tmp_path / "report" / "slowdown.png"
    plot_slowdown(measured, path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_single_mode_report_omits_paired_statistics(measured: PerfRun, tmp_path: Path) -> None:
    single = replace(measured, model="test-model", modes=measured.modes[:1], comparisons=())
    table = render_perf_markdown(single)
    assert "`test-model`" in table
    assert "Median on/off ratio" not in table
    with pytest.raises(ValueError, match="paired off/on"):
        plot_slowdown(single, tmp_path / "slowdown.png")
