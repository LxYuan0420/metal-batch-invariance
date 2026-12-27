from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
from mbi.microbench.qmm_compare import QmmCase, QmmRow, QmmSeries, QmmStudy
from mbi.microbench.qmm_dispatch import QmmRuntime
from mbi.plot import plot_qmm


@pytest.fixture
def study() -> QmmStudy:
    case = QmmCase(k=128, n=64, bits=4, group_size=64, dtype="float16")
    single = QmmRow(1, (0,), (0,))
    rows = (single, QmmRow(4, (0, 2, 3), (0, 6, 18)))
    return QmmStudy(
        runtime=QmmRuntime("test", None, "unknown", None, None),
        series=(
            QmmSeries(case, 3, rows),
            QmmSeries(replace(case, bits=8), 3, rows),
            QmmSeries(replace(case, dtype="bfloat16"), 3, (single,)),
            QmmSeries(replace(case, k=256), None, (single,)),
        ),
        input_seed=0,
        weight_seed=1,
    )


def test_plot_qmm_groups_word_fractions_and_labels_source_prediction(
    tmp_path: Path, study: QmmStudy
) -> None:
    path = tmp_path / "qmm" / "drift.png"
    with patch.object(plt, "close", wraps=plt.close) as close:
        plot_qmm(study, path)
    assert path.read_bytes().startswith(b"\x89PNG")
    figure = close.call_args.args[0]
    panels = {axis.get_title(): axis for axis in figure.axes}
    assert set(panels) == {
        "K=128, N=64 · float16",
        "K=128, N=64 · bfloat16",
        "K=256, N=64 · float16",
    }
    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        "4-bit, group 64",
        "8-bit, group 64",
        "Predicted vector limit (MLX source)",
    ]
    traces = panels["K=128, N=64 · float16"].lines
    assert len(traces) == 3
    assert tuple(traces[0].get_xdata()) == (1, 4)
    assert tuple(traces[0].get_ydata()) == (0.0, 0.125)
    assert tuple(traces[-1].get_xdata()) == (3, 3)
    for axis in (panels["K=128, N=64 · bfloat16"], panels["K=256, N=64 · float16"]):
        assert len(axis.lines) == 1
        assert tuple(axis.lines[0].get_ydata()) == (0.0,)
        assert tuple(axis.get_xticks()) == (1,)


def test_plot_qmm_rejects_empty_study_and_closes_on_save_error(
    tmp_path: Path, study: QmmStudy
) -> None:
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="measured rows"):
        plot_qmm(replace(study, series=()), tmp_path / "empty.png")
    with pytest.raises(ValueError, match="not supported"):
        plot_qmm(study, tmp_path / "qmm.unsupported")
    assert plt.get_fignums() == before
