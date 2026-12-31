from pathlib import Path

import numpy as np
import pytest
from mbi.microbench.cost import CostCell, ProjectionCost, ProjectionShape
from mbi.microbench.cost_report import _cost_figure, plot_cost, render_cost
from mbi.microbench.paired import PairedLatency


def _cell(batch: int, fixed_step: float) -> CostCell:
    projections = (
        ProjectionCost(
            ProjectionShape("qmm", 64, 128, "bfloat16", True, 4, 64),
            {"0": 2, "1": 1},
            PairedLatency((1, 1, 10), (2, 15, 2)),
        ),
        ProjectionCost(
            ProjectionShape("qmm", 128, 64, "bfloat16", False, 8, 64),
            {"0": 1},
            PairedLatency((2,), (4,)),
        ),
        ProjectionCost(
            ProjectionShape("matmul", 64, 512, "bfloat16", False, None, None),
            {"readout": 1},
            PairedLatency((3,), (2,)),
        ),
    )
    step = PairedLatency((10, 30, 10), (fixed_step, fixed_step, 50))
    return CostCell(batch, projections, step)


def test_report_distinguishes_per_call_step_and_amortized_token_costs() -> None:
    report = render_cost([_cell(4, 13), _cell(1, 16)])
    assert (
        "| 4 | qmm | 64 x 128 | bfloat16 | yes | 4-bit, group 64 | 3 | 1.0000 | 2.0000 |" in report
    )
    assert "| 1 | matmul | 64 x 512 | bfloat16 | no | dense | 1 | 3.0000 | 2.0000 |" in report
    assert (
        "| 4 | 10.0000 | 13.0000 | 14.0000 | 3.5000 | 3.2500 | 1.400x | 1.300x | -0.100x |"
        in report
    )
    assert (
        "| 1 | 10.0000 | 16.0000 | 14.0000 | 14.0000 | 16.0000 | 1.400x | 1.600x | +0.200x |"
        in report
    )


def test_curves_sum_calls_across_shapes_and_use_measured_step() -> None:
    dense, qmm, step = _cost_figure([_cell(4, 13), _cell(1, 16)]).axes
    assert [tick.get_text() for tick in step.get_xticklabels()] == ["1", "4"]
    assert [np.asarray(line.get_ydata()).tolist() for line in dense.lines] == [[3, 3], [2, 2]]
    assert [np.asarray(line.get_ydata()).tolist() for line in qmm.lines] == [[5, 5], [10, 10]]
    assert [np.asarray(line.get_ydata()).tolist() for line in step.lines] == [[10, 10], [16, 13]]


def test_equal_bit_width_and_group_size_keep_separate_format_costs() -> None:
    projections = tuple(
        ProjectionCost(
            ProjectionShape("qmm", 64, 128, "float16", False, 4, 32, mode),
            {"0": count},
            PairedLatency((1,), (2,)),
        )
        for mode, count in (("affine", 1), ("mxfp4", 3))
    )
    cell = CostCell(1, projections, PairedLatency((8,), (12,)))
    assert cell.report()["projections"][1]["shape"]["mode"] == "mxfp4"
    report = render_cost([cell])
    assert "| qmm | 64 x 128 | float16 | no | 4-bit, group 32 | 1 |" in report
    assert "| qmm/mxfp4 | 64 x 128 | float16 | no | 4-bit, group 32 | 3 |" in report
    affine, mxfp4, _ = _cost_figure([cell]).axes
    assert np.asarray(affine.lines[0].get_ydata()).tolist() == [1]
    assert np.asarray(mxfp4.lines[0].get_ydata()).tolist() == [3]


def test_single_batch_plot_creates_parent_and_rejects_empty_data(tmp_path: Path) -> None:
    path = tmp_path / "cost" / "decode.png"
    plot_cost([_cell(4, 13)], path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="requires measured cells"):
        plot_cost([], tmp_path / "empty.png")
