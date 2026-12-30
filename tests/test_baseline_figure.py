"""Check agreement counts retain per-length, per-runtime and per-checkpoint coverage."""

import pytest
from tools.plot_baseline import Comparison, agreement_figure


def measured(
    runtime: int, checkpoint: str, length: int, batch: int, identical: int, pairs: int
) -> Comparison:
    return Comparison(
        model="M",
        quantization="4bit",
        runtime=runtime,
        checkpoint=checkpoint,
        prompt_tokens=length,
        batch_size=batch,
        identical_pairs=identical,
        pairs=pairs,
    )


def test_missing_cells_and_distinct_checkpoints_are_visible() -> None:
    figure = agreement_figure(
        [
            measured(1, "first/model", 513, 32, 0, 10),
            measured(1, "first/model", 512, 32, 30, 30),
            measured(1, "second/model", 512, 64, 7, 10),
            measured(2, "first/model", 512, 32, 9, 10),
        ],
        (1, 8, 32, 64),
    )
    marks = []
    for axis in figure.axes:
        series = axis.get_title().splitlines()[1]
        batches = [label.get_text() for label in axis.get_xticklabels()]
        lengths = [label.get_text() for label in axis.get_yticklabels()]
        assert batches == ["8", "32", "64"]
        assert lengths == ["512", "513"]
        for text in axis.texts:
            x, y = text.get_position()
            if text.get_text() != "—":
                marks.append((series, lengths[int(y)], batches[int(x)], text.get_text()))
    assert marks == [
        ("R1 · first/model", "512", "32", "100.0%\n30 / 30"),
        ("R1 · first/model", "513", "32", "0.0%\n0 / 10"),
        ("R1 · second/model", "512", "64", "70.0%\n7 / 10"),
        ("R2 · model", "512", "32", "90.0%\n9 / 10"),
    ]
    assert sum(text.get_text() == "—" for axis in figure.axes for text in axis.texts) == 14


def test_duplicate_length_and_batch_is_rejected() -> None:
    row = measured(1, "model", 512, 32, 9, 10)
    with pytest.raises(ValueError, match="duplicate comparison"):
        agreement_figure([row, row], ())
