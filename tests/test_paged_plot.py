from pathlib import Path

import numpy as np
import pytest
from mbi.microbench.paged_decode import DecodeDispatch, PagedDecodeCell
from mbi.microbench.paged_plot import _heatmap, plot_paged_decode


def test_paged_heatmap_compares_batched_partitions_with_solo_and_masks_missing() -> None:
    single = DecodeDispatch("per_token_ps0", 0, 1)
    split = DecodeDispatch("per_token_ps512", 512, 2)
    cells = (
        PagedDecodeCell(4, 513, 16, (2,), single, split),
        PagedDecodeCell(1, 513, 16, (), split, split),
        PagedDecodeCell(4, 512, 32, (0, 1, 2, 3), single, single),
    )
    figure = _heatmap(cells)
    block16, block32, colorbar = figure.axes
    assert [axis.get_title() for axis in (block16, block32)] == [
        "KV block size 16 tokens",
        "KV block size 32 tokens",
    ]
    assert [tick.get_text() for tick in block16.get_xticklabels()] == ["512", "513"]
    assert [tick.get_text() for tick in block16.get_yticklabels()] == ["1", "4"]
    first, second = block16.images[0], block32.images[0]
    assert first.norm is second.norm
    assert first.get_clim() == (0.0, 1.0)
    rates16, rates32 = first.get_array(), second.get_array()
    assert rates16 is not None and rates32 is not None
    assert rates16[1, 1] == 0.25
    assert rates16[0, 1] == 0.0
    assert np.ma.is_masked(rates16[0, 0])
    assert rates32[1, 0] == 1.0
    labels = {text.get_position(): text.get_text() for text in block16.texts}
    assert labels == {(0, 0): "—", (1, 0): "2 / 2", (0, 1): "—", (1, 1): "1 / 2"}
    assert colorbar.get_ylabel() == "Fraction of mismatching rows"


def test_paged_plot_writes_single_zero_cell_and_rejects_empty_input(tmp_path: Path) -> None:
    dispatch = DecodeDispatch("per_token_ps0", 0, 1)
    path = tmp_path / "sweep" / "decode.png"
    plot_paged_decode((PagedDecodeCell(1, 512, 16, (), dispatch, dispatch),), path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="requires measured cells"):
        plot_paged_decode((), tmp_path / "empty.png")
