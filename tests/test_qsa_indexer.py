"""Reject incomplete group evidence and distinguish group changes from projection drift."""

from dataclasses import replace

import numpy as np
import pytest
from examples import qsa_indexer as indexer


def test_every_step_must_select_a_full_set_of_complete_groups() -> None:
    groups = np.tile(np.arange(indexer.TOPK, dtype=np.int32), (indexer._STEPS, 1))
    indexer._checked_groups(groups)
    for bad in (groups[:-1], groups[:, :-1]):
        with pytest.raises(ValueError, match="invalid target"):
            indexer._checked_groups(bad)
    for col, value in ((0, -1), (1, 0), (-1, indexer.END // indexer.GROUP)):
        invalid = groups.copy()
        invalid[0, col] = value
        with pytest.raises(ValueError, match="invalid target"):
            indexer._checked_groups(invalid)


def test_report_checks_prefill_and_identifies_first_changed_set(
    capsys: pytest.CaptureFixture[str],
) -> None:
    prefill = np.array([[0, 1]])
    words = np.zeros((indexer._STEPS, 1), dtype=np.uint16)
    groups = np.tile(np.array([0, 2]), (indexer._STEPS, 1))
    solo = indexer.Replay(prefill, words, groups)
    assert indexer._compare("control", solo, solo)
    assert not indexer._compare("packed", solo, replace(solo, projections=words + 1))
    changed = groups.copy()
    changed[2:] = [0, 1]
    assert not indexer._compare("packed", solo, replace(solo, groups=changed))
    assert "step 2   lost [2]   gained [1]" in capsys.readouterr().out
    with pytest.raises(ValueError, match="during prefill"):
        indexer._compare("packed", solo, replace(solo, prefill=prefill + 1))
