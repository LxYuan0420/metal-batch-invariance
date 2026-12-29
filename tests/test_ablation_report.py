from dataclasses import replace

import pytest
from mbi.ablation_report import render_ablation, subsets
from mbi.types import Completion, Generation


def _records(
    solo: tuple[int, ...] = (1, 2), batched: tuple[int, ...] = (1, 2)
) -> tuple[Generation, ...]:
    """Vary one prompt while the second prompt always matches."""
    rows = []
    for index, (reference, candidate) in enumerate(((solo, batched), ((3, 4), (3, 4)))):
        for size, slot, ids in ((1, 0, reference), (4, 2, candidate)):
            completion = Completion(ids, (0.0,) * len(ids), (), "same decoded text")
            rows.append(Generation(f"p{index}", index, slot, size, completion, 0.1, len(ids)))
    return tuple(rows)


def test_all_minimal_sets_include_incomparable_sizes_and_show_solo_drift() -> None:
    ops = ("qmm", "rms_norm", "softmax")
    runs = {subset: _records(batched=(1, 9)) for subset in subsets(ops)}
    # A successful singleton does not imply all supersets also succeed.
    runs[("qmm",)] = _records(solo=(1, 8), batched=(1, 8))[::-1]
    runs[("rms_norm", "softmax")] = runs[ops] = _records()
    text = render_ablation(ops, runs)
    assert "B=4 at slot 2" in text
    assert "| off | off | off | 1/2 | 50.0% | 2/2 |" in text
    assert "| on | off | off | 2/2 | 100.0% | 1/2 |" in text
    assert "| on | on | off | 1/2 | 50.0% | 2/2 |" in text
    assert text.endswith("\n- qmm\n- rms_norm, softmax\n")


def test_matching_tokens_can_still_have_logprob_drift() -> None:
    rows = _records()
    changed = replace(rows[1].completion, chosen_logprobs=(-0.25, -0.5))
    arm = (*rows[2:], replace(rows[1], completion=changed), rows[0])
    text = render_ablation(("qmm",), {(): rows, ("qmm",): arm})
    assert "| on | 2/2 | 100.0% | 2/2 | 0.25 / 0.5 | 2.0 / 2.0 |" in text
    assert "Small sample (2 prompts)" in text


def test_stock_is_minimal_when_it_matches_and_none_can_be_sufficient() -> None:
    bad = _records(batched=(1,))
    assert render_ablation(("qmm",), {(): _records(), ("qmm",): bad}).endswith(
        "- stock (all operators off)\n"
    )
    assert "No tested subset matched" in render_ablation(("qmm",), {(): bad, ("qmm",): bad})


def test_subsets_use_declared_order_and_require_a_complete_matrix() -> None:
    ops = ("softmax", "qmm")
    assert subsets(ops) == ((), ("softmax",), ("qmm",), ops)
    with pytest.raises(ValueError, match="distinct"):
        subsets(("qmm", "qmm"))
    with pytest.raises(ValueError, match="every planned"):
        render_ablation(ops, {(): _records(), ("qmm",): _records()})


def test_empty_stock_and_multiple_candidate_slots_are_rejected() -> None:
    rows = _records()
    for stock in ((), rows[:1], (*rows, replace(rows[1], slot=1))):
        with pytest.raises(ValueError, match="one candidate"):
            render_ablation(("qmm",), {(): stock, ("qmm",): rows})


def test_every_subset_needs_complete_nonempty_matched_pairs() -> None:
    rows = _records()
    wrong_case = (replace(rows[0], prompt_id="other"), *rows[1:])
    for case in (rows[:-1], rows[1:], wrong_case):
        with pytest.raises(ValueError, match="matched solo and candidate"):
            render_ablation(("qmm",), {(): rows, ("qmm",): case})
    with pytest.raises(ValueError, match="duplicate"):
        render_ablation(("qmm",), {(): rows, ("qmm",): (*rows, rows[0])})
    with pytest.raises(ValueError, match="nonempty output token IDs"):
        render_ablation(("qmm",), {(): rows, ("qmm",): _records(solo=(), batched=())})
