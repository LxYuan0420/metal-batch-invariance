"""Verify the measurement rejects a plain run mislabeled as speculative."""

import hashlib
from types import SimpleNamespace

import pytest
from examples.spec_decode import OUTPUT_TOKENS, _record


def _request(accepted: int, drafted: int) -> SimpleNamespace:
    stats = {
        "num_accepted_draft_tokens": accepted,
        "num_draft_tokens": drafted,
        "per_step_drafted": [3, 1],
    }
    choice = SimpleNamespace(
        token_ids=list(range(OUTPUT_TOKENS)),
        spec_decode_metrics=SimpleNamespace(to_dict=lambda: stats),
    )
    return SimpleNamespace(num_cached_tokens=0, outputs=[choice])


def test_matching_outputs_require_exercised_drafts() -> None:
    request = _request(2, 4)
    candidate = _record(request, speculative=True)
    assert (candidate["accepted"], candidate["drafted"]) == (2, 4)
    plain = _record(request, speculative=False)
    assert candidate["digest"] == plain["digest"]
    assert len(bytes.fromhex(candidate["digest"])) == hashlib.sha256().digest_size
    request.outputs[0].token_ids[-1] += 1
    assert _record(request, speculative=True)["digest"] != plain["digest"]
    request.outputs[0].spec_decode_metrics = None
    with pytest.raises(ValueError, match="missing speculative"):
        _record(request, speculative=True)


@pytest.mark.parametrize(("accepted", "drafted"), [(0, 4), (5, 4), (2, 3)])
def test_draft_counts_must_be_positive_and_complete(accepted: int, drafted: int) -> None:
    with pytest.raises(ValueError, match="draft"):
        _record(_request(accepted, drafted), speculative=True)
