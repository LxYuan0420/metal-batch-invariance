"""Check causal targets, stop handling and both real MLX-LM score paths."""

from contextlib import closing
from pathlib import Path

import pytest
from examples.rl_parity import measure, teacher_inputs
from mbi import invariant
from mbi.backends import mlx_sampling
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.types import Sampling


def test_teacher_inputs_predict_the_next_token_without_scoring_padding() -> None:
    prompts = [[10, 11, 12], [20], [30, 31]]
    emitted = [[13, 14, 15], [], [32]]
    rows, spans = teacher_inputs(prompts, emitted)
    assert rows == [[10, 11, 12, 13, 14], [20, 0, 0, 0, 0], [30, 31, 0, 0, 0]]
    assert [row[span] for row, span in zip(rows, spans, strict=True)] == [
        [12, 13, 14],
        [],
        [31],
    ]


@pytest.mark.metal
@pytest.mark.parametrize("enabled", [False, True])
def test_parity_scores_only_emitted_tokens(tiny_llama: Path, enabled: bool) -> None:
    # Tied one-hot embeddings predict the last real token. The first row stops
    # immediately and must not contribute any padding or EOS score to the mean.
    with closing(MlxLmBackend(str(tiny_llama))) as backend:
        run = measure(backend, ["red </s>", "blue"], Sampling(max_tokens=3), enabled=enabled)
        assert run.operations == ((mlx_sampling.OPERATION,) if enabled else ())
        assert run.token_ids == [[], [3, 3, 3]]
        assert run.metrics.tokens == run.metrics.exact == 3
        assert run.metrics.mean_kl == run.metrics.max_abs_gap == 0.0
        assert not invariant.is_enabled()
        with pytest.raises(ValueError, match="all requests stopped"):
            measure(backend, ["red </s>"], Sampling(max_tokens=2), enabled=enabled)
        assert not invariant.is_enabled()


@pytest.mark.metal
def test_full_logits_have_a_size_guard(tiny_llama: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("examples.rl_parity._MAX_SCORE_ELEMENTS", 1)
    with (
        closing(MlxLmBackend(str(tiny_llama))) as backend,
        pytest.raises(ValueError, match="reduce batch size"),
    ):
        measure(backend, ["blue"], Sampling(max_tokens=2), enabled=False)
