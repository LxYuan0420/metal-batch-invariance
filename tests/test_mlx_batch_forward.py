"""Exercise the actual mlx-lm tokenizer, batching, cache, and transformer on Metal."""

import importlib
import math
from contextlib import closing
from pathlib import Path
from struct import pack
from typing import Any

import pytest
from mbi import invariant
from mbi.backends import mlx_sampling
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.types import Sampling


@pytest.mark.metal
def test_target_tokens_reach_one_batched_forward(
    monkeypatch: pytest.MonkeyPatch, tiny_llama: Path
) -> None:
    mx = importlib.import_module("mlx.core")
    llama = importlib.import_module("mlx_lm.models.llama")
    calls: list[tuple[list[list[int]], Any]] = []
    forward = llama.Model.__call__

    def record(model: Any, tokens: Any, **kwargs: Any) -> Any:
        logits = forward(model, tokens, **kwargs)
        calls.append((tokens.tolist(), logits[:, -1, :]))
        return logits

    monkeypatch.setattr(llama.Model, "__call__", record)
    backend = MlxLmBackend(str(tiny_llama))
    target = "<s> red blue"
    expected = [1, 2, 3]
    try:
        for size in (1, 32):
            slot = size // 2
            prompts = ["green blue red green"] * size
            prompts[slot] = target
            calls.clear()
            rows = backend.generate(prompts, sampling=Sampling(max_tokens=2))
            prefill, first_decode = calls[:2]
            assert len(prefill[0]) == len(first_decode[0]) == size
            prefix = prefill[0][slot]
            assert prefix[:2] + first_decode[0][slot] == expected
            assert prefix[2:] == ([0, 0] if size > 1 else [])
            assert len(rows) == size
            for row, logits in zip(rows, first_decode[1], strict=True):
                token = mx.argmax(logits).item()
                assert row.token_ids[0] == token
                assert row.chosen_logprobs[0] == pytest.approx(
                    (logits[token] - mx.logsumexp(logits)).item()
                )
        early, survivor = backend.generate(["red </s>", target], sampling=Sampling(max_tokens=2))
        assert early.token_ids == early.chosen_logprobs == ()
        assert survivor.token_ids == (3, 3)
        assert len(survivor.chosen_logprobs) == 2
    finally:
        backend.close()


@pytest.mark.metal
def test_invariant_backend_uses_raw_winners_through_eos_compaction(
    monkeypatch: pytest.MonkeyPatch, tiny_llama: Path
) -> None:
    mx = importlib.import_module("mlx.core")
    llama = importlib.import_module("mlx_lm.models.llama")
    forward = llama.Model.__call__

    def near_ties(model: Any, tokens: Any, **kwargs: Any) -> Any:
        # Preserve the checkpoint's winning ID, but make the gaps small enough for
        # fp32 log-softmax to round every vocabulary entry to the same value.
        return forward(model, tokens, **kwargs).astype(mx.float32) * 1e-10

    monkeypatch.setattr(llama.Model, "__call__", near_ties)
    texts = ["red </s>", "<s> red", "<s> blue"]
    settings = Sampling(max_tokens=3)
    with closing(MlxLmBackend(str(tiny_llama))) as backend:
        stock = backend.generate(texts, sampling=settings)
        assert [row.token_ids[0] for row in stock] == [0, 0, 0]
        with invariant.use_invariant() as ops:
            assert mlx_sampling.OPERATION in ops
            early, red, blue = backend.generate(texts, sampling=settings)
        assert not invariant.is_enabled()
    assert early.token_ids == early.chosen_logprobs == ()
    assert red.token_ids == (2, 2, 2)
    assert blue.token_ids == (3, 3, 3)
    # The fixture has six tokens. All normalized logits round to -log(6) in fp32.
    for lp in (*red.chosen_logprobs, *blue.chosen_logprobs):
        assert pack("!f", lp) == pack("!f", -math.log(6))
