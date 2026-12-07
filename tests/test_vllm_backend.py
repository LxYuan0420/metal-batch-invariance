import importlib.util

import pytest
from mbi.backends import vllm_metal
from mbi.backends.vllm_metal import VllmMetalBackend, completion_from_output
from mbi.types import Sampling


class _Entry:
    def __init__(self, logprob: float) -> None:
        self.logprob = logprob


class _Choice:
    def __init__(self) -> None:
        self.token_ids = [3, 4]
        self.text = "ok"
        self.logprobs = ({3: _Entry(-0.1), 9: _Entry(-1.0)}, {4: _Entry(-0.25)})


class _Output:
    def __init__(self) -> None:
        self.outputs = [_Choice()]


def test_completion_reads_the_sampled_logprob() -> None:
    row = completion_from_output(_Output())
    assert row.token_ids == (3, 4)
    assert row.chosen_logprobs[0] == pytest.approx(-0.1)
    assert row.chosen_logprobs[1] == -0.25
    assert row.top_logprobs[0][0].token_id == 3
    assert row.text == "ok"
    with pytest.raises(ValueError):
        completion_from_output(object())


@pytest.mark.parametrize(
    ("logprobs", "error"),
    [
        (None, "0 logprob steps for 2 tokens"),
        ([{3: _Entry(-0.1)}], "1 logprob steps for 2 tokens"),
        ([{3: _Entry(-0.1)}, None], "chosen logprob for token 4 at step 1"),
        ([{3: _Entry(-0.1)}, {9: _Entry(-0.5)}], "chosen logprob for token 4 at step 1"),
    ],
)
def test_missing_chosen_measurement_fails(logprobs: object, error: str) -> None:
    from types import SimpleNamespace

    choice = SimpleNamespace(token_ids=[3, 4], logprobs=logprobs)
    with pytest.raises(ValueError, match=error):
        completion_from_output(SimpleNamespace(outputs=[choice]))


def test_missing_vllm_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        VllmMetalBackend("toy")
    with pytest.raises(ValueError):
        VllmMetalBackend("")


def test_generate_requests_greedy_logprobs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class Params:
        def __init__(self, **kwargs: object) -> None:
            seen["params"] = kwargs

    class Engine:
        def __init__(self, **kwargs: object) -> None:
            seen["engine"] = kwargs

        def generate(
            self,
            prompts: list[str],
            params: object,
            use_tqdm: bool = False,
        ) -> list[object]:
            seen["prompts"] = prompts
            seen["use_tqdm"] = use_tqdm
            return [_Output()]

    monkeypatch.setattr(vllm_metal, "_vllm_symbols", lambda: (Engine, Params))
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    backend = VllmMetalBackend("toy", max_num_seqs=8)
    rows = backend.generate(["hello"], sampling=Sampling(max_tokens=4, top_logprobs=2, seed=7))
    assert rows[0].token_ids == (3, 4)
    assert seen["prompts"] == ["hello"]
    assert seen["use_tqdm"] is False
    params = seen["params"]
    assert isinstance(params, dict)
    assert params["temperature"] == 0.0
    assert params["max_tokens"] == 4
    assert params["logprobs"] == 2
    assert params["seed"] == 7
    engine = seen["engine"]
    assert isinstance(engine, dict)
    assert engine["enable_prefix_caching"] is False
    assert engine["max_num_seqs"] == 8
    with pytest.raises(ValueError, match="batch size 9 exceeds max_num_seqs=8"):
        backend.generate(["hello"] * 9, sampling=Sampling())
    assert seen["prompts"] == ["hello"]
    backend.close()
    assert backend._llm is None
