import importlib.util
from types import SimpleNamespace

import pytest
from mbi import invariant
from mbi.backends import mlx_lm, mlx_sampling
from mbi.backends.mlx_lm import MlxLmBackend, completions_from_batch
from mbi.types import Sampling


def test_batch_rows_keep_chosen_logprobs_only() -> None:
    rows = completions_from_batch([[7, 8]], [[-0.2, -0.4]], ["ok"])
    assert rows[0].token_ids == (7, 8)
    assert rows[0].chosen_logprobs == (-0.2, -0.4)
    assert rows[0].top_logprobs == ()
    with pytest.raises(ValueError):
        completions_from_batch(None, [[-0.1]], ["x"])
    with pytest.raises(ValueError):
        completions_from_batch([[1, 2]], [[-0.1]], ["x"])
    with pytest.raises(ValueError, match="non-finite"):
        completions_from_batch([[1]], [[float("nan")]], ["x"])


def test_missing_mlx_lm_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        MlxLmBackend("toy")
    with pytest.raises(ValueError):
        MlxLmBackend("")


def test_generate_asks_for_a_full_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class Response:
        def __init__(self) -> None:
            self.token_ids = [[1]]
            self.logprobs = [[-0.3]]
            self.texts = ["a"]

    def batch_generate(*_args: object, **kwargs: object) -> Response:
        seen["kwargs"] = kwargs
        return Response()

    class Tokenizer:
        bos_token = "<s>"

        def encode(self, prompt: str, *, add_special_tokens: bool) -> list[int]:
            seen["prompt"] = prompt
            seen["special"] = add_special_tokens
            if prompt == "longer":
                return [9, 9]
            return [9]

    def load_pair(model_id: str) -> tuple[object, Tokenizer]:
        seen["model"] = model_id
        return object(), Tokenizer()

    module = SimpleNamespace(load=load_pair, batch_generate=batch_generate)

    def import_module(name: str) -> object:
        if name == "mlx.core":
            return SimpleNamespace(clear_cache=lambda: clears.append(True))
        assert name == "mlx_lm"
        return module

    monkeypatch.setattr(mlx_lm.importlib, "import_module", import_module)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    clears: list[bool] = []
    backend = MlxLmBackend("repo/model")
    backend.close()
    assert not clears
    backend.prepare(1, Sampling())
    with pytest.raises(ValueError, match="cannot start decoding in one batch"):
        backend.generate(["hi", "longer"], sampling=Sampling())
    rows = backend.generate(["hi"], sampling=Sampling(max_tokens=5))
    assert rows[0].token_ids == (1,)
    assert seen["model"] == "repo/model"
    assert seen["prompt"] == "hi"
    assert seen["special"] is True
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["max_tokens"] == 5
    assert kwargs["return_logprobs"] is True
    assert kwargs["completion_batch_size"] == 1
    backend.generate(["<s>hi"], sampling=Sampling())
    assert seen["special"] is False
    backend.close()
    backend.close()
    assert clears == [True]


def test_sampling_replacement_tracks_open_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    original = mlx_sampling.batch_options
    first = MlxLmBackend("one")
    try:
        assert mlx_sampling.batch_options is original
        with invariant.use_invariant():
            second = MlxLmBackend("two")
            try:
                assert invariant.snapshot() == (True, (mlx_sampling.OPERATION,))
                first.close()
                assert mlx_sampling.batch_options is not original
                assert invariant.supports(mlx_sampling.OPERATION, (8, 257), "bfloat16")
            finally:
                second.close()
            assert mlx_sampling.batch_options is original
            assert invariant.snapshot() == (True, ())
    finally:
        first.close()
