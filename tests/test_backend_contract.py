"""Exercise each backend through the same factory and public generation contract."""

import importlib.util

import pytest
from mbi.backends.open import open_backend, resolve_checkpoint
from mbi.types import Sampling


def test_checkpoint_resolution_keeps_nonlocal_model_names() -> None:
    assert resolve_checkpoint("http", ".") == "."
    assert resolve_checkpoint("fake", ".") == "."
    assert resolve_checkpoint("mlx-lm", "org/model") == "org/model"
    assert resolve_checkpoint("vllm-metal", "") == ""


@pytest.mark.parametrize(
    "name",
    [
        "fake",
        pytest.param("mlx-lm", marks=pytest.mark.metal),
        pytest.param("vllm-metal", marks=pytest.mark.metal),
    ],
)
def test_generation_contract(name: str, request: pytest.FixtureRequest) -> None:
    model = None
    if name != "fake":
        if name == "vllm-metal" and importlib.util.find_spec("vllm_metal") is None:
            pytest.skip("the optional vllm-metal engine is not installed")
        model = str(request.getfixturevalue("tiny_llama"))
    prompts = ["red", "blue"]
    backend = open_backend(
        name,
        model=model,
        diverge_at=None,
        max_num_seqs=len(prompts) if name == "vllm-metal" else None,
    )
    sampling = Sampling(max_tokens=2, top_logprobs=1)
    try:
        with pytest.raises(ValueError, match="at least one prompt"):
            backend.generate([], sampling=sampling)
        # Identify each row at the same batch width. Distinct reference tokens
        # make a reordered response observable without assuming B=1 invariance.
        expected = [
            backend.generate([prompt] * len(prompts), sampling=sampling)[0].token_ids
            for prompt in prompts
        ]
        assert expected[0] != expected[1]
        rows = backend.generate(prompts, sampling=sampling)
        assert [row.token_ids for row in rows] == expected
        for row in rows:
            assert len(row.chosen_logprobs) == len(row.token_ids) == sampling.max_tokens
        assert backend.generate(prompts, sampling=sampling) == rows
    finally:
        backend.close()
        backend.close()
