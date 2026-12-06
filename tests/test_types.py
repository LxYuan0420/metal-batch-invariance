import pytest
from mbi.types import Completion, Generation, Prompt, PromptCategory, Sampling, TokenLogprob


def test_sampling_is_greedy_only() -> None:
    sampling = Sampling()
    assert sampling.temperature == 0.0
    assert sampling.max_tokens == 64
    with pytest.raises(ValueError):
        Sampling(temperature=0.7)
    with pytest.raises(ValueError):
        Sampling(max_tokens=0)
    with pytest.raises(ValueError):
        Sampling(top_logprobs=0)


def test_completion_lengths_must_agree() -> None:
    Completion(token_ids=(1,), chosen_logprobs=(-0.1,), top_logprobs=(), text="1")
    with pytest.raises(ValueError):
        Completion(token_ids=(1,), chosen_logprobs=(), top_logprobs=(), text="")
    with pytest.raises(ValueError):
        Completion(
            token_ids=(1, 2),
            chosen_logprobs=(-0.1, -0.2),
            top_logprobs=((TokenLogprob(1, -0.1),),),
            text="1 2",
        )


def test_generation_rejects_a_slot_outside_the_batch() -> None:
    completion = Completion(token_ids=(1,), chosen_logprobs=(-0.2,), top_logprobs=(), text="1")
    Generation(
        prompt_id="p000",
        prompt_index=0,
        slot=0,
        batch_size=1,
        completion=completion,
        latency_s=0.0,
        output_tokens=1,
    )
    with pytest.raises(ValueError):
        Generation(
            prompt_id="p000",
            prompt_index=0,
            slot=1,
            batch_size=1,
            completion=completion,
            latency_s=0.0,
            output_tokens=1,
        )
    with pytest.raises(ValueError):
        Generation(
            prompt_id="p000",
            prompt_index=0,
            slot=0,
            batch_size=0,
            completion=completion,
            latency_s=0.0,
            output_tokens=1,
        )
    with pytest.raises(ValueError):
        Generation(
            prompt_id="p000",
            prompt_index=0,
            slot=0,
            batch_size=1,
            completion=completion,
            latency_s=0.0,
            output_tokens=2,
        )
    with pytest.raises(ValueError):
        Generation(
            prompt_id="p000",
            prompt_index=0,
            slot=0,
            batch_size=1,
            completion=completion,
            latency_s=-1.0,
            output_tokens=1,
        )


def test_prompt_category_round_trip() -> None:
    prompt = Prompt("p000", 0, PromptCategory.SHORT, "The capital of France is")
    assert PromptCategory(prompt.category.value) is PromptCategory.SHORT
    with pytest.raises(ValueError):
        Prompt("", 0, PromptCategory.SHORT, "x")
    with pytest.raises(ValueError):
        Prompt("p000", -1, PromptCategory.SHORT, "x")
    with pytest.raises(ValueError):
        Prompt("p000", 0, PromptCategory.SHORT, "")
