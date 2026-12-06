from mbi.backends.fake import FakeBackend
from mbi.types import Sampling


def test_same_prompt_is_stable_until_the_batch_grows() -> None:
    prompts = ["alpha", "beta", "gamma", "delta"]
    alone = FakeBackend().generate([prompts[0]], sampling=Sampling(max_tokens=6, seed=1))
    again = FakeBackend().generate([prompts[0]], sampling=Sampling(max_tokens=6, seed=9))
    assert alone[0].token_ids == again[0].token_ids
    packed = FakeBackend().generate(prompts, sampling=Sampling(max_tokens=6))
    assert packed[0].token_ids == alone[0].token_ids
    assert len(packed[0].top_logprobs[0]) == 2


def test_a_large_batch_flips_one_token_at_the_chosen_slot() -> None:
    prompts = ["alpha", "beta", "gamma", "delta"]
    sampling = Sampling(max_tokens=6, top_logprobs=1)
    steady = FakeBackend().generate([prompts[0]], sampling=sampling)[0]
    flipped = FakeBackend(diverge_at=3, slot_flip=0).generate(prompts, sampling=sampling)
    assert flipped[0].token_ids[3] != steady.token_ids[3]
    assert flipped[0].token_ids[:3] == steady.token_ids[:3]
    solo = FakeBackend().generate([prompts[1]], sampling=sampling)[0]
    assert flipped[1].token_ids == solo.token_ids
    assert flipped[0].chosen_logprobs[3] < steady.chosen_logprobs[3]
    assert len(flipped[0].top_logprobs[0]) == 1
    backend = FakeBackend()
    backend.close()
    backend.close()
