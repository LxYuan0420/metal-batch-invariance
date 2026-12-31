"""Check the cold, mixed-primer and hot request protocol without a Metal worker."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
from mbi.cache_probe import probe


class Engine:
    def __init__(
        self,
        at: int = 0,
        modify: Callable[[list[SimpleNamespace]], None] | None = None,
    ) -> None:
        self.calls: list[list[list[int]]] = []
        self.resets: list[int] = []
        self.at, self.modify = at, modify

    def reset_prefix_cache(self) -> bool:
        self.resets.append(len(self.calls))
        return True

    def generate(
        self, requests: list[dict[str, list[int]]], params: SimpleNamespace, *, use_tqdm: bool
    ) -> list[SimpleNamespace]:
        assert not use_tqdm and params.ignore_eos and not params.detokenize
        assert params.temperature == params.seed == 0
        rows = [request["prompt_token_ids"] for request in requests]
        call = len(self.calls)
        self.calls.append(rows)
        hot = call % 5 in (2, 4)
        size = params.max_tokens
        assert size == (1 if call % 5 in (1, 3) else 16)
        outputs = []
        for row in rows:
            hit = len(row) - 17 if hot and self.resets else 0
            ids = range(getattr(params, "logprobs", 0))
            steps = [
                {i: SimpleNamespace(logprob=-float(i)) for i in (reversed(ids) if hot else ids)}
                for _ in range(size)
            ]
            choice = SimpleNamespace(token_ids=[0] * size, logprobs=steps)
            outputs.append(
                SimpleNamespace(prompt_token_ids=row, outputs=[choice], num_cached_tokens=hit)
            )
        if call == self.at and self.modify is not None:
            self.modify(outputs)
        return outputs


def test_controls_use_the_same_requests_and_only_primed_targets_hit() -> None:
    control, cached = Engine(), Engine()
    cold = probe(control, SimpleNamespace, caching=False)
    hot = probe(cached, SimpleNamespace, caching=True)
    assert not control.resets
    assert cached.resets == [i for i in range(100) if i % 5 in (0, 1, 3)]
    assert cached.calls == control.calls
    assert cached.calls[0][0][:4] == [2201, 5758, 2011, 4439]
    assert [row["prefix"] for row in hot] == [n for n in (16, 32, 64, 128) for _ in range(5)]
    for i, (off, on) in enumerate(zip(cold, hot, strict=True)):
        target, mixed, repeated, single, last = cached.calls[5 * i : 5 * i + 5]
        length = len(target[0]) - 17
        trial = i % 5
        primer, other = mixed if trial % 2 == 0 else reversed(mixed)
        assert target == repeated == last and single == [primer]
        assert len(other) == 105 and len(primer) == length + 5
        assert target[0][:length] == primer[:length] and target[0][length] != primer[length]
        assert off == dict(
            prefix=length,
            hit=0,
            first_token=None,
            first_score=None,
            first_top=None,
            primer_first_token=None,
            primer_first_score=None,
            primer_first_top=None,
        )
        assert on == {**off, "hit": length}


def test_first_differences_distinguish_signed_zero_and_alternative_ids() -> None:
    def change(rows: list[SimpleNamespace]) -> None:
        choice = rows[0].outputs[0]
        step = choice.logprobs[1]
        step[5] = step.pop(4)
        choice.logprobs[3][0].logprob = 0.0
        choice.token_ids[5] = 1

    results = probe(Engine(2, change), SimpleNamespace, caching=True)
    assert results[0] == dict(
        prefix=16,
        hit=16,
        first_token=5,
        first_score=3,
        first_top=1,
        primer_first_token=5,
        primer_first_score=3,
        primer_first_top=1,
    )


@pytest.mark.parametrize(
    ("call", "modify", "message"),
    [
        (0, lambda batch: delattr(batch[0], "num_cached_tokens"), "cached tokens"),
        (0, lambda batch: batch[0].outputs[0].logprobs[2].pop(1), "top-five"),
        (1, lambda batch: batch.reverse(), "reordered"),
        (1, lambda batch: setattr(batch[1], "num_cached_tokens", 16), "cached tokens"),
        (1, lambda batch: batch[0].outputs[0].token_ids.clear(), "full-length"),
        (4, lambda batch: setattr(batch[0], "num_cached_tokens", 8), "cached tokens"),
        (2, lambda batch: setattr(batch[0], "num_cached_tokens", 0), "cached tokens"),
        (2, lambda batch: batch[0].outputs[0].token_ids.pop(), "full-length"),
    ],
)
def test_incomplete_experiment_is_rejected(
    call: int, modify: Callable[[list[SimpleNamespace]], None], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        probe(Engine(call, modify), SimpleNamespace, caching=True)


def test_reset_failure_stops_before_generation() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        probe(SimpleNamespace(reset_prefix_cache=lambda: False), SimpleNamespace, caching=True)
