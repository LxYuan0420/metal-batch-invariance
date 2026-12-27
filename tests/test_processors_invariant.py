"""Check vLLM-Metal sampling processors, grammar masks and request-local random draws."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status

pytestmark = pytest.mark.metal
_RAW = (4.0, 3.5, 2.0, 1.0, -1.0, 0.0)
_MASKED = float("-inf")


@pytest.fixture(scope="module")
def route() -> Iterator[ModuleType]:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    if importlib.util.find_spec("vllm_metal") is None:
        pytest.skip("install vllm-metal to exercise its serving sampler")
    torch = importlib.import_module("torch")
    # Mixed batches use the CPU global generator for rows without a request seed.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        yield importlib.import_module("vllm_metal.v1.sampling_batch")


def _placements() -> Iterator[tuple[int, int]]:
    for width in (1, 2, 7, 32):
        for slot in sorted({0, width // 2, width - 1}):
            yield width, slot


def _batch(
    route: ModuleType,
    target: Any,
    output: list[int],
    width: int,
    slot: int,
) -> tuple[Any, Any]:
    """Build real metadata, varying the neighbors' histories, logits and request state."""
    torch = importlib.import_module("torch")
    vocab = len(_RAW)
    neighbor = route.SamplingParams(
        temperature=1.0,
        seed=19,
        top_p=0.6,
        top_k=3,
        min_p=0.2,
        allowed_token_ids=[vocab - 1],
        stop_token_ids=[0],
        min_tokens=5,
        logit_bias={3: 4.0},
        _bad_words_token_ids=[[2]],
        presence_penalty=0.25,
        frequency_penalty=0.5,
        repetition_penalty=1.5,
    )
    requests = [neighbor] * width
    prompts = [[i % vocab] for i in range(width)]
    histories = [[(i + 1) % vocab] for i in range(width)]
    rows = torch.eye(vocab, dtype=torch.float32)[torch.arange(width) % vocab]
    requests[slot], prompts[slot], histories[slot] = target, [4, 3], output
    rows[slot] = torch.tensor(_RAW)
    batch = route.SamplingBatch(
        requests,
        prompts,
        histories,
        vocab_size=vocab,
        generators={
            i: route.create_request_generator(req)
            for i, req in enumerate(requests)
            if req.seed is not None
        },
    )
    return batch.make_sampling_metadata(), rows


@pytest.mark.parametrize(
    ("options", "history", "expected"),
    [
        ({"allowed_token_ids": [2, 4]}, [0, 0, 3], (_MASKED, _MASKED, 2, _MASKED, -1, _MASKED)),
        ({"logit_bias": {2: 3.0}}, [0, 0, 3], (4, 3.5, 5, 1, -1, 0)),
        ({"stop_token_ids": [0], "min_tokens": 4}, [0, 0, 3], (_MASKED, 3.5, 2, 1, -1, 0)),
        ({"stop_token_ids": [0], "min_tokens": 3}, [0, 0, 3], _RAW),
        # The runner receives the tokenized bad words in SamplingParams.
        ({"_bad_words_token_ids": [[3, 0], [2]]}, [3], (_MASKED, 3.5, _MASKED, 1, -1, 0)),
        ({"_bad_words_token_ids": [[3, 0], [2]]}, [1], (4, 3.5, _MASKED, 1, -1, 0)),
        ({"presence_penalty": 1.0}, [0, 0, 3], (3, 3.5, 2, 0, -1, 0)),
        ({"frequency_penalty": 0.5}, [0, 0, 3], (3, 3.5, 2, 0.5, -1, 0)),
        ({"repetition_penalty": 2.0}, [0, 0, 3], (2, 3.5, 2, 0.5, -2, 0)),
    ],
    ids=(
        "allow",
        "bias",
        "minimum-pending",
        "minimum-reached",
        "banned-suffix",
        "other-suffix",
        "presence",
        "frequency",
        "repetition",
    ),
)
def test_greedy_processors(
    route: ModuleType,
    options: dict[str, object],
    history: list[int],
    expected: tuple[float, ...],
) -> None:
    target = route.SamplingParams(
        temperature=0, logprob_token_ids=list(range(len(_RAW))), **options
    )
    sampler = route.Sampler(logprobs_mode="processed_logits")
    for width, slot in _placements():
        metadata, rows = _batch(route, target, history, width, slot)
        result = sampler(rows, metadata)
        assert tuple(result.logprobs_tensors.logprobs[slot, 1:].tolist()) == expected
        assert result.sampled_token_ids[slot].item() == expected.index(max(expected))


@pytest.mark.parametrize(
    ("temperature", "filters"),
    [(1.0, {"top_k": 2}), (1.0, {"top_p": 0.70}), (1.0, {"min_p": 0.5}), (0.5, {"top_k": 2})],
)
def test_cpu_seeded_filters(
    route: ModuleType, temperature: float, filters: dict[str, float]
) -> None:
    # Top-2, 70% cumulative mass or 50% of the best probability all keep IDs 0 and 1.
    target = route.SamplingParams(
        temperature=temperature,
        seed=7,
        logprob_token_ids=list(range(len(_RAW))),
        **filters,
    )
    sampler = route.Sampler(logprobs_mode="processed_logits")
    reference = []
    for width, slot in _placements():
        metadata, rows = _batch(route, target, [], width, slot)
        draws = []
        for _ in range(12):
            result = sampler(rows.clone(), metadata)
            assert result.logprobs_tensors.logprobs[slot, 1:].tolist() == [
                _RAW[0] / temperature,
                _RAW[1] / temperature,
                *([_MASKED] * (len(_RAW) - 2)),
            ]
            draws.append(result.sampled_token_ids[slot].item())
        if width == 1:
            assert set(draws) == {0, 1}
            reference = draws
        else:
            assert draws == reference


@pytest.mark.parametrize("mode", ["raw_logprobs", "processed_logits", "processed_logprobs"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_top_p_one_preserves_finite_tail(route: ModuleType, mode: str, temperature: float) -> None:
    """A neighboring nucleus filter must not mask a finite logit in a disabled row."""
    from importlib.metadata import version

    torch = importlib.import_module("torch")
    sampler = route.Sampler(mode)
    target = route.SamplingParams(temperature=temperature, seed=8, logprob_token_ids=[2])
    neighbor = route.SamplingParams(temperature=1, seed=9, top_p=0.6)
    logits = torch.tensor([[1.0, 0.0, -120.0]])
    scores = []
    sampled = []
    for requests in ([target], [neighbor, target]):
        width = len(requests)
        batch = route.SamplingBatch(
            requests,
            [[0]] * width,
            [[] for _ in requests],
            vocab_size=3,
            generators={
                i: route.create_request_generator(req)
                for i, req in enumerate(requests)
                if req.temperature > 0
            },
        )
        result = sampler(logits.repeat(width, 1), batch.make_sampling_metadata())
        sampled.append(result.sampled_token_ids[-1].item())
        scores.append(result.logprobs_tensors.logprobs[-1].tolist())
    expected = logits if mode == "processed_logits" else logits.log_softmax(dim=-1)
    assert sampled[0] == sampled[1]
    if temperature == 0:
        assert sampled[0] == 0
    assert scores[0] == [expected[0, sampled[0]].item(), expected[0, 2].item()]
    assert scores[1][0] == scores[0][0]
    if (
        mode != "raw_logprobs"
        and scores[1][1] == _MASKED
        and version("vllm").split("+")[0] == "0.34.0"
    ):
        pytest.xfail("stock vLLM 0.34.0 masks an underflowing tail when a neighbor enables top-p")
    assert scores[1] == scores[0]


@pytest.mark.usefixtures("route")
@pytest.mark.parametrize("width", [1, 2, 7, 32])
def test_grammar_masks_follow_decode_and_prefill_requests(width: int) -> None:
    """Forbid each raw winner and check every token, including unconstrained prefill rows."""
    mx = importlib.import_module("mlx.core")
    scheduler = importlib.import_module("vllm.v1.core.sched.output")
    runner = importlib.import_module("vllm_metal.v1.model_runner")
    params = importlib.import_module("vllm").SamplingParams(temperature=0)
    applier = importlib.import_module(
        "vllm_metal.v1.structured_output"
    ).MetalStructuredOutputApplier

    vocab = 65  # Cross two 32-token mask-word boundaries.
    prefill = runner.PrefillRequest("prefill", [1, 2, 3], params, [[0]], None, 3, 0, [1, 2, 3])
    state = runner.RequestState([1], 1, params)
    decode = [(f"decode-{slot}", state) for slot in range(width - 1)]
    lengths = [*range(width), width + 2]
    rows = np.arange((width + 2) * vocab, dtype=np.float32).reshape(1, -1, vocab)
    expected = rows.copy()
    # The scheduler's mask order differs from the packed logit order. Each mask
    # permits one distinct token, including IDs above the first mask word.
    constrained = [(prefill.req_id, width + 1, 33)]
    for slot in sorted({0, width // 2, width - 2}, reverse=True):
        if 0 <= slot < len(decode):
            constrained.append((decode[slot][0], slot, slot + 1))
    masks = np.zeros((len(constrained), (vocab + 31) // 32), dtype=np.uint32)
    for index, (_, row, token) in enumerate(constrained):
        masks[index, token // 32] = np.uint32(1) << np.uint32(token % 32)
        expected[0, row, :] = -np.inf
        expected[0, row, token] = rows[0, row, token]
    grammar = scheduler.GrammarOutput([name for name, _, _ in constrained], masks.view(np.int32))
    result = applier(mask_stride=1).apply_paged(
        scheduler.SchedulerOutput.make_empty(),
        grammar,
        decode,
        [prefill],
        lengths,
        len(decode),
        mx.array(rows),
    )
    np.testing.assert_array_equal(np.asarray(result), expected)


@pytest.mark.parametrize("filters", [{}, {"top_k": 2}, {"top_p": 0.51}, {"min_p": 0.85}])
def test_seeded_native_draws_follow_the_request_across_slots(
    route: ModuleType,
    filters: dict[str, float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the draw fixed when neighbors activate sorting or consume other random streams."""
    mx = importlib.import_module("mlx.core")
    params = route.SamplingParams
    sampler = route.Sampler()

    def forbid_torch_fallback(*args: object, **kwargs: object) -> None:
        pytest.fail("eligible native sampling fell back to the CPU sampler")

    monkeypatch.setattr(sampler, "forward", forbid_torch_fallback)
    # Four finite logits span two 1024-token blocks of the GPU sampler.
    vocab = 1025
    live = [0, 1, 1023, 1024]
    target_logits = np.full(vocab, -np.inf, dtype=np.float32)
    target_logits[live] = [0.9, 1.2, 1.0, 1.1]
    target = params(temperature=1.0 if filters else 0.5, seed=41, **filters)
    greedy = params(temperature=0)
    random_neighbor = params(temperature=0.8, top_k=3, min_p=0.1, top_p=0.75)
    seeded_neighbor = params(temperature=1.5, seed=19, top_p=0.85)

    def draws(width: int, slot: int) -> list[int]:
        requests = [greedy] * width
        requests[slot] = target
        if width > 1:
            requests[(slot + 1) % width] = random_neighbor
        if width > 2:
            requests[(slot + 2) % width] = seeded_neighbor
        key_calls = 0

        def next_engine_key() -> object:
            nonlocal key_calls
            key_calls += 1
            return mx.random.key(width * vocab + slot + key_calls)

        rows = np.zeros((width, vocab), dtype=np.float32)
        rows[np.arange(width), np.arange(width)] = 1.0
        rows[slot] = target_logits
        generators = {
            i: route.create_request_generator(req)
            for i, req in enumerate(requests)
            if req.seed is not None
        }
        tokens = []
        for position in range(16):
            histories = [[i] * ((i + position) % 5) for i in range(width)]
            histories[slot] = [0] * position
            batch = route.SamplingBatch(
                requests, [[0]] * width, histories, vocab_size=vocab, generators=generators
            )
            output = route.sample_from_logits(
                mx.array(rows), batch, sampler, next_native_rng_key=next_engine_key
            )
            tokens.append(output.token_ids[slot])
        assert key_calls == (len(tokens) if width > 1 else 0)
        return tokens

    reference = draws(1, 0)
    if filters:
        assert set(reference) == {1, 1024}
    else:
        assert set(reference) <= set(live) and len(set(reference)) > 1
    for width, slot in _placements():
        if width > 1:
            assert draws(width, slot) == reference


def test_native_top_p_one_keeps_top_k_candidates(route: ModuleType) -> None:
    """A neighbor's nucleus cutoff cannot remove the probe's eligible top-k tokens."""
    from importlib.metadata import version

    mx = importlib.import_module("mlx.core")
    probe = [0.0, -20.0, -21.0, -100.0]
    expected = [0.0, -20.0, -21.0, _MASKED]
    for cutoffs in ([1.0], [0.5, 1.0]):
        width = len(cutoffs)
        values, ids = route.SamplingBatch._sorted_candidate_logits(
            mx.array([probe] * width), [3] * width, cutoffs, [0.0] * width
        )
        assert ids.tolist()[-1] == [0, 1, 2, 3]
        rows = values.tolist()
        if width > 1:
            assert rows[0] == [0.0, _MASKED, _MASKED, _MASKED]
            if rows[1] == rows[0] and version("vllm-metal").split("+")[0] == "0.34.0":
                pytest.xfail(
                    "stock vLLM-Metal 0.34.0 masks a rounded cumulative mass of one at p=1"
                )
        assert rows[-1] == expected
