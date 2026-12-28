"""Exercise the measured-run JSONL contract across supported record shapes."""

from array import array
from collections.abc import Iterator, Sequence
from dataclasses import replace
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mbi.manifest import SCHEMA_VERSION, InvariantManifest, RunManifest
from mbi.store import read_run, write_run
from mbi.types import Completion, Generation, RepeatControl, Sampling, TokenLogprob

_VOCAB_ID = st.integers(min_value=0, max_value=150_000)
_LOGPROB = st.one_of(st.sampled_from([-0.0, 0.0]), st.floats(min_value=-100, max_value=0))
_TEXT = st.text(alphabet='ab é\u0301漢🍎\n\t"\\', max_size=12)


@pytest.fixture(scope="module")
def manifest_templates() -> tuple[RunManifest, ...]:
    fixtures = Path(__file__).with_name("fixtures")
    return tuple(
        read_run(fixtures / name)[0] for name in ("fake-v1-1.jsonl", "mlx-lm-qwen2.5-smoke.jsonl")
    )


@st.composite
def _completions(draw: st.DrawFn, max_tokens: int, top_k: int, return_top: bool) -> Completion:
    candidate = st.builds(TokenLogprob, token_id=_VOCAB_ID, logprob=_LOGPROB)
    step = st.lists(candidate, min_size=1, max_size=top_k, unique_by=attrgetter("token_id"))
    steps = draw(st.lists(step, max_size=max_tokens))
    ranked = tuple(tuple(sorted(items, key=lambda t: (-t.logprob, t.token_id))) for items in steps)
    return Completion(
        tuple(items[0].token_id for items in ranked),
        tuple(items[0].logprob for items in ranked),
        ranked if return_top else (),
        draw(_TEXT) if steps else "",
    )


def _stored_floats(rows: Sequence[Generation]) -> Iterator[float]:
    for row in rows:
        yield row.latency_s
        yield from (value for value in row.completion.chosen_logprobs if value is not None)
        for step in row.completion.top_logprobs:
            yield from (item.logprob for item in step)


@given(data=st.data())
def test_property_run_round_trip_preserves_records_and_bits(
    manifest_templates: tuple[RunManifest, ...], data: st.DataObject
) -> None:
    base = data.draw(st.sampled_from(manifest_templates))
    sizes = data.draw(st.sampled_from([(1,), (1, 2), (1, 8)]))
    trials = data.draw(st.integers(0, 5))
    settings = Sampling(
        max_tokens=data.draw(st.integers(1, 4)),
        top_logprobs=data.draw(st.integers(1, 3)),
        seed=data.draw(st.integers(0, 2**31 - 1)),
    )
    enabled = data.draw(st.booleans())
    ops = ("mlx_lm.greedy_sampling",) if enabled and base.backend == "mlx-lm" else ()
    prompt_ids = data.draw(st.lists(_TEXT, min_size=1, max_size=2))
    manifest = replace(
        base,
        schema_version=SCHEMA_VERSION,
        batch_sizes=sizes,
        slots="last",
        sampling=settings,
        limit=len(prompt_ids),
        prompt_count=len(prompt_ids),
        repeat_control=trials,
        invariant=InvariantManifest(enabled, ops),
    )
    completions = _completions(settings.max_tokens, settings.top_logprobs, base.backend == "fake")
    rows = []
    for size in sizes:
        for index, suffix in enumerate(prompt_ids):
            completion = data.draw(completions)
            rows.append(
                Generation(
                    prompt_id=f"p{index}-{suffix}",
                    prompt_index=index,
                    slot=size - 1,
                    batch_size=size,
                    completion=completion,
                    latency_s=data.draw(st.floats(0, 10)),
                    output_tokens=len(completion.token_ids),
                    prompt_tokens=data.draw(st.none() | st.integers(1, 2048)),
                    repeat_control=RepeatControl(data.draw(st.integers(0, trials)), trials)
                    if trials
                    else None,
                )
            )

    with TemporaryDirectory() as directory:
        first = Path(directory) / "run.jsonl"
        second = Path(directory) / "copy.jsonl"
        write_run(first, manifest, rows)
        decoded = read_run(first)
        assert decoded == (manifest, tuple(rows))
        # Dataclass equality cannot distinguish positive and negative zero.
        assert (
            array("d", _stored_floats(decoded[1])).tobytes()
            == array("d", _stored_floats(rows)).tobytes()
        )
        write_run(second, *decoded)
        assert second.read_bytes() == first.read_bytes()
