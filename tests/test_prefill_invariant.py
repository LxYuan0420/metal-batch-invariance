"""Check the live region of the width experiment and the fresh-cache timing boundary."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from examples import bench_prefill


def test_padding_keeps_the_same_causal_keys_for_every_live_query() -> None:
    live = np.tri(9, dtype=bool)
    for q, k in ((9, 9), (9, 16), (16, 9), (16, 16)):
        mask = bench_prefill.causal_mask(q, k)
        assert mask.shape == (q, k)
        np.testing.assert_array_equal(mask[:9, :9], live)
        assert not mask[:, 9:].any()


def test_cost_counts_prefilled_tokens_and_excludes_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []

    def fresh(model: object, rows: list[list[int]], *, pad_short: bool) -> None:
        assert pad_short
        events.append("prefill")

    def times() -> Iterator[int]:
        while True:
            events.append("start")
            yield 0
            events.append("stop")
            yield 1_000_000_000

    class Clock:
        @staticmethod
        def synchronize() -> None:
            events.append("sync")

    monkeypatch.setattr(bench_prefill, "prefill", fresh)
    monkeypatch.setattr(bench_prefill, "perf_counter_ns", times().__next__)
    result = bench_prefill._cost(Clock, object(), [[1, 2, 3], [4, 5, 6]], pad_short=True)
    assert result["tokens_per_second"] == 6
    assert result["samples_ns"] == [1_000_000_000] * 7
    assert events == ["prefill", "sync"] + ["start", "prefill", "sync", "stop"] * 7


@pytest.mark.parametrize("option", ["--fixed-projections", "--pad-short"])
@pytest.mark.parametrize("args", [[], ["--model", "local", "--cpu"]])
def test_prefill_controls_require_a_metal_checkpoint(
    option: str, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        bench_prefill.main([option, *args])
    assert error.value.code == 2
    assert "require --model on Metal" in capsys.readouterr().err


@pytest.mark.metal
@pytest.mark.parametrize("fixed", [False, True])
def test_model_and_masked_span_report(
    fixed: bool,
    tiny_llama: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep the complete timing path within this checkpoint's 256-token context.
    monkeypatch.setattr(bench_prefill, "_TIMING_LENGTHS", (16, 32))
    args = ["--model", str(tiny_llama), "--batch-size", "2", "--limit", "2", "--timing"]
    if fixed:
        args.extend(["--fixed-projections", "--pad-short"])
    bench_prefill.main(args)
    data = json.loads(capsys.readouterr().out)
    assert data["pad_short"] is fixed
    assert data.get("fixed_projections", []) == (["matmul"] if fixed else [])
    assert [(row["prefix_tokens"], row["batch_size"]) for row in data["timing"]] == [
        (16, 1),
        (16, 2),
        (32, 1),
        (32, 2),
    ]
    short = data["attention"]["below_boundary"]
    assert short["live"] == 8
    assert all(r["words"] == 3 * 14 * 8 * 64 for r in short["mismatched_words"])
    rows = data["attention"]["mismatched_words"]
    assert len(rows) == 10
    assert all(row["masked_contents"] == 0 and row["words"] == 3 * 14 * 9 * 64 for row in rows)
    assert len(data["cache"]) == 2
    assert all(row["first_differing_layer"] is None for row in data["cache"])
