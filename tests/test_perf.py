import json
import os
import sys
from collections.abc import Callable
from contextlib import closing
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest
from mbi import invariant
from mbi.backends.fake import FakeBackend
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.mlx_sampling import OPERATION
from mbi.backends.vllm_metal import VllmMetalBackend
from mbi.cli import main
from mbi.perf import PeakMemory, mlx_peak_memory, run_perf
from mbi.prompts import build_prompts
from mbi.report import render_perf_markdown
from mbi.types import Completion, Sampling


def test_measured_pairs_exclude_warmup_and_alternate_order() -> None:
    now = 0.0
    seen: list[tuple[bool, tuple[str, ...]]] = []
    reset_at = []

    class TimedFake(FakeBackend):
        def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            nonlocal now
            enabled = invariant.is_enabled()
            seen.append((enabled, tuple(prompts)))
            now += 100.0 if len(seen) <= 2 else 2.0 if enabled else 1.0
            return super().generate(prompts, sampling=sampling)

    run = run_perf(
        TimedFake(),
        build_prompts(3),
        batch_sizes=(2,),
        model=None,
        mode="compare",
        warmups=1,
        repeats=6,
        sampling=Sampling(max_tokens=4),
        clock=lambda: now,
        peak=PeakMemory(lambda: reset_at.append(now), lambda: 256),
    )
    assert [flag for flag, _ in seen] == [True, False] + [False, True, True, False] * 3
    assert len({batch for _, batch in seen}) == 1
    assert len(reset_at) == len(seen)
    stock, active = run.modes
    assert stock.summary.p50_s == 1 and active.summary.p50_s == 2
    assert stock.summary.tokens_per_s == 8 and active.summary.tokens_per_s == 4
    assert active.summary.first_token_s is None and active.summary.peak_bytes == 256
    assert active.swapped_ops == ()
    comparison = run.comparisons[0].slowdown
    assert (comparison.repeats, comparison.ratio, comparison.ci_low, comparison.ci_high) == (
        6,
        2,
        2,
        2,
    )
    assert not invariant.is_enabled()


def test_earlier_first_token_can_mask_a_slower_continuation() -> None:
    now = 0.0

    class Timed(FakeBackend):
        def generate_timed(
            self, prompts: list[str], *, sampling: Sampling, on_first_token: Callable[[], None]
        ) -> tuple[Completion, ...]:
            nonlocal now
            active = invariant.is_enabled()
            now += 1 if active else 4
            on_first_token()
            now += 4 if active else 2
            return self.generate(prompts, sampling=sampling)

    run = run_perf(
        Timed(),
        build_prompts(3),
        batch_sizes=(2,),
        sampling=Sampling(max_tokens=4),
        model=None,
        mode="compare",
        warmups=1,
        repeats=6,
        clock=lambda: now,
    )
    (comparison,) = run.comparisons
    assert comparison.slowdown.ratio == pytest.approx(5 / 6)
    after = comparison.after_first_slowdown
    assert after is not None and after.ratio == after.ci_low == after.ci_high == 2
    assert "| 2 | 6 | 2 | 2 to 2 | After first token |" in render_perf_markdown(run)


def test_cli_compare_saves_raw_trials_with_real_token_counts(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "perf.json"
    report = tmp_path / "perf.md"
    assert (
        main(
            [
                "perf",
                "--compare",
                "--batch-sizes",
                "1,2",
                "--max-tokens",
                "3",
                "--repeats",
                "6",
                "--out",
                str(out),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text())
    assert len(payload["modes"]) == 4
    assert len(payload["comparisons"]) == 2
    assert all(c["after_first_slowdown"] is None for c in payload["comparisons"])
    assert "After first token" not in report.read_text()
    assert all(
        c["slowdown"]["ci_method"] == "exact_binomial_median_95" for c in payload["comparisons"]
    )
    for row in payload["modes"]:
        assert len(row["trials"]) == row["summary"]["repeats"] == 6
        assert all(t["output_tokens"] == row["batch_size"] * 3 for t in row["trials"])
    assert "95%" in report.read_text()


def test_five_pairs_cannot_support_a_finite_95_percent_median_interval(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    assert main(["perf", "--compare", "--repeats", "5", "--out", str(out)]) == 2
    assert not out.exists()


def test_stock_measurement_rejects_ambient_invariant_mode(tmp_path: Path) -> None:
    with invariant.use_invariant():
        assert main(["perf", "--mode", "off", "--out", str(tmp_path / "out")]) == 2
        assert invariant.is_enabled()


def test_explicit_ops_reject_incompatible_timing_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "perf.json"
    args = ["perf", "--ops", "solo_qmm,unpad", "--out", str(out)]
    assert main([*args, "--compare"]) == 2
    assert "--backend mlx-lm" in capsys.readouterr().err
    args.extend(["--backend", "mlx-lm", "--model", "local"])
    assert main([*args, "--mode", "off"]) == 2
    assert "--mode off" in capsys.readouterr().err
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert main(args) == 2
    assert "unset VLLM_BATCH_INVARIANT" in capsys.readouterr().err
    assert not out.exists()


def test_vllm_comparison_rejects_another_backends_binding_before_loading_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: ModuleSpec(name, None))
    monkeypatch.setattr(VllmMetalBackend, "prepare", lambda *_: pytest.fail("engine prepared"))
    with closing(MlxLmBackend("mlx-model")), closing(VllmMetalBackend("vllm-model")) as backend:
        assert OPERATION in invariant.registered_ops()
        with pytest.raises(ValueError, match="empty driver registry"):
            run_perf(
                backend,
                build_prompts(2),
                model=backend.model,
                batch_sizes=(1,),
                sampling=Sampling(),
                mode="compare",
                warmups=2,
                repeats=7,
            )


def test_vllm_cli_requires_a_model_before_opening_backend(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "perf.json"
    assert main(["perf", "--backend", "vllm-metal", "--mode", "on", "--out", str(out)]) == 2
    assert "vllm-metal requires --model" in capsys.readouterr().err
    assert not out.exists()


def test_missing_filler_rejected_before_preparing_first_batch() -> None:
    class Unprepared(FakeBackend):
        def prepare(self, batch_size: int, sampling: Sampling) -> None:
            pytest.fail("prepared a batch for an invalid comparison")

    with pytest.raises(ValueError, match="needs a filler"):
        run_perf(
            Unprepared(),
            build_prompts(1),
            model=None,
            batch_sizes=(1, 2),
            sampling=Sampling(),
            mode="off",
            warmups=1,
            repeats=1,
        )


def test_optional_allocator_probes_top_level_api_without_metal_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert mlx_peak_memory() is None
    core = ModuleType("mlx.core")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: ModuleSpec(name, None))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    assert mlx_peak_memory() is None
    monkeypatch.setattr(core, "reset_peak_memory", lambda: None, raising=False)
    monkeypatch.setattr(core, "get_peak_memory", lambda: 1234, raising=False)
    counters = mlx_peak_memory()
    assert counters is not None and counters.read() == 1234


def test_hardlinked_output_preserves_prompt_bytes(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("original corpus")
    out = tmp_path / "perf.json"
    os.link(prompts, out)
    assert main(["perf", "--prompts", str(prompts), "--out", str(out)]) == 2
    assert prompts.read_text() == "original corpus"
