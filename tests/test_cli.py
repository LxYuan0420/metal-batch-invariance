import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from mbi.backends.open import open_backend
from mbi.cli import main
from mbi.manifest import SCHEMA_VERSION, HttpManifest
from mbi.prompts import build_prompts, dumps_prompts
from mbi.store import read_run, write_run
from mbi.types import HttpCompletion, RepeatControl


def test_run_requires_a_readable_nonempty_prompt_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts, out = tmp_path / "missing.jsonl", tmp_path / "run.jsonl"
    assert main(["run", "--prompts", str(prompts), "--out", str(out)]) == 1
    assert str(prompts) in capsys.readouterr().err
    prompts.write_text("\n")
    assert main(["run", "--prompts", str(prompts), "--out", str(out)]) == 2
    assert "no prompts to run" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (["--batch-sizes", "1,4", "--slots", "4"], "slot out of range"),
        (["--target", "missing"], "unknown target prompt ID"),
        (["--target", "p001", "--limit", "2"], "--target and --limit"),
    ],
)
def test_invalid_placement_precedes_mlx_model_selection(
    options: list[str],
    reason: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_open(*args: object, **kwargs: object) -> None:
        pytest.fail("opening the backend can load the checkpoint when --ops is set")

    monkeypatch.setattr("mbi.cli.open_backend", unexpected_open)
    args = ["run", "--backend", "mlx-lm", "--model", "local", "--ops", "matmul"]
    assert main([*args, *options, "--out", str(tmp_path / "out.jsonl")]) == 2
    assert reason in capsys.readouterr().err


def test_single_target_repeats_preserve_neighbors_on_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mbi.backends.fake import FakeBackend
    from mbi.types import Completion, Sampling

    prompts = build_prompts(5)
    path, out, replay = (tmp_path / name for name in ("prompts.jsonl", "one.jsonl", "copy.jsonl"))
    path.write_text(dumps_prompts(prompts), encoding="utf-8")
    batches: list[list[str]] = []
    generate = FakeBackend.generate

    def capture(
        self: FakeBackend, prompts: list[str], *, sampling: Sampling
    ) -> tuple[Completion, ...]:
        batches.append(prompts.copy())
        return generate(self, prompts, sampling=sampling)

    monkeypatch.setattr(FakeBackend, "generate", capture)
    run = ["run", "--prompts", str(path), "--target", "p004", "--batch-sizes", "4"]
    assert main([*run, "--slots", "mid", "--repeat-control", "2", "--out", str(out)]) == 0
    assert main(["replay", str(out), "--prompts", str(path), "--out", str(replay)]) == 0
    assert batches == [[prompts[i].text for i in (0, 1, 4, 2)]] * 6
    for source in (out, replay):
        manifest, (row,) = read_run(source)
        assert manifest.target_id == row.prompt_id == "p004"
        assert manifest.prompt_count == 1 and row.prompt_index == 4
        assert row.repeat_control == RepeatControl(2, 2, 2)


def test_repeat_gate_distinguishes_missing_target_and_filler_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "single.jsonl"
    report = tmp_path / "repeats.md"
    run = ["run", "--batch-sizes", "4", "--slots", "0", "--target", "p003"]
    assert main([*run, "--repeat-control", "2", "--out", str(source)]) == 0
    data = tmp_path / "repeats.json"
    check = [
        "report",
        str(source),
        "--report",
        str(report),
        "--json",
        str(data),
        "--require-repeatable",
    ]
    assert main([*check, "target"]) == 0
    assert main([*check, "batch"]) == 0
    assert "- Target: `p003`" in report.read_text() and "## Pairs" not in report.read_text()
    assert json.loads(data.read_text())["target_id"] == "p003"
    manifest, (row,) = read_run(source)
    write_run(source, manifest, (replace(row, repeat_control=RepeatControl(1, 2, 2)),))
    assert main([*check, "target"]) == 0
    assert main([*check, "batch"]) == 3
    assert "Identical batch repeats: 1/2" in capsys.readouterr().err
    write_run(source, manifest, (replace(row, repeat_control=RepeatControl(1, 2, 1)),))
    assert main([*check, "target"]) == 3
    failure = capsys.readouterr().err
    assert "Identical target repeats: 1/2" in failure
    assert f'First mismatch for "p003" at batch {row.batch_size}, slot {row.slot}.' in failure
    failed = replace(row, repeat_control=RepeatControl(1, 2, 1))
    write_run(
        source,
        replace(manifest, slots="0,last"),
        (replace(failed, slot=row.batch_size - 1), replace(failed, slot=0)),
    )
    assert main([*check, "target"]) == 3
    assert (
        f'First mismatch for "p003" at batch {row.batch_size}, slot 0.' in capsys.readouterr().err
    )
    for control in (RepeatControl(2, 2), None):
        header = manifest if control else replace(manifest, repeat_control=0)
        write_run(source, header, (replace(row, repeat_control=control),))
        assert main([*check, "target"]) == 3
        hint = "--require-repeatable batch" if control else "--repeat-control 1"
        assert hint in capsys.readouterr().err
    write_run(source, replace(manifest, slots="0,last"), (row,))
    assert main([*check, "batch"]) == 3
    assert "Missing or duplicate placements" in capsys.readouterr().err


def test_run_writes_a_diverging_sweep(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(5)), encoding="utf-8")
    out = tmp_path / "runs" / "fake.jsonl"
    report = tmp_path / "summary" / "run.md"
    code = main(
        [
            "run",
            "--prompts",
            str(prompts),
            "--batch-sizes",
            "1,4",
            "--slots",
            "0,last",
            "--max-tokens",
            "4",
            "--limit",
            "2",
            "--diverge-at",
            "1",
            "--model",
            "toy",
            "--out",
            str(out),
            "--report",
            str(report),
        ]
    )
    assert code == 0
    assert "identical 0/4" in capsys.readouterr().out
    standalone = tmp_path / "standalone.md"
    assert main(["report", str(out), "--report", str(standalone)]) == 0
    assert report.read_bytes() == standalone.read_bytes()
    manifest, records = read_run(out)
    assert manifest.model == "toy"
    assert len(records) == 6
    solo = next(item for item in records if item.batch_size == 1 and item.prompt_id == "p000")
    wide = next(
        item
        for item in records
        if item.batch_size == 4 and item.slot == 0 and item.prompt_id == "p000"
    )
    assert solo.completion.token_ids != wide.completion.token_ids


def test_run_preserves_prompt_and_evidence_files_on_output_collision(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    data = dumps_prompts(build_prompts(2))
    prompts.write_text(data)
    out = tmp_path / "run.jsonl"
    alias = tmp_path / "prompt-link"
    alias.symlink_to(prompts)
    args = ["run", "--prompts", str(prompts), "--batch-sizes", "1,2"]
    assert main([*args, "--out", str(prompts)]) == 2
    for report in (alias, out, tmp_path):
        assert main([*args, "--out", str(out), "--report", str(report)]) == 2
    assert prompts.read_text() == data
    assert not out.exists()


def test_report_protects_inputs_and_outputs(tmp_path: Path) -> None:
    source = tmp_path / "run.jsonl"
    data = (Path(__file__).parent / "fixtures" / "fake-v1-1.jsonl").read_bytes()
    source.write_bytes(data)
    alias = tmp_path / "divergence.png"
    alias.hardlink_to(source)
    report = tmp_path / "report.md"
    command = ["report", str(source), "--report", str(report)]
    assert main(["report", str(source), "--report", str(source)]) == 2
    assert main([*command, "--plots", str(tmp_path)]) == 2
    assert main([*command, "--plots", str(report)]) == 2
    assert main([*command, "--json", str(report)]) == 2
    compare = ["compare", str(source), str(source), "--report", str(report)]
    assert main([*compare, "--json", str(alias)]) == 2
    assert source.read_bytes() == data
    assert not report.exists()
    assert main(compare) == 0


def test_report_respects_filesystem_case_rules(tmp_path: Path) -> None:
    source = Path(__file__).parent / "fixtures" / "fake-v1-1.jsonl"
    folder = tmp_path / "reports"
    folder.mkdir()
    report, document = folder / "result", tmp_path / "REPORTS" / "RESULT"
    aliases = document.parent.exists()
    status = main(["report", str(source), "--report", str(report), "--json", str(document)])
    if aliases:
        assert status == 2
        assert not report.exists()
    else:
        assert status == 0
        assert report.read_bytes() != document.read_bytes()


def test_report_does_not_replace_fifo(tmp_path: Path) -> None:
    source = Path(__file__).parent / "fixtures" / "fake-v1-1.jsonl"
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    assert main(["report", str(source), "--report", str(pipe)]) == 2
    assert pipe.is_fifo()


def test_run_without_solo_explains_how_to_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.md"
    run = ["run", "--batch-sizes", "8", "--limit", "1", "--out", str(tmp_path / "run.jsonl")]
    assert main([*run, "--report", str(report)]) == 0
    assert "--batch-sizes 1,8" in capsys.readouterr().out
    assert "Identical: n/a" in report.read_text()


def test_run_ops_rejects_incompatible_modes_before_loading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run.jsonl"
    args = ["run", "--ops", "solo_qmm,unpad", "--out", str(run)]
    assert main([*args, "--backend", "vllm-metal"]) == 2
    assert "unpad has no VLLM-METAL replacement" in capsys.readouterr().err
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert main([*args, "--backend", "mlx-lm"]) == 2
    assert "unset VLLM_BATCH_INVARIANT" in capsys.readouterr().err
    assert not run.exists()


def test_bad_batch_size_is_a_usage_error(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(2)), encoding="utf-8")
    code = main(
        [
            "run",
            "--prompts",
            str(prompts),
            "--batch-sizes",
            "0",
            "--out",
            str(tmp_path / "out.jsonl"),
        ]
    )
    assert code == 2


def test_report_and_compare(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(4)), encoding="utf-8")
    out = tmp_path / "run.jsonl"
    assert (
        main(
            [
                "run",
                "--prompts",
                str(prompts),
                "--batch-sizes",
                "1,4",
                "--slots",
                "0",
                "--max-tokens",
                "3",
                "--limit",
                "2",
                "--diverge-at",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    report = tmp_path / "report.md"
    document = tmp_path / "report.json"
    plots = tmp_path / "plots"
    assert (
        main(
            [
                "report",
                str(out),
                "--report",
                str(report),
                "--json",
                str(document),
                "--plots",
                str(plots),
            ]
        )
        == 0
    )
    assert "Identical:" in report.read_text(encoding="utf-8")
    assert document.is_file()
    assert (plots / "divergence.png").read_bytes().startswith(b"\x89PNG")
    other = tmp_path / "other.jsonl"
    assert (
        main(
            [
                "run",
                "--prompts",
                str(prompts),
                "--batch-sizes",
                "1",
                "--max-tokens",
                "3",
                "--limit",
                "2",
                "--out",
                str(other),
            ]
        )
        == 0
    )
    compared = tmp_path / "compared.md"
    assert main(["compare", str(other), str(out), "--report", str(compared)]) == 0
    assert compared.is_file()


def test_bisect_fake_names_the_configured_layer(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(4)), encoding="utf-8")
    out = tmp_path / "bisect.json"
    code = main(
        [
            "bisect",
            "--backend",
            "fake",
            "--prompts",
            str(prompts),
            "--prompt-index",
            "0",
            "--batch-size",
            "4",
            "--slot",
            "0",
            "--diverge-at",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["first_layer"] == 2
    assert payload["layer_name"] == "layer.2"


def test_bench_exits_when_mlx_is_absent(tmp_path: Path) -> None:
    code = main(["bench", "--quick", "--out", str(tmp_path / "bench.json")])
    assert code == 1
    assert not (tmp_path / "bench.json").exists()


def test_real_backends_fail_clearly_without_their_packages(tmp_path: Path) -> None:
    code = main(
        [
            "run",
            "--backend",
            "mlx-lm",
            "--model",
            "repo/model",
            "--out",
            str(tmp_path / "out.jsonl"),
        ]
    )
    assert code == 1
    assert open_backend("fake", model=None, diverge_at=None).name == "fake"
    with pytest.raises(ValueError, match="requires --model"):
        open_backend("vllm-metal", model=None, diverge_at=None)
    with pytest.raises(ValueError, match="unknown backend"):
        open_backend("nope", model="x", diverge_at=None)


def test_compare_archived_worker_answers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invariant worker can change an answer that was already stable."""
    results = Path(__file__).resolve().parents[1] / "results"
    report, output = tmp_path / "changes.md", tmp_path / "changes.json"
    args = [
        "compare",
        str(results / "acceptance/off.jsonl.gz"),
        str(results / "projection-schedules/tile32.jsonl.gz"),
        "--report",
        str(report),
        "--json",
        str(output),
        "--require-identical",
    ]
    assert main(args) == 3
    assert "4/82 previously stable answers changed" in capsys.readouterr().out
    assert "| 32 | 0 | Same | 82 | 78 | 0 | 0 | 4 | 0 |" in report.read_text()
    data = json.loads(output.read_bytes())
    assert data["summary"]["n_identical"] == 89 + 85
    by_stability = {row["reference_identical"]: row for row in data["answer_changes"]}
    assert by_stability[False]["solo_only"] == 11
    assert by_stability[False]["batch_only"] == 7
    assert by_stability[True]["neither"] == 4


def test_compare_aligns_multi_batch_runs_by_physical_cell(tmp_path: Path) -> None:
    divergent = tmp_path / "divergent.jsonl"
    stable = tmp_path / "stable.jsonl"
    options = ["run", "--batch-sizes", "1,2,4", "--limit", "2", "--max-tokens", "4"]
    assert main([*options, "--diverge-at", "0", "--out", str(divergent)]) == 0
    assert main([*options, "--out", str(stable)]) == 0
    report = tmp_path / "report.md"
    output = tmp_path / "report.json"
    for candidate, identical, gap in ((divergent, 12, 0.0), (stable, 2, 0.5)):
        assert (
            main(
                [
                    "compare",
                    str(divergent),
                    str(candidate),
                    "--report",
                    str(report),
                    "--json",
                    str(output),
                ]
            )
            == 0
        )
        result = json.loads(output.read_bytes())
        assert result["summary"]["n_pairs"] == 12
        assert result["summary"]["n_identical"] == identical
        assert result["summary"]["max_abs_logprob"] == pytest.approx(gap)
        changes = result["answer_changes"]
        assert {(row["batch_size"], row["slot"]) for row in changes} == {
            (2, 0),
            (2, 1),
            (4, 0),
            (4, 2),
            (4, 3),
        }
        outcome = "candidate_differs" if candidate == divergent else "solo_only"
        assert all(row[outcome] == row["n_pairs"] == 2 for row in changes)
        if candidate == divergent:
            assert result["summary"]["slowdown"] == 1.0
        assert all(cell["batch_size_ref"] == cell["batch_size_cand"] for cell in result["cells"])


def test_compare_mixed_http_and_native_evidence_requires_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl"
    manifest, rows = read_run(reference)
    candidate, report = tmp_path / "http.jsonl", tmp_path / "report.md"
    http = replace(
        manifest,
        schema_version=SCHEMA_VERSION,
        backend="http",
        http=HttpManifest("http://localhost:8080/v1", "text"),
        batch_sizes=(2,),
    )
    row = rows[1]
    text = HttpCompletion((), (), (), row.completion.text, text_token_count=row.output_tokens)
    write_run(candidate, http, [replace(row, completion=text)])
    args = ["compare", str(reference), str(candidate), "--report", str(report)]
    assert main(args) == 2
    assert not report.exists()
    assert main([*args, "--text", "--require-identical-scores"]) == 2
    assert main([*args, "--text", "--require-identical"]) == 0
    assert "Equality compares decoded text" in capsys.readouterr().out
    assert "Equality compares decoded text" in report.read_text()
    text_only = ["compare", str(candidate), str(candidate), "--report", str(report)]
    assert main([*text_only, "--require-identical-scores"]) == 3
    assert "Complete chosen logprobs in only 0/1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("solo_text", "suffix", "status"), [("a", "", 0), ("a", "\n", 3), ("", "", 0)]
)
def test_compare_text_ignores_token_evidence_but_preserves_whitespace(
    tmp_path: Path, solo_text: str, suffix: str, status: int
) -> None:
    manifest, rows = read_run(Path(__file__).parent / "fixtures" / "fake-v1-1.jsonl")
    solo, batched = rows[0], rows[2]
    manifest = replace(manifest, prompt_count=1, limit=1, slots="0", batch_sizes=(1,))
    assert solo.completion.token_ids != batched.completion.token_ids
    reference = tmp_path / "reference.jsonl"
    write_run(
        reference, manifest, [replace(solo, completion=replace(solo.completion, text=solo_text))]
    )
    changed = replace(batched.completion, text=solo_text + suffix)
    candidate = tmp_path / "candidate.jsonl"
    write_run(
        candidate,
        replace(manifest, batch_sizes=(batched.batch_size,)),
        [replace(batched, completion=changed)],
    )
    report, output = tmp_path / "report.md", tmp_path / "report.json"
    args = ["compare", "--text", str(reference), str(candidate), "--against-solo"]
    assert (
        main([*args, "--require-identical", "--report", str(report), "--json", str(output)])
        == status
    )
    (pair,) = json.loads(output.read_bytes())["pairs"]
    assert pair["comparison_basis"] == "text"
    assert pair["identical"] is (status == 0)
    assert pair["scores_identical"] is None
    assert pair["first_divergence"] is pair["max_abs_logprob"] is pair["partial_kl"] is None


def test_compare_discloses_unmatched_batches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference, candidate = tmp_path / "ref.jsonl", tmp_path / "cand.jsonl"
    report, output = tmp_path / "report.md", tmp_path / "report.json"
    options = ["run", "--slots", "0", "--limit", "2", "--batch-sizes"]
    assert main([*options, "1,2", "--out", str(reference)]) == 0
    assert main([*options, "1,8", "--diverge-at", "0", "--out", str(candidate)]) == 0
    args = [
        "compare",
        str(reference),
        str(candidate),
        "--report",
        str(report),
        "--json",
        str(output),
    ]
    assert main(args) == 0
    result = json.loads(output.read_bytes())
    assert result["summary"]["n_identical"] == result["summary"]["n_pairs"] == 2
    assert result["summary"]["n_candidates"] == 4
    assert not result["answer_changes"]
    (warning,) = [msg for msg in result["warnings"] if "Matched 2/4 candidate" in msg]
    assert "Only solo" in warning
    assert warning in capsys.readouterr().err
    assert warning in report.read_text()
    for flag in ("--require-identical", "--require-identical-scores"):
        assert main([*args, flag]) == 3
        assert "Matched 2/4 selected rows" in capsys.readouterr().err

    assert main([*args, "--against-solo"]) == 0
    result = json.loads(output.read_bytes())
    assert result["summary"]["n_candidates"] == result["summary"]["n_pairs"] == 2
    assert result["summary"]["n_identical"] == 0
    assert not capsys.readouterr().err
    for flag in ("--require-identical", "--require-identical-scores"):
        assert main([*args, "--against-solo", flag]) == 3
        assert "Different answers in 2/2" in capsys.readouterr().err
    assert main(["compare", str(reference), str(reference), *args[3:], "--require-identical"]) == 0


@pytest.mark.parametrize(("mode", "pairs"), [("report", 3), ("compare", 5), ("against-solo", 3)])
@pytest.mark.parametrize("flag", [None, "--require-identical", "--require-identical-scores"])
def test_missing_last_placement_warns_and_fails_strict_checks(
    tmp_path: Path, mode: str, pairs: int, flag: str | None
) -> None:
    full = Path(__file__).parent / "fixtures" / "fake-v1-0.jsonl"
    partial = tmp_path / "partial.jsonl"
    # Stop at a complete JSONL boundary just before p001 at batch 4, slot 3.
    partial.write_bytes(b"".join(full.read_bytes().splitlines(keepends=True)[:-1]))
    report, output = tmp_path / "report.md", tmp_path / "report.json"
    args = ["report", str(partial)] if mode == "report" else ["compare", str(full), str(partial)]
    if mode == "against-solo":
        args.append("--against-solo")
    if flag:
        args.append(flag)
    status = main([*args, "--report", str(report), "--json", str(output)])
    assert status == (3 if flag else 0)
    result = json.loads(output.read_bytes())
    assert result["summary"]["n_pairs"] == result["summary"]["n_identical_scores"] == pairs
    markdown = report.read_text()
    assert any("placements" in warning and warning in markdown for warning in result["warnings"])


def test_truncated_reference_does_not_silently_switch_to_solo(tmp_path: Path) -> None:
    full = Path(__file__).parent / "fixtures" / "fake-v1-0.jsonl"
    manifest, rows = read_run(full)
    partial = tmp_path / "partial.jsonl"
    write_run(partial, manifest, [row for row in rows if row.batch_size == 1])
    report = tmp_path / "check.md"
    args = ["compare", str(partial), str(full), "--report", str(report), "--require-identical"]
    assert main(args) == 3
    assert "Matched 2/6 candidate rows" in report.read_text()
    assert main([*args, "--against-solo"]) == 0


def test_strict_check_uses_slots_and_target_index(tmp_path: Path) -> None:
    path = tmp_path / "target.jsonl"
    selection = ["--target", "p003", "--batch-sizes", "1,4", "--slots", "last"]
    assert main(["run", *selection, "--out", str(path)]) == 0
    args = ["report", str(path), "--report", str(tmp_path / "report.md"), "--require-identical"]
    assert main(args) == 0
    manifest, (solo, batch) = read_run(path)
    write_run(path, manifest, (solo, replace(batch, slot=0)))
    assert main(args) == 3


def test_require_identical_keeps_reports_and_ignores_score_only_drift(tmp_path: Path) -> None:
    run, report, output = tmp_path / "run.jsonl", tmp_path / "report.md", tmp_path / "report.json"
    args = ["--require-identical", "--report", str(report), "--json", str(output)]
    options = ["run", "--limit", "2", "--slots", "0", "--diverge-at", "0", "--out", str(run)]
    # Stable repeats must not hide a deterministic difference across batch sizes.
    assert main([*options, "--batch-sizes", "1,8", "--repeat-control", "1"]) == 0
    assert main(["report", str(run), "--report", str(report), "--require-repeatable", "batch"]) == 0
    assert main(["report", str(run), *args, "--require-repeatable", "batch"]) == 3
    assert "Identical: 0/2" in report.read_text()
    assert json.loads(output.read_bytes())["summary"]["n_identical"] == 0
    assert main([*options, "--batch-sizes", "1"]) == 0
    assert main(["report", str(run), *args]) == 3
    assert main(["report", str(run), "--require-identical-scores", *args[1:]]) == 3
    assert "no comparison pairs" in report.read_text()
    smoke = Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl"
    assert main(["report", str(smoke), *args]) == 0
    assert json.loads(output.read_bytes())["summary"]["max_abs_logprob"] > 0


def test_require_identical_scores_saves_score_only_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = str(Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl")
    report, output = tmp_path / "report.md", tmp_path / "report.json"
    args = ["--require-identical-scores", "--report", str(report), "--json", str(output)]
    assert main(["report", run, *args]) == 3
    assert "Identical: 5/5" in report.read_text()
    message = "Equal chosen logprobs on 2/5 fully scored identical answers."
    assert message in report.read_text() and message in capsys.readouterr().out
    result = json.loads(output.read_bytes())
    assert result["summary"]["n_scored"] == result["summary"]["n_identical"] == 5
    assert result["summary"]["n_identical_scores"] == 2
    matching = [False, False, True, True, False]
    assert [p["scores_identical"] for p in result["pairs"]] == matching
    assert all(c["n_scored"] == 1 for c in result["cells"])
    assert [c["n_identical_scores"] for c in result["cells"]] == list(map(int, matching))
    assert main(["compare", run, run, *args]) == 0
    assert main(["compare", run, run, "--against-solo", *args]) == 3


def test_compare_warns_on_different_inputs_without_dropping_pairs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts = tmp_path / "prompts.jsonl"
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    report, output = tmp_path / "report.md", tmp_path / "report.json"
    options = ["run", "--batch-sizes", "1", "--limit", "2", "--prompts", str(prompts)]
    for path, size, tokens in ((first, 2, "1"), (second, 3, "2")):
        prompts.write_text(dumps_prompts(build_prompts(size)))
        assert (
            main([*options, "--model", path.stem, "--max-tokens", tokens, "--out", str(path)]) == 0
        )
    args = ["--report", str(report), "--json", str(output)]
    assert main(["compare", str(first), str(second), *args]) == 0
    result = json.loads(output.read_bytes())
    assert result["summary"]["n_pairs"] == 2
    assert result["summary"]["n_identical"] == 0
    stderr = capsys.readouterr().err
    assert not result["answer_changes"]
    left, right = (read_run(path)[0].prompts_sha256 for path in (first, second))
    for detail in (
        "reference first, candidate second",
        f"reference {left}, candidate {right}",
        "reference 1, candidate 2",
    ):
        (warning,) = [msg for msg in result["warnings"] if detail in msg]
        assert f"warning: {warning}" in stderr
        assert f"Warning: {warning}" in report.read_text()

    assert main(["compare", str(first), str(first), *args]) == 0
    assert not capsys.readouterr().err


def test_compare_against_solo_uses_only_the_selected_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stock = tmp_path / "stock.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    options = ["run", "--batch-sizes", "1,4", "--slots", "0,last", "--repeat-control", "1"]
    assert main([*options, "--limit", "3", "--diverge-at", "0", "--out", str(stock)]) == 0
    assert main([*options, "--limit", "2", "--out", str(candidate)]) == 0
    report = tmp_path / "comparison.md"
    output = tmp_path / "comparison.json"
    args = ["--against-solo", "--report", str(report), "--json", str(output)]
    assert main(["compare", str(stock), str(candidate), *args, "--require-identical-scores"]) == 0
    result = json.loads(output.read_bytes())
    assert result["summary"]["n_pairs"] == result["summary"]["n_identical"] == 4
    assert result["summary"]["n_candidates"] == 4
    assert not capsys.readouterr().err
    assert [(c["batch_size_ref"], c["batch_size_cand"], c["slot"]) for c in result["cells"]] == [
        (1, 4, 0),
        (1, 4, 3),
    ]
    assert {(c["run"], c["batch_size"], c["trials"]) for c in result["repeat_control"]} == {
        ("reference", 1, 2),
        ("candidate", 4, 2),
    }
    assert main(["compare", str(stock), str(stock), *args]) == 0
    assert "Identical: 0/6" in report.read_text()


def test_compare_against_solo_rejects_incomplete_matches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stock = tmp_path / "stock.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    report = tmp_path / "comparison.md"
    assert main(["run", "--limit", "1", "--batch-sizes", "1", "--out", str(stock)]) == 0
    options = ["run", "--limit", "2", "--batch-sizes", "4", "--out", str(candidate)]
    args = ["compare", str(stock), str(candidate), "--against-solo", "--report", str(report)]
    assert main(options) == 0
    assert main(args) == 2
    assert "batch size 1 reference for p001" in capsys.readouterr().err
    assert main([*options, "--max-tokens", "16"]) == 0
    assert main(args) == 2
    assert "same --max-tokens in both runs (reference 64, candidate 16)" in capsys.readouterr().err
    other = tmp_path / "other.jsonl"
    other.write_text(dumps_prompts(build_prompts(4)))
    assert main([*options, "--prompts", str(other)]) == 0
    assert main(args) == 2
    assert "same prompt corpus" in capsys.readouterr().err
    assert main(["compare", str(stock), str(stock), *args[3:]]) == 2
    assert "candidate batch larger than one" in capsys.readouterr().err
    assert not report.exists()
