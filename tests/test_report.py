import json
from dataclasses import replace
from pathlib import Path

import pytest
from mbi.backends.fake import FakeBackend
from mbi.metrics import PairMetric, compare_to_reference, summarize
from mbi.prompts import build_prompts
from mbi.report import comparison_warnings, render_json, render_markdown, write_report
from mbi.runner import sweep
from mbi.store import read_run
from mbi.types import RepeatControl, Sampling


def test_report_is_a_function_of_the_pairs(tmp_path: Path) -> None:
    records = sweep(
        FakeBackend(diverge_at=2),
        build_prompts(3),
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=4),
        limit=1,
    )
    solo, batch = records
    pairs = compare_to_reference((replace(solo, latency_s=0.25), replace(batch, latency_s=0.5)))
    summary = summarize(pairs)
    text = render_markdown(summary, pairs)
    assert text == render_markdown(summary, pairs)
    assert "| Reference batch | Candidate batch | Slot |" in text
    assert "| 1 | 4 | 0 | 0/1 " in text
    assert "Target tokens/s reference" in text
    assert "Target tokens/s candidate" in text
    assert "First divergence" in text
    assert "| 2 | 1 |" in text
    assert "95% CI" in text
    assert "small sample (n < 100)" in text
    assert "## Repeat control" not in text
    payload = json.loads(render_json(summary, pairs))
    assert payload["summary"]["n_identical"] == 0
    assert payload["summary"]["token_rate_scope"] == "target"
    assert payload["summary"]["tokens_per_s_ref"] == 16
    assert payload["summary"]["tokens_per_s_cand"] == 8
    assert payload["summary"]["ci_low"] == 0.0
    assert payload["cells"][0]["small_sample"] is True
    assert payload["repeat_control"] == []
    assert payload["pairs"][0]["first_divergence"] == 2
    markdown, document = write_report(tmp_path, summary, pairs)
    assert markdown.read_text(encoding="utf-8") == text
    assert document.suffix == ".json"


def test_report_formats_97_of_100_ci_and_omits_small_sample_warning() -> None:
    pairs = tuple(
        PairMetric(
            prompt_id=f"p{i:03d}",
            slot=0,
            batch_size_ref=1,
            batch_size_cand=32,
            identical=i < 97,
            first_divergence=None if i < 97 else 5,
            max_abs_logprob=0.0 if i < 97 else 0.1,
            mean_abs_logprob=0.0 if i < 97 else 0.05,
            partial_kl=0.0,
            latency_s_ref=0.1,
            latency_s_cand=0.2,
            output_tokens_ref=8,
            output_tokens_cand=8,
        )
        for i in range(100)
    )
    summary = summarize(pairs)
    text = render_markdown(summary, pairs)
    assert "97/100 (95% CI 91.5-99.0)" in text
    assert "small sample (n < 100)" not in text
    assert "prompts repeat across cells" not in text
    payload = json.loads(render_json(summary, pairs))
    assert payload["warnings"] == []
    assert payload["summary"]["n_unique_prompts"] == 100
    assert payload["summary"]["pooled_repeats_prompts"] is False


def test_report_distinguishes_pooled_pairs_and_renders_repeat_controls(tmp_path: Path) -> None:
    records = sweep(
        FakeBackend(),
        build_prompts(4),
        batch_sizes=(1, 4),
        slot_spec="0,last",
        sampling=Sampling(max_tokens=3),
        limit=2,
    )
    ref_controls = tuple(
        replace(rec, repeat_control=RepeatControl(matches=3, trials=3)) for rec in records
    )
    cand_controls = tuple(
        replace(
            rec,
            repeat_control=RepeatControl(
                matches=2 if rec.batch_size == 4 else 3,
                trials=3,
                target_matches=3 if rec.slot == 0 else 2,
            ),
        )
        for rec in records
    )
    pairs = compare_to_reference(records)
    summary = summarize(pairs)
    controls = {"reference": ref_controls, "candidate": cand_controls}
    md = render_markdown(summary, pairs, controls=controls)
    assert "- Pairs: 4" in md
    assert "- Unique prompts: 2" in md
    assert "prompts repeat across cells" in md
    assert "## Cells" in md
    assert "## Repeat control" in md
    assert "| Whole batch | Target |" in md
    assert "| reference | 1 | 0 | 6/6 (95% CI 61.0-100.0) | n/a |" in md
    assert "| candidate | 4 | 0 | 4/6 (95% CI 30.0-90.3) (first mismatch for `p000`) | 6/6" in md
    assert md.count("only neighboring rows changed") == 1
    assert "non-deterministic repeat" in md
    assert "repeat control below 100%" in md

    payload = json.loads(render_json(summary, pairs, controls=controls))
    assert payload["summary"]["n_pairs"] == 4
    assert payload["summary"]["n_unique_prompts"] == 2
    assert payload["summary"]["pooled_repeats_prompts"] is True
    assert len(payload["cells"]) == 2
    assert [r["target_matches"] for r in payload["repeat_control"]] == [None] * 3 + [6, 6, 4]
    assert [r["first_batch_mismatch"] for r in payload["repeat_control"]] == [None] * 4 + [
        "p000",
        "p000",
    ]
    assert [r["first_target_mismatch"] for r in payload["repeat_control"]] == [None] * 5 + ["p000"]
    assert [
        (r["run"], r["batch_size"], r["slot"], r["matches"], r["trials"])
        for r in payload["repeat_control"]
    ] == [
        ("reference", 1, 0, 6, 6),
        ("reference", 4, 0, 6, 6),
        ("reference", 4, 3, 6, 6),
        ("candidate", 1, 0, 6, 6),
        ("candidate", 4, 0, 4, 6),
        ("candidate", 4, 3, 4, 6),
    ]
    assert any("repeat control below 100%" in msg for msg in payload["warnings"])

    markdown, document = write_report(tmp_path, summary, pairs, controls={"run": ref_controls})
    assert "## Repeat control" in markdown.read_text(encoding="utf-8")
    assert json.loads(document.read_text(encoding="utf-8"))["repeat_control"]


def test_repeat_only_report_names_different_batch_and_target_failures() -> None:
    records = sweep(
        FakeBackend(),
        build_prompts(4),
        batch_sizes=(4,),
        slot_spec="0",
        sampling=Sampling(max_tokens=2),
        limit=2,
    )
    first = replace(
        records[0], prompt_id="a|`\nx", repeat_control=RepeatControl(1, 2, target_matches=2)
    )
    second = replace(records[1], repeat_control=RepeatControl(0, 2, target_matches=0))
    controls = {"run": (second, first)}
    report = render_markdown(summarize([]), [], controls=controls)
    assert r"first mismatch for `a\u007c\u0060\nx`" in report
    assert "first mismatch for `p001`" in report
    legacy = {"run": (second, replace(first, repeat_control=RepeatControl(1, 2)))}
    (row,) = json.loads(render_json(summarize([]), [], controls=legacy))["repeat_control"]
    assert row["first_batch_mismatch"] == first.prompt_id
    assert row["target_matches"] is None and row["first_target_mismatch"] is None


def test_write_report_warns_only_about_mismatched_settings(tmp_path: Path) -> None:
    reference, _ = read_run(Path(__file__).parent / "fixtures" / "fake-v1-1.jsonl")
    for candidate, field in (
        (replace(reference, backend="mlx-lm"), "Backend"),
        (replace(reference, quantization="4-bit"), "Quantization"),
        (replace(reference, prompts_sha256="0" * 64), "SHA-256"),
        (replace(reference, sampling=Sampling(max_tokens=2)), "--max-tokens"),
    ):
        md, document = write_report(
            tmp_path, summarize(()), (), manifest=reference, candidate_manifest=candidate
        )
        (warning,) = json.loads(document.read_bytes())["warnings"]
        assert field in warning
        assert warning in md.read_text()


def test_empty_report_renders_cleanly() -> None:
    empty = summarize(())
    md = render_markdown(empty, ())
    assert "- Pairs: 0" in md
    assert "- Identical: n/a (no comparison pairs)" in md
    payload = json.loads(render_json(empty, ()))
    assert payload["summary"]["pct_identical"] is None
    assert payload["cells"] == []
    assert payload["repeat_control"] == []
    assert payload["warnings"] == []


def test_real_mlx_fixture_report_and_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mbi.cli import main

    fixture = Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl"
    manifest, records = read_run(fixture)
    assert manifest.notes == ("partial_kl=unavailable",)
    assert [r.batch_size for r in records] == [1, 2, 4, 8, 16, 32]
    assert all(
        len(r.completion.chosen_logprobs) == 4 and not r.completion.top_logprobs for r in records
    )
    # Old runs stored one empty top-k list per token and carried no capability note.
    header, *generations = fixture.read_text().splitlines()
    old_header = json.loads(header)
    del old_header["notes"]
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join([json.dumps(old_header), *generations]) + "\n")
    report = tmp_path / "report.md"
    assert main(["report", str(old), "--report", str(report)]) == 0
    assert "Unique prompts: 1" in capsys.readouterr().out
    text = report.read_text()
    assert "- Pairs: 5" in text
    assert "- Unique prompts: 1" in text
    assert "Median first divergence: n/a" in text
    assert "Max abs logprob: 0.015625" in text
    assert "Mean partial KL: n/a (backend does not return top-k)" in text

    reference = tmp_path / "fake.jsonl"
    assert (
        main(
            [
                "run",
                "--backend",
                "fake",
                "--batch-sizes",
                "1",
                "--limit",
                "1",
                "--out",
                str(reference),
            ]
        )
        == 0
    )
    assert main(["compare", str(reference), str(fixture), "--report", str(report)]) == 0
    assert "Mean partial KL: n/a (backend does not return top-k)" in report.read_text()


def test_compare_reports_recorded_runtime_without_changing_answer_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mbi.cli import main

    fixture = Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl"
    header, *records = fixture.read_text().splitlines()
    candidate = json.loads(header)
    candidate["chip"] = "Apple M4"
    packages = candidate["packages"]
    packages["mlx"] = {"version": "0.32.4", "commit": "deadbeef"}
    del packages["mlx-lm"]
    packages["numpy"]["version"] = "2.0.0"
    packages["vllm"]["version"] = "0.21.0"
    other, report, document = (tmp_path / name for name in ("b.jsonl", "out.md", "out.json"))
    other.write_text("\n".join([json.dumps(candidate), *records]) + "\n")
    args = ["compare", str(fixture), str(other), "--require-identical"]
    assert main([*args, "--report", str(report), "--json", str(document)]) == 0
    terminal = capsys.readouterr().err
    markdown = report.read_text()
    warnings = json.loads(document.read_text())["warnings"]
    for warning in (
        "Chip differs (reference Apple M2 Max, candidate Apple M4).",
        "mlx differs (reference 0.32.5, candidate 0.32.4@deadbeef).",
        "mlx-lm differs (reference 0.32.2, candidate unspecified).",
    ):
        assert warning in terminal and warning in markdown and warning in warnings
    assert "numpy" not in terminal and "vllm" not in terminal


def test_compare_only_checks_shared_engine_packages() -> None:
    from mbi.manifest import PackageRevision

    manifest, _ = read_run(Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl")
    summary = summarize([])
    engine = replace(manifest, backend="vllm-metal")
    packages = dict(engine.packages)
    packages["vllm"] = PackageRevision(None, "abc")
    packages["vllm-metal"] = PackageRevision("0.34.0", None)
    candidate = replace(engine, packages=tuple(packages.items()))
    assert comparison_warnings(engine, candidate, summary) == [
        "vllm differs (reference unspecified, candidate @abc).",
        "vllm-metal differs (reference unspecified, candidate 0.34.0).",
    ]
    assert comparison_warnings(engine, engine, summary) == []
    client = replace(engine, backend="http", chip=None, packages=())
    assert comparison_warnings(client, candidate, summary) == [
        "Backend differs (reference http, candidate vllm-metal)."
    ]
