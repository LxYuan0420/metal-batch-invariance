import json
from pathlib import Path

import pytest
from mbi.backends.open import open_backend
from mbi.cli import main
from mbi.prompts import build_prompts, dumps_prompts
from mbi.store import read_run


def test_run_writes_a_diverging_sweep(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(5)), encoding="utf-8")
    out = tmp_path / "runs" / "fake.jsonl"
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
        ]
    )
    assert code == 0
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
        if candidate == divergent:
            assert result["summary"]["slowdown"] == 1.0
        assert all(cell["batch_size_ref"] == cell["batch_size_cand"] for cell in result["cells"])
