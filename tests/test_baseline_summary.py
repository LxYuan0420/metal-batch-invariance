"""Regenerate the baseline from physical sweep and fixed-batch repeat records."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from mbi.baseline_report import write_summary
from mbi.cli import main
from mbi.manifest import EngineManifest, HttpManifest
from mbi.prompts import file_sha256
from mbi.store import read_run, write_run
from mbi.sweep import manifest_hash
from mbi.sweep_report import read_sweep_cells
from mbi.types import Completion, HttpCompletion

ROOT = Path(__file__).resolve().parents[1]


def _regenerate(directory: Path, out: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mbi.baseline_report",
            str(directory),
            "--out",
            str(out),
            *args,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_baseline_groups_slots_separately_for_each_prompt_length(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    config = tmp_path / "test.toml"
    config.write_text(
        (ROOT / "configs/quick.toml")
        .read_text()
        .replace("[1, 4]", "[1, 32]")
        .replace('"0", "mid", "last"', '"0", "mid"')
    )
    assert main(["sweep", str(config), "--out", str(sweep)]) == 0

    index = json.loads((sweep / "index.json").read_text())["cells"]
    source = next(
        entry
        for entry in index
        if entry["cell"]["length"] == 16
        and entry["cell"]["batch_size"] == 32
        and entry["cell"]["slot"] == 16
    )
    path = sweep / (source["manifest_hash"] + ".jsonl")
    manifest, rows = read_run(path)
    changed = []
    for row in rows:
        if row.batch_size == 32:
            seq = row.completion
            assert isinstance(seq, Completion)
            if row.prompt_index == 0:
                seq = replace(seq, token_ids=(seq.token_ids[0] + 1, *seq.token_ids[1:]))
            elif row.prompt_index == 1:
                scores = seq.chosen_logprobs
                seq = replace(seq, chosen_logprobs=(*scores[:-1], scores[-1] - 0.75))
            row = replace(row, completion=seq)
        changed.append(row)
    write_run(path, manifest, changed)

    control = tmp_path / "control.jsonl"
    assert (
        main(
            [
                "run",
                "--limit",
                "1",
                "--max-tokens",
                "2",
                "--batch-sizes",
                "32",
                "--slots",
                "mid",
                "--repeat-control",
                "2",
                "--out",
                str(control),
            ]
        )
        == 0
    )

    out = tmp_path / "summary"
    proc = _regenerate(sweep, out, "--control", str(control))
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "summary.json").read_text())
    short, long = report["comparisons"]
    assert (short["prompt_tokens"], long["prompt_tokens"]) == (16, 128)
    assert len(report["reference_only_cells"]) == 2
    for group in (short, long):
        assert group["batch_size"] == 32 and group["reference_batch_size"] == 1
        assert group["unique_targets"] == group["distinct_prompt_ids"] == 3
        assert group["pairs"] == 6 and group["small_cells"] == 2
        assert group["measured_slots"] == [0, 16]
        assert {cell["prompt_tokens"] for cell in group["cells"]} == {group["prompt_tokens"]}
    assert short["identical_pairs"] == 5 and short["targets_identical_all_slots"] == 2
    assert short["identical_pairs_with_logprobs"] == 4
    assert {c["slot"]: c["identical_pairs_with_logprobs"] for c in short["cells"]} == {0: 3, 16: 1}
    assert short["first_divergence_histogram"] == {"0": 1}
    assert short["max_abs_chosen_logprob_gap"] == 0.75
    assert long["identical_pairs"] == 6 and long["targets_identical_all_slots"] == 3
    assert long["identical_pairs_with_logprobs"] == 6
    assert long["first_divergence_histogram"] == {}
    assert long["max_abs_chosen_logprob_gap"] == 0.0
    (counts,) = report["repeat_controls"]
    assert (counts["matches"], counts["trials"]) == (2, 2)
    assert counts["slot"] == 16 and counts["source"] == control.name
    assert counts["source_sha256"] == file_sha256(control)
    assert counts["prompts_sha256"] == read_run(control)[0].prompts_sha256
    assert counts["runtime"] != short["runtime"] == long["runtime"]
    assert len(report["runtimes"]) == 2  # Different generation lengths in the sweep and control.
    text = (out / "summary.md").read_text()
    assert "| 32 | 16 | 5/6 | 83.3% | 4/6 | 2/3 | 0=1 | 0.75 | 0,16 | 3 | 2/2 |" in text
    assert "| 32 | 128 | 6/6 | 100.0% | 6/6 | 3/3 | none | 0 | 0,16 | 3 | 2/2 |" in text
    assert "Whole-batch matches / trials" in text
    assert (counts["targets"], counts["repeats_per_target"]) == (1, 2)

    # A duplicated index entry must not count the same measurements twice.
    (sweep / "index.json").write_text(json.dumps({"cells": [*index, index[-1]]}))
    failure = _regenerate(sweep, out)
    assert failure.returncode != 0 and "duplicate sweep cell" in failure.stderr
    assert (out / "summary.md").read_text() == text


def test_mixed_corpora_at_the_same_length_are_rejected(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    assert main(["sweep", str(ROOT / "configs/quick.toml"), "--out", str(sweep)]) == 0
    first, second, *_ = (r for r in read_sweep_cells(sweep) if r.cell.batch_size == 4)
    assert first.cell.length == second.cell.length and first.cell.slot != second.cell.slot
    changed = [
        replace(row, prompt_id="other") if row.prompt_index == 0 else row for row in second.rows
    ]
    write_run(sweep / f"{second.digest}.jsonl", second.manifest, changed)
    with pytest.raises(ValueError, match="different target IDs"):
        write_summary(sweep, tmp_path / "summary", [])

    manifest = replace(second.manifest, prompts_sha256="b" * 64)
    digest = manifest_hash(second.cell, manifest)
    write_run(sweep / f"{digest}.jsonl", manifest, second.rows)
    cells = [
        {"cell": asdict(first.cell), "manifest_hash": first.digest},
        {"cell": asdict(second.cell), "manifest_hash": digest},
    ]
    (sweep / "index.json").write_text(json.dumps({"cells": cells}))
    with pytest.raises(ValueError, match="different prompt corpora"):
        write_summary(sweep, tmp_path / "summary", [])


def test_baseline_with_reference_only_has_no_candidate_rate(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    config = tmp_path / "reference.toml"
    config.write_text((ROOT / "configs/quick.toml").read_text().replace("[1, 4]", "[1]"))
    assert main(["sweep", str(config), "--out", str(sweep)]) == 0
    out = tmp_path / "summary"
    proc = _regenerate(sweep, out)
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "summary.json").read_text())
    assert not report["comparisons"] and not report["repeat_controls"]
    assert len(report["reference_only_cells"]) == 2
    assert "Engine notes are recorded" not in (out / "summary.md").read_text()


def test_runtime_groups_preserve_resolved_engine_and_only_publish_numeric_limits(
    tmp_path: Path,
) -> None:
    sweep = tmp_path / "sweep"
    assert main(["sweep", str(ROOT / "configs/quick.toml"), "--out", str(sweep)]) == 0
    cells = []
    for run in list(read_sweep_cells(sweep)):
        engine = EngineManifest(
            model="fixture/checkpoint",
            dtype="bfloat16" if run.cell.slot == 0 else "float16",
            max_model_len=2048,
            max_num_seqs=4,
            max_num_active_seqs=4,
            max_num_batched_tokens=256,
            max_num_scheduled_tokens=64 if run.cell.slot == 3 else 128,
            logprobs_mode="raw_logprobs",
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            notes=("1 target token step returned fewer than 5 requested top logprobs.",)
            if run.cell.length == 16 and run.cell.slot == 0
            else (),
        )
        secret = "private-fixture-value"
        if run.cell.length == 128 and run.cell.slot == 0:
            secret += "-changed"
        env = (("MBI_VLLM_KV_CACHE_MEMORY_BYTES", "65536"), ("VLLM_AUTH_TOKEN", secret))
        manifest = replace(
            run.manifest,
            backend="vllm-metal",
            model=engine.model,
            engine=engine,
            fake=None,
            env=env if run.cell.length == 16 else tuple(reversed(env)),
        )
        cell = replace(run.cell, checkpoint=engine.model)
        digest = manifest_hash(cell, manifest)
        write_run(sweep / f"{digest}.jsonl", manifest, run.rows)
        cells.append({"cell": asdict(cell), "manifest_hash": digest})
    (sweep / "index.json").write_text(json.dumps({"cells": cells}))
    out = tmp_path / "summary"
    write_summary(sweep, out, [])
    published = (out / "summary.json").read_text()
    report = json.loads(published)
    assert len(report["runtimes"]) == 4
    groups = report["comparisons"]
    assert sorted(row["prompt_tokens"] for row in groups) == [16] * 3 + [128] * 3
    assert all(row["pairs"] == 3 for row in groups)
    noted = [cell for row in report["comparisons"] for cell in row["cells"] if cell["engine_notes"]]
    assert len(noted) == 1
    assert noted[0]["prompt_tokens"] == 16 and noted[0]["slot"] == 0
    assert list(report["reference_engine_notes"].values()) == [noted[0]["engine_notes"]]
    assert {
        (r["engine"]["dtype"], r["engine"]["max_num_scheduled_tokens"]) for r in report["runtimes"]
    } == {("bfloat16", 128), ("float16", 128), ("float16", 64)}
    assert all(
        r["requested_limits"] == {"MBI_VLLM_KV_CACHE_MEMORY_BYTES": 65536}
        for r in report["runtimes"]
    )
    text = (out / "summary.md").read_text()
    assert "Engine notes are recorded for 2 measured cells in `summary.json`" in text
    assert "returned fewer" not in text
    assert "65536" in text and "bfloat16" in text
    assert "private-fixture-value" not in text + published
    assert "VLLM_AUTH_TOKEN" not in text + published


def test_partial_duplicate_and_ambiguous_controls_are_rejected(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    assert main(["sweep", str(ROOT / "configs/quick.toml"), "--out", str(sweep)]) == 0
    control = tmp_path / "controls.jsonl"
    assert (
        main(
            [
                "run",
                "--batch-sizes",
                "1,4",
                "--slots",
                "0,last",
                "--limit",
                "2",
                "--max-tokens",
                "2",
                "--repeat-control",
                "2",
                "--out",
                str(control),
            ]
        )
        == 0
    )
    manifest, rows = read_run(control)
    out = tmp_path / "summary"
    write_summary(sweep, out, [control])
    assert len(json.loads((out / "summary.json").read_text())["repeat_controls"]) == 3
    with pytest.raises(ValueError, match="duplicate repeat-control measurement"):
        write_summary(sweep, out, [control, control])
    for bad, error in (
        (rows[:-1], "incomplete"),
        ((*rows[:-1], rows[0]), "duplicate"),
        ((*rows[:-1], replace(rows[-1], prompt_id="ambiguous")), "prompt IDs"),
    ):
        write_run(control, manifest, bad)
        with pytest.raises(ValueError, match=error):
            write_summary(sweep, out, [control])


def test_rejects_empty_and_duplicate_logical_cells_and_nonfinite_gap(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    assert main(["sweep", str(ROOT / "configs/quick.toml"), "--out", str(sweep)]) == 0
    out = tmp_path / "summary"
    write_summary(sweep, out, [])
    published = {p.name: p.read_bytes() for p in out.iterdir()}
    run = next(r for r in read_sweep_cells(sweep) if r.cell.batch_size > 1)
    entry = {"cell": asdict(run.cell), "manifest_hash": run.digest}
    index = sweep / "index.json"

    other = replace(run.manifest, prompts_sha256="a" * 64)
    digest = manifest_hash(run.cell, other)
    write_run(sweep / f"{digest}.jsonl", other, run.rows)
    index.write_text(json.dumps({"cells": [entry, dict(entry, manifest_hash=digest)]}))
    with pytest.raises(ValueError, match="duplicate logical sweep cell"):
        write_summary(sweep, out, [])

    empty = replace(run.manifest, prompt_count=0)
    digest = manifest_hash(run.cell, empty)
    write_run(sweep / f"{digest}.jsonl", empty, [])
    index.write_text(json.dumps({"cells": [dict(entry, manifest_hash=digest)]}))
    with pytest.raises(ValueError, match="incomplete"):
        write_summary(sweep, out, [])

    index.write_text(json.dumps({"cells": [entry]}))
    source = sweep / f"{run.digest}.jsonl"
    records = [json.loads(line) for line in source.read_text().splitlines()]
    records[-1]["chosen_logprobs"][0] = float("nan")
    source.write_text("\n".join(map(json.dumps, records)) + "\n")
    with pytest.raises(ValueError, match="non-finite"):
        write_summary(sweep, out, [])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == published

    empty_row = replace(run.rows[0], completion=Completion((), (), (), ""), output_tokens=0)
    write_run(source, run.manifest, (empty_row, *run.rows[1:]))
    with pytest.raises(ValueError, match="nonempty token IDs"):
        write_summary(sweep, out, [])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == published


def test_rejects_unscored_tokens_in_repeat_control(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep"
    assert main(["sweep", str(ROOT / "configs/quick.toml"), "--out", str(sweep)]) == 0
    control = tmp_path / "control.jsonl"
    args = ["run", "--limit", "1", "--batch-sizes", "1", "--repeat-control", "1"]
    assert main([*args, "--out", str(control)]) == 0
    manifest, (row,) = read_run(control)
    manifest = replace(
        manifest, backend="http", fake=None, http=HttpManifest("http://localhost", "token-ids")
    )
    for scores in ((), (None,)):
        unscored = HttpCompletion((1,), scores, (), "one")
        write_run(control, manifest, [replace(row, completion=unscored, output_tokens=1)])
        with pytest.raises(ValueError, match="missing or non-finite chosen logprob"):
            write_summary(sweep, tmp_path / "summary", [control])
