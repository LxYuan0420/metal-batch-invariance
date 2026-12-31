"""Check that the offline rebuild detects changed inputs and changed publications."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pytest
from scripts import result_sources
from scripts.reproduce import EMBEDDED, REPORTS, history, reproduce
from scripts.reproduce_engine import families, kv_reuse
from scripts.reproduce_operators import qsa_schedules
from scripts.reproduce_studies import quant_formats, teacher_forward, training_chart
from scripts.result_tables import embedded

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy just the published records and documents, excluding local experiments."""
    results = tmp_path / "results"
    results.mkdir()
    digests = ROOT / "results/sources.sha256"
    shutil.copy(digests, results)
    sources = [line.split("  ")[1] for line in digests.read_text().splitlines()]
    for relative in [
        *sources,
        "docs/blog/finding-nondeterminism.md",
        "results/baseline-2027-01/README.md",
        "results/baseline-2027-01/summary.md",
        "results/baseline-2027-01/sweep-report.md",
        "tests/fixtures/fake-v1-1.md",
        *("results/" + name for name in (*EMBEDDED, *REPORTS)),
    ]:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, target)
    monkeypatch.setattr(result_sources, "ROOT", tmp_path)
    return results


def test_dashboard_separates_placements_worker_runs_and_solo_changes() -> None:
    from scripts.dashboard import render

    archived = json.loads(history(ROOT / "results"))
    baseline = archived["baseline"]
    assert baseline["recorded_at"] is None
    assert sum(row["pairs"] for row in baseline["checkpoints"]) == 9180
    assert sum(row["matches"] for row in baseline["checkpoints"]) == 9079
    stock, fixed, worker = archived["workers"]
    assert (stock["matches"], fixed["matches"], worker["matches"]) == (82, 100, 100)
    assert fixed["changed_solo"] == worker["changed_solo"] == 11
    assert worker["time_vs_stock"] == pytest.approx(worker["seconds"] / stock["seconds"])
    page = render((ROOT / "docs/dashboard/index.md").read_text())
    assert page.count("data:image/png;base64,") == 2
    assert "| Fixed 16 | 100/100 | 11/100 | 211.90 s |" in page


def test_rebuild_recovers_tables_and_preserves_prose(snapshot: Path) -> None:
    qsa = snapshot / "qsa-m2-max.md"
    control = snapshot.parent / "tests/fixtures/fake-v1-1.md"
    original = qsa.read_text()
    expected = control.read_bytes()
    changed = original.replace("| 16 | 8 | 1 |", "| 16 | 0 | 0 |")
    assert changed != original
    note = "Local explanation.\n\n"
    metrics = snapshot / "history/m2-max.json"
    metrics.parent.rename(snapshot / "previous-history")
    qsa.write_text(note + changed)
    control.write_text("outdated report\n")
    assert set(reproduce(snapshot, check=True)) == {control, qsa, metrics}
    assert not metrics.parent.exists()
    assert qsa.read_text() == note + changed
    assert control.read_text() == "outdated report\n"
    assert set(reproduce(snapshot, check=False)) == {control, qsa, metrics}
    assert metrics.read_bytes() == (snapshot / "previous-history/m2-max.json").read_bytes()
    assert qsa.read_text() == note + original
    assert control.read_bytes() == expected


def test_bad_input_prevents_partial_writes(snapshot: Path) -> None:
    control = snapshot.parent / "tests/fixtures/fake-v1-1.md"
    control.write_text("unchanged\n")
    (snapshot / "qsa-m2-max.json").write_text("{}\n")
    with pytest.raises(ValueError, match=r"SHA-256.*qsa-m2-max\.json"):
        reproduce(snapshot, check=False)
    assert control.read_text() == "unchanged\n"


def test_unverified_baseline_is_rejected_before_decompression(snapshot: Path) -> None:
    (snapshot / "baseline-2027-01/sweep-report.json.gz").write_bytes(b"invalid gzip")
    with pytest.raises(ValueError, match=r"SHA-256.*sweep-report"):
        reproduce(snapshot, check=True)


def test_missing_or_duplicated_table_fails(snapshot: Path) -> None:
    name = "qsa-m2-max.md"
    path = snapshot / name
    original = path.read_text()
    for text in ("# Missing\n", original * 2):
        path.write_text(text)
        with pytest.raises(ValueError, match=r"missing tables|unexpected table"):
            embedded(snapshot, path, EMBEDDED[name])


@pytest.mark.parametrize("ending", ["  \n", ""])
def test_final_row_is_fully_replaced(snapshot: Path, ending: str) -> None:
    name = "qsa-m2-max.md"
    path = snapshot / name
    table = path.read_text().split("Counts compare")[0].rstrip()
    value = "| 32 | 1 | 11 | 3 |"
    broken = table.replace(value, "| 32 | 1 | 99 | 9 |") + ending
    assert "99 | 9" in broken
    original = path.read_text()
    path.write_text(original.replace(table, broken.rstrip("\n")))
    assert embedded(snapshot, path, EMBEDDED[name]) == original
    # A final row at EOF may lack a terminating newline.
    path.write_text(original[: original.rindex("|") + 1] + ending)
    expected = path.read_text().rstrip() + "\n"
    assert embedded(snapshot, path, EMBEDDED[name]) == expected


def test_mislabeled_columns_fail_even_when_numbers_match(snapshot: Path) -> None:
    name = "qsa-m2-max.md"
    path = snapshot / name
    path.write_text(
        path.read_text().replace("FP16 changes | BF16 changes", "BF16 changes | FP16 changes")
    )
    with pytest.raises(ValueError, match="unexpected table"):
        embedded(snapshot, path, EMBEDDED[name])


def _replace_source(source: Path, payload: object) -> None:
    """Re-pin the test input to exercise validation after the digest check."""
    data = json.dumps(payload).encode()
    if source.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    source.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    manifest = source.parent / "sources.sha256"
    entries = manifest.read_text().splitlines()
    suffix = f"  results/{source.name}"
    manifest.write_text(
        "".join((digest + suffix if row.endswith(suffix) else row) + "\n" for row in entries)
    )


def test_quant_formats_requires_complete_results(snapshot: Path) -> None:
    source = snapshot / "quant-formats-m2-max.json.gz"
    study = result_sources.read_json(source)
    study["formats"][0]["float16"]["qmm"] = -1
    _replace_source(source, study)
    with pytest.raises(ValueError, match="mismatch count"):
        quant_formats(snapshot)
    study["formats"][0] = study["formats"][1]
    _replace_source(source, study)
    with pytest.raises(ValueError, match="unexpected quantized format"):
        quant_formats(snapshot)


def test_training_chart_rejects_dropped_steps_and_drift(snapshot: Path) -> None:
    source = snapshot / "rl-training-m2-max.json.gz"
    run = result_sources.read_json(source)
    run["steps"][0]["matched"][0] -= 0.01
    _replace_source(source, run)
    with pytest.raises(ValueError, match="matched policy"):
        training_chart(snapshot)
    run["steps"].pop()
    _replace_source(source, run)
    with pytest.raises(ValueError, match="incomplete training"):
        training_chart(snapshot)


def test_qsa_schedules_use_separate_paired_trials(snapshot: Path) -> None:
    source = snapshot / "qsa-m2-max.json"
    report = result_sources.read_json(source)
    report["timing_pairs"] = 3
    for samples in report["results"].values():
        for sample in samples:
            sample["direct"] = {
                "exact_rows": sample["rows"],
                "timing": {"stock_ms": [0.01, 0.02, 0.04], "fixed_ms": [0.02, 0.06, 0.01]},
            }
            sample["segmented"] = {
                "exact_rows": sample["rows"] - 1,
                "timing": {"stock_ms": [0.04, 0.08, 0.20], "fixed_ms": [0.06, 0.16, 0.02]},
            }
    _replace_source(source, report)
    # Direct ratios are 2, 3 and 0.25. Segmented ratios are 1.5, 2 and 0.1.
    rows = qsa_schedules(snapshot)
    assert "| FP16 | `solo` | 1/1 | 1/1 | 0/1 | 20.0 | 2.00\u00d7 | 1.50\u00d7 |" in rows


def test_qsa_schedules_reject_incomplete_evidence(snapshot: Path) -> None:
    source = snapshot / "qsa-m2-max.json"
    report = result_sources.read_json(source)
    case = report["results"]["float16"][0]

    def check(error: str) -> None:
        _replace_source(source, report)
        with pytest.raises(ValueError, match=error):
            qsa_schedules(snapshot)

    timing = case["segmented"]["timing"]
    original = timing["stock_ms"]
    for samples in (original[:-1], [0, *original[1:]], [float("nan"), *original[1:]]):
        timing["stock_ms"] = samples
        check("QSA timing")
    timing["stock_ms"] = original
    case["direct"]["exact_rows"] = case["rows"] + 1
    check("QSA exact rows")
    report["results"]["float16"].pop()
    check("QSA layouts")


def test_kv_reuse_rejects_inexact_hits_and_missing_probes(snapshot: Path) -> None:
    source = snapshot / "kv-reuse-m2-max.json"
    report = json.loads(source.read_bytes())
    cases = report["runs"][0]["cells"][1]["comparisons"]

    def check(error: str) -> None:
        _replace_source(source, report)
        with pytest.raises(ValueError, match=error):
            kv_reuse(snapshot)

    cases[0]["hit"] = 8
    check("cache hit length")
    cases.pop(0)
    check("five probes")


@pytest.mark.parametrize(
    ("method", "field", "value", "error"),
    [
        ("plain", "drafted", 1, "invalid draft counts"),
        ("ngram", "accepted", 0, "invalid draft counts"),
        ("draft_model", "drafted", 0, "invalid draft counts"),
        ("draft_model", "index", 8, "incomplete or duplicate"),
        ("ngram", "operations", [], "missing invariant"),
    ],
)
def test_spec_decode_rejects_invalid_evidence(
    snapshot: Path, method: str, field: str, value: object, error: str
) -> None:
    source = snapshot / "spec-decode-m2-max.json"
    runs = result_sources.read_json(source)
    run = runs[method]
    target = run if field == "operations" else run["cases"][0]
    target[field] = value
    _replace_source(source, runs)
    name = "spec-decode-m2-max.md"
    with pytest.raises(ValueError, match=error):
        embedded(snapshot, snapshot / name, EMBEDDED[name])


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("operations", "worker bindings"),
        ("first_score", "invalid first_score"),
        ("solo_first_token", "invalid solo_first_token"),
    ],
)
def test_families_rejects_partial_measurements(snapshot: Path, field: str, error: str) -> None:
    source = snapshot / "families-m2-max.json"
    report = result_sources.read_json(source)
    qwen = next(row for row in report["families"] if row["name"] == "Qwen3")
    qwen["invariant"][field].pop()
    _replace_source(source, report)
    with pytest.raises(ValueError, match=error):
        families(snapshot)


def test_family_report_rejects_duplicate_checkpoint_and_out_of_range_position(
    snapshot: Path,
) -> None:
    source = snapshot / "families-m2-max.json"
    report = result_sources.read_json(source)
    rows = report["families"]
    original = rows[-1]
    rows[-1] = rows[0]
    _replace_source(source, report)
    with pytest.raises(ValueError, match="distinct model families"):
        families(snapshot)
    rows[-1] = original
    rows[0]["stock"]["first_score"][0] = 16
    _replace_source(source, report)
    with pytest.raises(ValueError, match="invalid first_score"):
        families(snapshot)


def test_teacher_forward_recounts_chosen_bits_and_excludes_stops(snapshot: Path) -> None:
    source = snapshot / "rl-forward-m2-max-4bit.json.gz"
    study = result_sources.read_json(source)
    rows = study["rows"]
    # Only the second prompt emits tokens. Signed zero differs before the larger gap.
    for index, row in enumerate(rows):
        scores = [-1.0, 0.0, -0.5] if index == 1 else []
        row.update(token_ids=list(range(len(scores))), sampler=scores)
        for result in row["arms"].values():
            result.update(chosen=scores, exact_vectors=len(scores))
    stock = rows[1]["arms"]["stock"]
    stock.update(chosen=[-1.0, -0.0, -0.75], exact_vectors=0)
    _replace_source(source, study)
    report = teacher_forward(snapshot)
    assert report[0] == "| 4-bit | Stock | 1/3 | 0/3 | 0.25 | p001 / 1 |"
    assert "| 4-bit | Combined | 3/3 | 3/3 | 0 | — |" in report

    stock["exact_vectors"] = 2
    _replace_source(source, study)
    with pytest.raises(ValueError, match="exact vector count"):
        teacher_forward(snapshot)


def test_teacher_forward_requires_complete_aligned_evidence(snapshot: Path) -> None:
    source = snapshot / "rl-forward-m2-max-8bit.json.gz"
    study = result_sources.read_json(source)
    rows = study["rows"]
    rows[0], rows[1] = rows[1], rows[0]
    _replace_source(source, study)
    with pytest.raises(ValueError, match="prompt corpus in order"):
        teacher_forward(snapshot)

    rows[0], rows[1] = rows[1], rows[0]
    rows[0]["arms"]["attention"]["chosen"].append(-0.5)
    _replace_source(source, study)
    with pytest.raises(ValueError, match="one finite logprob"):
        teacher_forward(snapshot)
