"""Exercise the leaderboard against real archived runs and edited copies."""

from __future__ import annotations

import gzip
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from scripts.leaderboard import _measure, leaderboard
from scripts.leaderboard_view import render
from scripts.result_sources import ROOT


def test_rank_verified_runs_and_separate_stock_solo_changes(tmp_path: Path) -> None:
    for name in ("m2-on", "m2-off", "m2-tile32"):
        _copy_seed(tmp_path, name)
    rows = leaderboard(tmp_path)
    assert len(rows) == 3
    assert rows == sorted(rows, key=lambda r: (-r.matches, r.seconds, r.sha256))
    seeds = {row.run: row for row in rows}
    fixed = seeds["projection-schedules/tile32.jsonl.gz"]
    assert seeds["acceptance/off.jsonl.gz"].matches == 82
    assert seeds["acceptance/on.jsonl.gz"].seconds == pytest.approx(211.904815)
    assert fixed.matches == fixed.pairs == 100
    assert fixed.changed_solo == 11
    assert fixed.time_vs_stock == pytest.approx(1.311, abs=0.001)
    exported = json.loads(fixed.comparison_json())
    assert len(exported) == fixed.pairs
    assert all(set(item) == {"same_as_solo", "batch_seconds"} for item in exported)
    assert sum(item["batch_seconds"] for item in exported) == pytest.approx(fixed.seconds)
    page = render("<!-- leaderboard -->", [replace(fixed, model='"><b>injected</b>')])
    assert "<b>injected" not in page
    assert f'href="./{fixed.sha256}.json"' in page


def _copy_seed(root: Path, name: str) -> Path:
    results = ROOT / "results"
    (root / "submissions").mkdir(exist_ok=True)
    source = results / "submissions" / f"{name}.json"
    shutil.copy(source, root / "submissions")
    run = json.loads(source.read_text())["run"]
    (root / run).parent.mkdir(exist_ok=True)
    return Path(shutil.copy(results / run, root / run))


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    return _copy_seed(tmp_path, "m2-on")


def test_unpaired_run_never_invents_a_reference_or_trusts_the_score(archive: Path) -> None:
    root = archive.parents[1]
    (row,) = leaderboard(root)
    assert row.time_vs_stock is None and row.changed_solo is None
    source = root / "submissions/m2-on.json"
    source.write_text(source.read_text().replace('"matches": 100', '"matches": 99'))
    with pytest.raises(ValueError, match=r"m2-on\.json.*summary"):
        leaderboard(root)
    source.write_text(row.submission())
    duplicate = root / "duplicate.jsonl.gz"
    duplicate.write_bytes(gzip.compress(gzip.decompress(archive.read_bytes()), compresslevel=1))
    copy = _measure(root, duplicate.name).entry
    assert copy.sha256 != row.sha256
    source.with_name("duplicate.json").write_text(copy.submission())
    with pytest.raises(ValueError, match="duplicate run"):
        leaderboard(root)


def test_invalid_compression_names_the_submission(archive: Path) -> None:
    # A reserved deflate block type after a valid gzip header.
    archive.write_bytes(bytes.fromhex("1f8b08000000000000ff07"))
    with pytest.raises(ValueError, match=r"m2-on\.json.*decompress"):
        leaderboard(archive.parents[1])


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("batch_size", 8, "slot-zero batch"),
        ("latency_s", 0, "positive finite latency"),
        ("prompt_index", 17, "all prompts"),
    ],
)
def test_invalid_workload_cannot_generate_a_submission(
    archive: Path, field: str, value: int, error: str
) -> None:
    with gzip.open(archive, "rb") as stream:
        header, first, rest = stream.read().split(b"\n", 2)
    changed = json.dumps({**json.loads(first), field: value}).encode()
    archive.write_bytes(gzip.compress(b"\n".join((header, changed, rest)), compresslevel=1))
    with pytest.raises(ValueError, match=error):
        _measure(archive.parents[1], "acceptance/on.jsonl.gz")


def test_archive_paths_are_confined_to_results(archive: Path) -> None:
    root = archive.parents[1]
    with pytest.raises(ValueError, match="relative"):
        _measure(root, "../on.jsonl.gz")
    (root / "link.jsonl.gz").symlink_to(archive)
    with pytest.raises(ValueError, match="linked"):
        _measure(root, "link.jsonl.gz")
