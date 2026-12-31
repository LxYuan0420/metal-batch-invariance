import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest
from mbi.cli import main
from mbi.manifest import FakeManifest, collect_manifest, parse_schema_version
from mbi.store import read_run, write_run
from mbi.types import Completion, Generation, Sampling

FIXTURES = Path(__file__).parent / "fixtures"
V1_0 = FIXTURES / "fake-v1-0.jsonl"
V1_1 = FIXTURES / "fake-v1-1.jsonl"


def _rewrite_manifest(source: Path, dest: Path, **updates: object) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    header.update(updates)
    dest.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1, (1, 0)),
        ("1.0", (1, 0)),
        ("1.1", (1, 1)),
        (2, (2, 0)),
        ("2.3", (2, 3)),
    ],
)
def test_parse_schema_version_accepts_legacy_int_and_major_minor(
    raw: object, expected: tuple[int, int]
) -> None:
    assert parse_schema_version(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [0, -1, True, False, 1.1, None, "", "1", "0.1", "v1.0", "1.2.3", "1.-1", " 1.0"],
)
def test_parse_schema_version_rejects_malformed_values(bad: object) -> None:
    with pytest.raises(ValueError, match="invalid schema_version"):
        parse_schema_version(bad)


def test_reads_golden_v1_0_and_v1_1_fixtures_and_reports(tmp_path: Path) -> None:
    m0, r0 = read_run(V1_0)
    assert m0.schema_version == "1.0"
    assert m0.backend == "fake"
    assert m0.notes == ()
    assert m0.engine is None
    assert m0.fake is None
    assert m0.target_id is None
    assert len(r0) == 6

    m1, r1 = read_run(V1_1)
    assert m1.schema_version == "1.1"
    assert m1.model == "toy-fake"
    assert m1.quantization == "4bit"
    assert m1.fake == FakeManifest(diverge_at=1, diverge_from_batch=2, slot_flip=None)
    assert len(r1) == 12

    for name, fixture, expected_pct in (("v1_0", V1_0, 100.0), ("v1_1", V1_1, 0.0)):
        report = tmp_path / f"{name}.md"
        doc = tmp_path / f"{name}.json"
        assert main(["report", str(fixture), "--report", str(report), "--json", str(doc)]) == 0
        assert "Identical:" in report.read_text(encoding="utf-8")
        payload = json.loads(doc.read_text(encoding="utf-8"))
        assert payload["summary"]["n_pairs"] > 0
        assert payload["summary"]["pct_identical"] == expected_pct


def test_target_id_round_trips_literally_and_is_omitted_when_unset(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    source, rows = read_run(V1_1)
    target = " 001 "
    manifest = collect_manifest(
        backend="fake",
        model=source.model,
        quantization=source.quantization,
        batch_sizes=(1,),
        slots="0",
        limit=None,
        sampling=source.sampling,
        prompt_count=1,
        prompts_sha256=source.prompts_sha256,
        target_id=target,
    )
    record = replace(rows[1], prompt_id=target)
    write_run(path, manifest, (record,))
    assert read_run(path) == (manifest, (record,))
    assert manifest.target_id == target
    with pytest.raises(ValueError, match="manifest target_id"):
        write_run(path, manifest, rows)
    _rewrite_manifest(path, path, target_id="other")
    with pytest.raises(ValueError, match="manifest target_id"):
        read_run(path)
    write_run(path, replace(manifest, target_id=None), (record,))
    assert "target_id" not in json.loads(path.read_text().splitlines()[0])


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "1.5"},
        {"target_id": ""},
        {"target_id": 1},
        {"limit": 1},
        {"prompt_count": 2},
    ],
)
def test_rejects_invalid_target_selection(tmp_path: Path, change: dict[str, object]) -> None:
    path = tmp_path / "invalid.jsonl"
    header = {
        "schema_version": "1.6",
        "invariant": {"enabled": False, "swapped_ops": []},
        "target_id": "p001",
        "prompt_count": 1,
        "limit": None,
    }
    _rewrite_manifest(V1_1, path, **(header | change))
    with pytest.raises(ValueError, match="target_id"):
        read_run(path)


def test_gzip_detection_uses_contents_and_writes_stay_plain(tmp_path: Path) -> None:
    expected = read_run(V1_1)
    archive = tmp_path / "renamed.jsonl"
    archive.write_bytes(gzip.compress(V1_1.read_bytes()))
    assert read_run(archive) == expected

    plain = tmp_path / "plain.jsonl.gz"
    write_run(plain, *expected)
    assert plain.read_bytes().startswith(b"{")
    assert read_run(plain) == expected


def test_gzip_limit_applies_across_members(tmp_path: Path) -> None:
    archive = tmp_path / "oversized.gz"
    padding = gzip.compress(b" " * (16 * 1024 * 1024), compresslevel=1)
    archive.write_bytes(gzip.compress(V1_0.read_bytes()) + padding)
    with pytest.raises(ValueError, match="exceeds 16 MiB"):
        read_run(archive)


@pytest.mark.parametrize("trailer", [b"", bytes(8)], ids=["truncated", "bad-checksum"])
def test_invalid_gzip_preserves_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], trailer: bytes
) -> None:
    archive = tmp_path / "damaged.jsonl.gz"
    archive.write_bytes(gzip.compress(V1_0.read_bytes())[:-8] + trailer)
    report = tmp_path / "report.md"
    report.write_text("keep")
    assert main(["report", str(archive), "--report", str(report)]) == 2
    error = capsys.readouterr().err
    assert archive.name in error and "gzip" in error
    assert report.read_text() == "keep"


def test_accepts_explicit_older_minor_string(tmp_path: Path) -> None:
    target = tmp_path / "explicit-1-0.jsonl"
    _rewrite_manifest(V1_0, target, schema_version="1.0")
    manifest, records = read_run(target)
    assert manifest.schema_version == "1.0"
    assert len(records) == 6


@pytest.mark.parametrize(
    ("update", "field"),
    [
        ({"token_ids": [770.9, 993, 580, 859]}, "token_id"),
        ({"batch_size": 1.9}, "batch_size"),
        ({"slot": "0"}, "slot"),
        ({"output_tokens": 4.0}, "output_tokens"),
        ({"latency_s": float("inf")}, "latency_s"),
        ({"latency_s": 10**400}, "latency_s"),
        ({"chosen_logprobs": [float("nan"), -0.1, -0.15, -0.2]}, "logprob"),
    ],
)
def test_compare_rejects_invalid_numbers_before_writing_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], update: dict[str, object], field: str
) -> None:
    candidate = tmp_path / "candidate.jsonl"
    lines = V1_0.read_text().splitlines()
    lines[1] = json.dumps(json.loads(lines[1]) | update).replace("Infinity", "1e999")
    candidate.write_text("\n".join(lines) + "\n")
    report, document = tmp_path / "report.md", tmp_path / "report.json"
    for path in (report, document):
        path.write_text("keep")
    args = ["compare", str(V1_0), str(candidate), "--require-identical"]
    assert main([*args, "--report", str(report), "--json", str(document)]) == 2
    assert field in capsys.readouterr().err
    assert report.read_text() == document.read_text() == "keep"


@pytest.mark.parametrize(
    ("version", "pattern"),
    [
        (2, "major version 2 is not supported"),
        ("2.0", "major version 2 is not supported"),
        ("1.7", "minor version 7 is newer than supported"),
        ("0.9", "invalid schema_version"),
        (True, "invalid schema_version"),
    ],
)
def test_rejects_unsupported_schema_versions(tmp_path: Path, version: object, pattern: str) -> None:
    target = tmp_path / "bad-version.jsonl"
    _rewrite_manifest(V1_1, target, schema_version=version)
    with pytest.raises(ValueError, match=pattern):
        read_run(target)


@pytest.mark.parametrize(
    "state",
    [
        None,
        {},
        {"enabled": 1},
        {"enabled": True, "swapped_ops": [3]},
        {"enabled": True, "swapped_ops": ["qmm", "qmm"]},
        {"enabled": False, "swapped_ops": ["matmul"]},
    ],
)
def test_rejects_invalid_invariant_state(tmp_path: Path, state: object) -> None:
    target = tmp_path / "invalid.jsonl"
    _rewrite_manifest(V1_1, target, schema_version="1.3", invariant=state)
    with pytest.raises(ValueError, match="invariant"):
        read_run(target)


def test_atomic_write_preserves_existing_file_on_serialization_failure(tmp_path: Path) -> None:
    manifest = collect_manifest(
        backend="fake",
        model=None,
        quantization=None,
        batch_sizes=(1,),
        slots="0",
        limit=1,
        sampling=Sampling(max_tokens=1, top_logprobs=1),
        prompt_count=1,
        prompts_sha256="abc",
        created_at="2026-01-01T00:00:00Z",
    )
    bad = Generation(
        prompt_id="p000",
        prompt_index=0,
        slot=0,
        batch_size=1,
        completion=Completion((1,), (float("nan"),), (), "1"),
        latency_s=0.0,
        output_tokens=1,
    )
    existing = tmp_path / "keep.jsonl"
    sentinel = V1_1.read_text(encoding="utf-8")
    existing.write_text(sentinel, encoding="utf-8")
    with pytest.raises(ValueError):
        write_run(existing, manifest, (bad,))
    assert existing.read_text(encoding="utf-8") == sentinel
    assert list(tmp_path.iterdir()) == [existing]


def test_store_rejects_corrupt_records_and_fake_manifest_fields(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no manifest"):
        read_run(empty)

    repeated = tmp_path / "repeated.jsonl"
    first = V1_1.read_text(encoding="utf-8").splitlines()[0]
    repeated.write_text(f"{first}\n{first}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeats the manifest"):
        read_run(repeated)

    bad_notes = tmp_path / "bad-notes.jsonl"
    _rewrite_manifest(V1_1, bad_notes, notes=[123])
    with pytest.raises(ValueError, match="manifest notes must be a list of strings"):
        read_run(bad_notes)

    bad_engine = tmp_path / "bad-engine.jsonl"
    _rewrite_manifest(V1_1, bad_engine, engine="not-an-object")
    with pytest.raises(ValueError, match="manifest engine is not an object"):
        read_run(bad_engine)

    for payload, pattern in (
        ("not-an-object", "manifest fake is not an object"),
        ({"diverge_at": "1", "diverge_from_batch": 2, "slot_flip": None}, "diverge_at"),
        ({"diverge_at": True, "diverge_from_batch": 2, "slot_flip": None}, "diverge_at"),
        ({"diverge_at": 1, "diverge_from_batch": 1, "slot_flip": None}, "diverge_from_batch"),
        ({"diverge_at": 1, "diverge_from_batch": 2, "slot_flip": 0.5}, "slot_flip"),
    ):
        bad_fake = tmp_path / "bad-fake.jsonl"
        _rewrite_manifest(V1_1, bad_fake, fake=payload)
        with pytest.raises(ValueError, match=pattern):
            read_run(bad_fake)


def test_negative_fake_divergence_setting_round_trips_through_cli(tmp_path: Path) -> None:
    out = tmp_path / "run.jsonl"
    assert main(["run", "--diverge-at", "-1", "--limit", "1", "--out", str(out)]) == 0
    manifest, _ = read_run(out)
    assert manifest.fake is not None and manifest.fake.diverge_at == -1


def test_reader_rejects_missing_repeat_observations(tmp_path: Path) -> None:
    source = tmp_path / "incomplete.jsonl"
    _rewrite_manifest(V1_1, source, schema_version="1.2", repeat_control=2)
    with pytest.raises(ValueError, match="repeat trials differ"):
        read_run(source)
