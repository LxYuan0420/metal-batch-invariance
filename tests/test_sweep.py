import json
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mbi import invariant
from mbi import sweep as matrix
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.manifest import InvariantManifest, PackageRevision
from mbi.sweep import SweepModel, load_spec
from mbi.types import Completion, Sampling

CONFIG = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("backend", ["mlx-lm", "vllm-metal"])
def test_local_checkpoints_follow_the_selected_directory(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = replace(
        load_spec(CONFIG / "quick.toml"),
        backend=backend,
        models=(SweepModel("local", ("./model",)),),
    )
    for name in ("first", "second"):
        directory = tmp_path / name
        weights = directory / "weights"
        weights.mkdir(parents=True)
        (directory / "model").symlink_to(weights, target_is_directory=True)
        monkeypatch.chdir(directory)
        assert {c.checkpoint for c in spec.cells()} == {str(weights.resolve())}


@given(
    sizes=st.lists(st.integers(1, 32), unique=True, min_size=1, max_size=5),
    lengths=st.lists(st.integers(4, 2048), unique=True, min_size=1, max_size=5),
    slots=st.lists(st.sampled_from(("0", "mid", "last")), unique=True, min_size=1),
)
def test_matrix_is_the_product_of_distinct_axis_values(
    sizes: list[int], lengths: list[int], slots: list[str]
) -> None:
    spec = replace(
        load_spec(CONFIG / "full.toml"),
        models=(SweepModel("A", ("a", "b", "c")), SweepModel("B", ("d", "e", "f"))),
        batch_sizes=tuple(sizes),
        length_buckets=tuple(lengths),
        slots=tuple(slots),
    )
    cells = list(spec.cells())
    coordinates = {(c.model, c.quantization, c.length, c.batch_size, c.slot) for c in cells}
    expected = {
        (model.name, quant, length, size, {"0": 0, "mid": size // 2, "last": size - 1}[slot])
        for model in spec.models
        for quant in spec.quantizations
        for length in lengths
        for size in sizes
        for slot in slots
    }
    assert coordinates == expected
    assert len(cells) == len(expected)


@pytest.mark.parametrize(
    ("original", "invalid", "error"),
    [
        ('"fake"', '"unknown"', "backend"),
        ("[1, 4]", "[]", "nonempty"),
        ("[1, 4]", "[true]", "int"),
        ("[1, 4]", "[4, 4]", "duplicates"),
        ("[16, 128]", "[-1]", "positive"),
        ('"mid"', '"all"', "positions"),
        ('"mid"', '"4"', "out of range"),
        ('["stock"]', '["missing"]', "checkpoint per quantization"),
        ("[models.synthetic]", "[unused.synthetic]", "models must"),
        ('stock = "fake"', 'stock = ""', "nonempty strings"),
        ("prompt_count = 3", "prompt_count = 1", "at least two"),
        ("max_tokens = 4", "max_tokens = 0", "positive integer"),
    ],
)
def test_invalid_spec_fails_before_execution(
    tmp_path: Path, original: str, invalid: str, error: str
) -> None:
    path = tmp_path / "bad.toml"
    path.write_text((CONFIG / "quick.toml").read_text().replace(original, invalid, 1))
    with pytest.raises(ValueError, match=error):
        load_spec(path)


def test_interrupted_sweep_reuses_only_complete_matching_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_spec(CONFIG / "quick.toml")
    actual_generate = FakeBackend.generate
    calls = 0

    def interrupt(
        self: FakeBackend, prompts: list[str], *, sampling: Sampling
    ) -> tuple[Completion, ...]:
        nonlocal calls
        calls += 1
        if calls > spec.prompt_count:
            raise KeyboardInterrupt
        return actual_generate(self, prompts, sampling=sampling)

    with monkeypatch.context() as patch:
        patch.setattr(FakeBackend, "generate", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.execute(spec, tmp_path)
    (completed,) = tmp_path.glob("*.jsonl")
    before = completed.stat().st_mtime_ns
    assert not (tmp_path / "index.json").exists()
    expected = len(list(spec.cells()))
    assert matrix.execute(spec, tmp_path) == (expected - 1, 1)
    assert completed.stat().st_mtime_ns == before
    assert matrix.execute(spec, tmp_path) == (0, expected)
    manifest_read, _ = matrix.read_run(completed)
    cell = next(spec.cells())
    assert matrix.manifest_hash(cell, manifest_read) == matrix.manifest_hash(
        cell, replace(manifest_read, schema_version="2.0", notes=("new reader observation",))
    )
    rows = completed.read_text().splitlines()
    # A run with a valid manifest but a missing final generation is incomplete.
    completed.write_text("\n".join(rows[:-1]) + "\n")
    assert matrix.execute(spec, tmp_path) == (1, expected - 1)
    manifest = json.loads(rows[0])
    manifest["sampling"]["seed"] += 1
    completed.write_text("\n".join([json.dumps(manifest), *rows[1:]]) + "\n")
    assert matrix.execute(spec, tmp_path) == (1, expected - 1)
    assert matrix.execute(replace(spec, max_tokens=1), tmp_path) == (expected, 0)


def test_cli_report_compares_each_cell_with_its_batch_one_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(matrix, "open_backend", lambda *args, **kwargs: FakeBackend(diverge_at=0))
    assert main(["sweep", str(CONFIG / "quick.toml"), "--out", str(tmp_path)]) == 0
    assert main(["sweep-report", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "sweep-report.json").read_text())
    assert len(report) == 8
    for row in report:
        baseline = row["cell"]["batch_size"] == 1
        assert row["pairs"] == (0 if baseline else 3)
        assert row["pct_identical"] == (None if baseline else 0)
        assert row["max_abs_logprob"] == (None if baseline else 0.5)
    text = (tmp_path / "sweep-report.md").read_text()
    assert "🟩" not in text and text.count("🟥 0.0%") == 6


def test_report_rejects_incomplete_or_invalid_index(tmp_path: Path) -> None:
    assert main(["sweep-report", str(tmp_path)]) == 2
    index = tmp_path / "index.json"
    for data in ([], {"cells": [None]}):
        index.write_text(json.dumps(data))
        assert main(["sweep-report", str(tmp_path)]) == 2


def test_resume_requires_an_identifiable_metal_plugin(tmp_path: Path) -> None:
    spec = load_spec(CONFIG / "quick.toml")
    matrix.execute(spec, tmp_path)
    cell = next(spec.cells())
    digest = json.loads((tmp_path / "index.json").read_text())["cells"][0]["manifest_hash"]
    manifest, rows = matrix.read_run(tmp_path / f"{digest}.jsonl")
    path = tmp_path / "worker.jsonl"
    for commit in (None, "123abc"):
        source = replace(
            manifest,
            backend="vllm-metal",
            fake=None,
            packages=(("vllm-metal", PackageRevision(None, commit)),),
        )
        matrix.write_run(path, source, rows)
        assert matrix._can_resume(path, cell, matrix.manifest_hash(cell, source)) == bool(commit)


def test_resume_uses_runtime_snapshot_before_first_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_spec(CONFIG / "quick.toml")
    generate = FakeBackend.generate
    with monkeypatch.context() as run:

        def initialize_engine(
            self: FakeBackend, prompts: list[str], *, sampling: Sampling
        ) -> tuple[Completion, ...]:
            run.setenv("VLLM_WORKER_MULTIPROC_METHOD", "launcher-test-value")
            return generate(self, prompts, sampling=sampling)

        run.setattr(FakeBackend, "generate", initialize_engine)
        assert matrix.execute(spec, tmp_path) == (8, 0)
    assert matrix.execute(spec, tmp_path) == (0, 8)


def test_resume_separates_explicit_invariant_mode_from_stock(tmp_path: Path) -> None:
    spec = load_spec(CONFIG / "quick.toml")
    assert matrix.execute(spec, tmp_path) == (8, 0)
    with invariant.use_invariant():
        assert matrix.execute(spec, tmp_path) == (8, 0)
        assert matrix.execute(spec, tmp_path) == (0, 8)
    assert matrix.execute(spec, tmp_path) == (0, 8)


def test_resume_uses_confirmed_worker_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operations = ("vllm_metal.qmm",)

    class Worker(FakeBackend):
        def invariant_manifest(self) -> InvariantManifest:
            return InvariantManifest(True, operations)

    monkeypatch.setattr(matrix, "open_backend", lambda *args, **kwargs: Worker())
    spec = load_spec(CONFIG / "quick.toml")
    with invariant.use_invariant():
        assert matrix.execute(spec, tmp_path) == (8, 0)
        assert matrix.execute(spec, tmp_path) == (0, 8)
        operations = ("vllm_metal.paged_decode", "vllm_metal.qmm")
        assert matrix.execute(spec, tmp_path) == (8, 0)


def test_singleton_baseline_normalizes_numeric_slots(tmp_path: Path) -> None:
    path = tmp_path / "numeric.toml"
    path.write_text((CONFIG / "quick.toml").read_text().replace('"mid", "last"', '"2"'))
    spec = load_spec(path)
    assert {(c.batch_size, c.slot) for c in spec.cells()} == {(1, 0), (4, 0), (4, 2)}


def test_moved_sweep_cell_replays_from_its_saved_prompt_corpus(tmp_path: Path) -> None:
    source_dir = tmp_path / "sweep"
    assert main(["sweep", str(CONFIG / "quick.toml"), "--out", str(source_dir)]) == 0
    moved = source_dir.rename(tmp_path / "moved")
    index = json.loads((moved / "index.json").read_text())
    entry = next(item for item in index["cells"] if item["cell"]["slot"] == 2)
    source = moved / (entry["manifest_hash"] + ".jsonl")
    out = tmp_path / "replayed.jsonl"
    assert main(["replay", str(source), "--out", str(out)]) == 0
    original, rows = matrix.read_run(source)
    replayed, repeated = matrix.read_run(out)
    assert replayed.prompts_sha256 == original.prompts_sha256
    assert original.fake is not None and original.fake == replayed.fake
    assert {row.prompt_tokens for row in repeated} == {entry["cell"]["length"]}
    assert [(r.prompt_id, r.batch_size, r.slot, r.completion) for r in repeated] == [
        (r.prompt_id, r.batch_size, r.slot, r.completion) for r in rows
    ]
