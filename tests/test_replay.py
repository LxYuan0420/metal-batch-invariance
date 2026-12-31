import json
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from mbi import invariant, replay
from mbi.backends.fake import FakeBackend
from mbi.backends.vllm_metal import VllmLimits
from mbi.cli import main
from mbi.manifest import (
    SCHEMA_VERSION,
    EngineManifest,
    FakeManifest,
    InvariantManifest,
    PackageRevision,
    collect_manifest,
)
from mbi.prompts import build_prompts, dumps_prompts, file_sha256
from mbi.replay import (
    VersionDriftWarning,
    detect_version_drift,
    format_drift_warning,
    replay_run,
)
from mbi.runner import run_to_path
from mbi.store import read_run, write_run
from mbi.types import Completion, Generation, Sampling

FIXTURES = Path(__file__).parent / "fixtures"
V1_0 = FIXTURES / "fake-v1-0.jsonl"
V1_1 = FIXTURES / "fake-v1-1.jsonl"


def _token_map(records: tuple[Generation, ...]) -> dict[tuple[str, int, int], tuple[int, ...]]:
    return {
        (record.prompt_id, record.batch_size, record.slot): record.completion.token_ids
        for record in records
    }


def test_run_and_replay_keep_the_prompts_they_read(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    rows = build_prompts(2)
    original = ("\r\n" + dumps_prompts(rows)).encode()
    edited = dumps_prompts([replace(rows[0], text="edited"), rows[1]])
    path.write_bytes(original)
    digest = file_sha256(path)

    class EditingBackend(FakeBackend):
        def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            path.write_text(edited)
            return super().generate(prompts, sampling=sampling)

    source, out = tmp_path / "run.jsonl", tmp_path / "replay.jsonl"
    manifest, records = run_to_path(
        EditingBackend(),
        prompts_path=path,
        out=source,
        model=None,
        quantization=None,
        batch_sizes=(1, 2),
        slot_spec="0",
        sampling=Sampling(max_tokens=4),
        limit=1,
    )
    assert manifest.prompts_sha256 == digest
    with pytest.raises(ValueError, match="checksum mismatch"):
        replay_run(source, out=out, prompts_path=path)
    assert not out.exists()

    path.write_bytes(original)

    def edit_after_verification(_message: str) -> None:
        path.write_text(edited)

    replayed = replay_run(
        source, out=out, prompts_path=path, installed={}, report_drift=edit_after_verification
    )
    assert path.read_text() == edited
    assert replayed.manifest.prompts_sha256 == digest
    assert _token_map(replayed.records) == _token_map(records)


def test_detect_version_drift_reports_each_changed_package() -> None:
    manifest = collect_manifest(
        backend="fake",
        model=None,
        quantization=None,
        batch_sizes=(1,),
        slots="0",
        limit=1,
        sampling=Sampling(max_tokens=2, top_logprobs=1),
        prompt_count=1,
        prompts_sha256="abc",
        created_at="2026-01-01T00:00:00Z",
    )
    recorded = dict(manifest.packages)
    assert detect_version_drift(manifest, installed=recorded) == ()

    changed = dict(recorded)
    changed["numpy"] = PackageRevision("9.9.9", None)
    changed["vllm-metal"] = PackageRevision("0.34.0", "deadbeef")
    changed["mlx"] = PackageRevision(None, "cafebabe")
    drifts = detect_version_drift(manifest, installed=changed)
    assert [drift.name for drift in drifts] == ["mlx", "numpy", "vllm-metal"]
    message = format_drift_warning(drifts)
    assert "mlx: recorded not installed -> installed @cafebabe" in message
    assert "numpy:" in message and "9.9.9" in message
    assert "vllm-metal: recorded not installed -> installed 0.34.0@deadbeef" in message


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("batch_sizes", [], "batch sizes are empty"),
        ("batch_sizes", [1, 1], "batch sizes must be unique"),
        ("batch_sizes", [0], "positive integers"),
        ("batch_sizes", [1.5], "positive integers"),
        ("batch_sizes", [True], "positive integers"),
        ("batch_sizes", ["1"], "positive integers"),
        ("slots", "2", "slot out of range"),
        ("slots", 0, "slots must be a string"),
        ("limit", -1, "limit must be positive"),
        ("limit", 1.5, "limit"),
        ("limit", "1", "limit"),
        ("repeat_control", 0.5, "nonnegative integer"),
    ],
)
def test_replay_rejects_invalid_plan_before_opening_backend(
    field: str,
    value: object,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_open(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid replay plan reached the backend")

    monkeypatch.setattr(replay, "open_backend", unexpected_open)
    source, out = tmp_path / "run.jsonl", tmp_path / "replay.jsonl"
    header, *rows = V1_1.read_text().splitlines()
    manifest = json.loads(header)
    manifest[field] = value
    source.write_text("\n".join([json.dumps(manifest), *rows]))
    out.write_bytes(b"keep existing output")
    assert main(["replay", str(source), "--out", str(out)]) == 2
    assert message in capsys.readouterr().err
    assert out.read_bytes() == b"keep existing output"


@pytest.mark.parametrize("schedules", [("qmm", "solo_qmm"), ("matmul", "matmul_tile32")])
def test_replay_refuses_contradictory_projection_schedules(
    tmp_path: Path, schedules: tuple[str, str]
) -> None:
    manifest, records = read_run(V1_1)
    conflicting = InvariantManifest(True, tuple(f"mlx_lm.{name}" for name in schedules))
    run, output = tmp_path / "run.jsonl", tmp_path / "out.jsonl"
    write_run(
        run,
        replace(
            manifest,
            schema_version=SCHEMA_VERSION,
            backend="mlx-lm",
            fake=None,
            invariant=conflicting,
        ),
        records,
    )
    with pytest.raises(ValueError, match="choose one projection"):
        replay_run(run, out=output, installed=dict(manifest.packages))
    assert not output.exists()


@pytest.mark.parametrize("fixture", [V1_0, V1_1])
def test_replay_golden_fixtures_reproduces_identical_token_ids(
    fixture: Path, tmp_path: Path
) -> None:
    source_manifest, source_records = read_run(fixture)
    out = tmp_path / f"replayed-{fixture.name}"
    result = replay_run(
        fixture,
        out=out,
        created_at="2026-02-01T00:00:00Z",
        installed=dict(source_manifest.packages),
    )
    assert result.drifts == ()
    assert result.manifest.schema_version == SCHEMA_VERSION
    assert result.manifest.model == source_manifest.model
    assert result.manifest.quantization == source_manifest.quantization
    assert result.manifest.batch_sizes == source_manifest.batch_sizes
    assert result.manifest.slots == source_manifest.slots
    assert result.manifest.sampling == source_manifest.sampling
    assert result.manifest.limit == source_manifest.limit
    assert _token_map(result.records) == _token_map(source_records)
    loaded_manifest, loaded_records = read_run(out)
    assert loaded_manifest == result.manifest
    assert _token_map(loaded_records) == _token_map(source_records)


def test_cli_records_and_replays_effective_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.jsonl"
    out = tmp_path / "replay.jsonl"
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", " YES ")
    ops = SimpleNamespace(matmul=abs)
    invariant.register("matmul", ops, "matmul", int, supports=lambda *args: True)
    try:
        assert main(["run", "--limit", "1", "--batch-sizes", "1", "--out", str(source)]) == 0
        original, rows = read_run(source)
        assert original.invariant == InvariantManifest(True, ("matmul",))
        assert not invariant.is_enabled()

        monkeypatch.delenv("VLLM_BATCH_INVARIANT")
        result = replay_run(source, out=out)
        assert result.manifest.invariant == original.invariant
        assert _token_map(result.records) == _token_map(rows)
    finally:
        invariant.unregister("matmul")

    with pytest.raises(ValueError, match=r"invariant mode mismatch.*matmul"):
        replay_run(source, out=out)
    assert not invariant.is_enabled()
    assert read_run(out)[0] == result.manifest


def test_replay_rejects_active_mode_for_a_stock_run(tmp_path: Path) -> None:
    with invariant.use_invariant(), pytest.raises(ValueError, match="invariant mode mismatch"):
        replay_run(V1_1, out=tmp_path / "replay.jsonl", report_drift=lambda _: None)


def test_replay_restores_fake_divergence_settings_from_cli_and_api(tmp_path: Path) -> None:
    orig_cli = tmp_path / "diverging-cli.jsonl"
    assert (
        main(
            [
                "run",
                "--backend",
                "fake",
                "--batch-sizes",
                "1,2",
                "--slots",
                "0",
                "--max-tokens",
                "3",
                "--limit",
                "1",
                "--diverge-at",
                "1",
                "--out",
                str(orig_cli),
            ]
        )
        == 0
    )
    orig_manifest, orig_rows = read_run(orig_cli)
    assert orig_manifest.fake == FakeManifest(diverge_at=1, diverge_from_batch=2, slot_flip=None)
    batch_two = next(row for row in orig_rows if row.batch_size == 2)
    assert batch_two.completion.token_ids == (770, 994, 580)

    replayed_cli = tmp_path / "replayed-cli.jsonl"
    assert main(["replay", str(orig_cli), "--out", str(replayed_cli)]) == 0
    replayed_manifest, replayed_rows = read_run(replayed_cli)
    assert replayed_manifest.fake == orig_manifest.fake
    assert _token_map(replayed_rows) == _token_map(orig_rows)

    # Full FakeBackend settings (diverge_from_batch and slot_flip) also survive replay.
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(6)), encoding="utf-8")
    orig_api = tmp_path / "diverging-api.jsonl"
    backend = FakeBackend(diverge_at=1, diverge_from_batch=4, slot_flip=0)
    api_manifest, api_rows = run_to_path(
        backend,
        prompts_path=prompts,
        out=orig_api,
        model=None,
        quantization=None,
        batch_sizes=(1, 2, 4),
        slot_spec="0,last",
        sampling=Sampling(max_tokens=4),
        limit=1,
    )
    assert api_manifest.fake == FakeManifest(diverge_at=1, diverge_from_batch=4, slot_flip=0)
    replayed_api = tmp_path / "replayed-api.jsonl"
    result = replay_run(
        orig_api,
        out=replayed_api,
        prompts_path=prompts,
        installed=dict(api_manifest.packages),
    )
    assert result.manifest.fake == api_manifest.fake
    assert _token_map(result.records) == _token_map(api_rows)


def test_replay_warns_on_drift_without_hiding_backend_warnings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_api = tmp_path / "api.jsonl"
    with pytest.warns(VersionDriftWarning, match=r"numpy: recorded 1\.26\.0 -> installed"):
        result = replay_run(V1_0, out=out_api)
    assert any(drift.name == "numpy" for drift in result.drifts)

    real_generate = FakeBackend.generate

    def noisy_generate(
        self: FakeBackend, prompts: list[str], *, sampling: Sampling
    ) -> tuple[Completion, ...]:
        warnings.warn("backend runtime notice", UserWarning, stacklevel=2)
        return real_generate(self, prompts, sampling=sampling)

    monkeypatch.setattr(FakeBackend, "generate", noisy_generate)
    out_cli = tmp_path / "cli.jsonl"
    with pytest.warns(UserWarning, match="backend runtime notice"):
        code = main(["replay", str(V1_0), "--out", str(out_cli)])
    assert code == 0
    captured = capsys.readouterr()
    assert "warning: package version drift detected:" in captured.err
    assert "numpy: recorded 1.26.0 -> installed" in captured.err
    assert "replayed 6 generations" in captured.out
    _orig_manifest, orig_records = read_run(V1_0)
    _new_manifest, new_records = read_run(out_cli)
    assert _token_map(new_records) == _token_map(orig_records)

    monkeypatch.setattr(FakeBackend, "generate", real_generate)
    out_clean = tmp_path / "clean.jsonl"
    assert main(["replay", str(out_cli), "--out", str(out_clean)]) == 0
    clean_captured = capsys.readouterr()
    assert clean_captured.err == ""
    assert "replayed 6 generations" in clean_captured.out


def test_replay_rejects_same_source_and_output_path(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    original = V1_1.read_text(encoding="utf-8")
    source.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="must differ from the source run path"):
        replay_run(source, out=source)
    alias = tmp_path / "sub" / ".." / "source.jsonl"
    with pytest.raises(ValueError, match="must differ from the source run path"):
        replay_run(source, out=alias)
    link = tmp_path / "link.jsonl"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="must differ from the source run path"):
        replay_run(source, out=link)
    assert main(["replay", str(source), "--out", str(source)]) == 2
    assert source.read_text(encoding="utf-8") == original


def test_replay_discovers_adjacent_sweep_prompts_and_rejects_unsafe_paths(tmp_path: Path) -> None:
    sweep_dir = tmp_path / "sweep"
    prompts_dir = sweep_dir / "prompts"
    prompts_dir.mkdir(parents=True)
    custom_prompts = build_prompts(4, seed=99)
    prompt_bytes = dumps_prompts(custom_prompts).encode("utf-8")
    tmp_prompt = tmp_path / "staging.jsonl"
    tmp_prompt.write_bytes(prompt_bytes)
    sha = file_sha256(tmp_prompt)
    adjacent = prompts_dir / f"{sha}.jsonl"
    adjacent.write_bytes(prompt_bytes)

    cell_path = sweep_dir / "cell.jsonl"
    orig_manifest, orig_rows = run_to_path(
        FakeBackend(diverge_at=1),
        prompts_path=adjacent,
        out=cell_path,
        model=None,
        quantization="stock",
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=4),
        limit=2,
    )

    replayed = tmp_path / "replayed-cell.jsonl"
    result = replay_run(cell_path, out=replayed, installed=dict(orig_manifest.packages))
    assert _token_map(result.records) == _token_map(orig_rows)

    # Tampered adjacent prompt file fails checksum verification.
    adjacent.write_text(dumps_prompts(build_prompts(4, seed=100)), encoding="utf-8")
    with pytest.raises(ValueError, match="prompts checksum mismatch"):
        replay_run(cell_path, out=tmp_path / "tampered.jsonl")

    # Symlink escaping prompts/ is rejected even if its target bytes match the checksum.
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(prompt_bytes)
    adjacent.unlink()
    adjacent.symlink_to(outside)
    with pytest.raises(ValueError, match="resolves outside"):
        replay_run(cell_path, out=tmp_path / "escaped.jsonl")

    # Path-traversal checksums never probe prompts/ and fail checksum verification.
    traversal = sweep_dir / "traversal.jsonl"
    lines = cell_path.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    header["prompts_sha256"] = "../../etc/passwd"
    traversal.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompts checksum mismatch"):
        replay_run(traversal, out=tmp_path / "traversal-out.jsonl")


def test_replay_rejects_prompt_checksum_mismatch_and_unknown_schema(tmp_path: Path) -> None:
    wrong_prompts = tmp_path / "other-prompts.jsonl"
    wrong_prompts.write_text(dumps_prompts(build_prompts(4)), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match="prompts checksum mismatch"):
        replay_run(V1_1, out=out, prompts_path=wrong_prompts)
    assert main(["replay", str(V1_1), "--prompts", str(wrong_prompts), "--out", str(out)]) == 2

    bad_schema = tmp_path / "v2.jsonl"
    lines = V1_1.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    header["schema_version"] = "2.0"
    bad_schema.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")
    assert main(["replay", str(bad_schema), "--out", str(out)]) == 2


def test_replay_forwards_vllm_settings_and_closes_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(4)), encoding="utf-8")
    source_out = tmp_path / "vllm-source.jsonl"
    base_manifest = collect_manifest(
        backend="vllm-metal",
        model="org/toy-model",
        quantization="4bit",
        batch_sizes=(1, 2),
        slots="0",
        limit=1,
        sampling=Sampling(max_tokens=3, top_logprobs=2, seed=5),
        prompt_count=1,
        prompts_sha256=file_sha256(prompts),
        created_at="2026-01-01T00:00:00Z",
        engine=EngineManifest(
            model="org/toy-model",
            dtype="float16",
            max_model_len=2048,
            max_num_seqs=12,
            max_num_active_seqs=12,
            max_num_batched_tokens=128,
            max_num_scheduled_tokens=128,
            logprobs_mode="raw_logprobs",
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            notes=(),
        ),
    )
    write_run(source_out, base_manifest, ())

    opened: list[dict[str, object]] = []
    closed: list[bool] = []

    class StubBackend:
        name = "vllm-metal"

        def generate(self, batch: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            return FakeBackend().generate(batch, sampling=sampling)

        def close(self) -> None:
            closed.append(True)

    def fake_open(
        name: str,
        *,
        model: str | None,
        diverge_at: int | None,
        max_num_seqs: int | None = None,
        legacy_qmm: bool = False,
        worker_ops: tuple[str, ...] = (),
        vllm_limits: VllmLimits | None = None,
    ) -> StubBackend:
        assert not legacy_qmm and not worker_ops
        assert vllm_limits == VllmLimits.from_env(dict(base_manifest.env))
        opened.append(
            {
                "name": name,
                "model": model,
                "diverge_at": diverge_at,
                "max_num_seqs": max_num_seqs,
            }
        )
        return StubBackend()

    monkeypatch.setattr(replay, "open_backend", fake_open)
    out = tmp_path / "replayed-vllm.jsonl"
    result = replay_run(
        source_out,
        out=out,
        prompts_path=prompts,
        installed=dict(base_manifest.packages),
    )
    assert opened == [
        {"name": "vllm-metal", "model": "org/toy-model", "diverge_at": None, "max_num_seqs": 12}
    ]
    assert closed == [True]
    assert result.manifest.model == "org/toy-model"
    assert result.manifest.quantization == "4bit"
    assert len(result.records) == 2

    # Without an engine block, vllm-metal replay falls back to at least DEFAULT_MAX_NUM_SEQS.
    source_no_engine = tmp_path / "vllm-no-engine.jsonl"
    write_run(source_no_engine, replace(base_manifest, engine=None), ())
    opened.clear()
    closed.clear()
    replay_run(
        source_no_engine,
        out=tmp_path / "replayed-no-engine.jsonl",
        prompts_path=prompts,
        installed=dict(base_manifest.packages),
    )
    assert opened[0]["max_num_seqs"] == 64
    assert closed == [True]


def test_old_unrecorded_divergence_is_visible(tmp_path: Path) -> None:
    source = tmp_path / "old.jsonl"
    args = [
        "run",
        "--diverge-at",
        "1",
        "--batch-sizes",
        "1,2",
        "--limit",
        "1",
        "--out",
        str(source),
    ]
    assert main(args) == 0
    lines = source.read_text().splitlines()
    header = json.loads(lines[0])
    header.pop("fake")
    header["schema_version"] = 1
    source.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    with pytest.warns(UserWarning, match="omitted fake divergence settings"):
        assert main(["replay", str(source), "--out", str(tmp_path / "copy.jsonl")]) == 0
