import json
from dataclasses import replace
from pathlib import Path

import pytest
from mbi import replay
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.manifest import (
    SCHEMA_VERSION,
    EngineManifest,
    PackageRevision,
    collect_manifest,
)
from mbi.prompts import build_prompts, dumps_prompts
from mbi.replay import detect_version_drift, format_drift_warning, replay_run
from mbi.store import read_run, write_run
from mbi.types import Completion, Sampling

FIXTURES = Path(__file__).parent / "fixtures"
V1_0 = FIXTURES / "fake-v1-0.jsonl"
V1_1 = FIXTURES / "fake-v1-1.jsonl"


def _token_map(records: tuple) -> dict[tuple[str, int, int], tuple[int, ...]]:
    return {
        (record.prompt_id, record.batch_size, record.slot): record.completion.token_ids
        for record in records
    }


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


def test_replay_warns_on_version_drift_and_cli_reports_each_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_api = tmp_path / "api.jsonl"
    with pytest.warns(UserWarning, match=r"numpy: recorded 1\.26\.0 -> installed"):
        result = replay_run(V1_0, out=out_api)
    assert any(drift.name == "numpy" for drift in result.drifts)

    out_cli = tmp_path / "cli.jsonl"
    code = main(["replay", str(V1_0), "--out", str(out_cli)])
    assert code == 0
    captured = capsys.readouterr()
    assert "warning: package version drift detected:" in captured.err
    assert "numpy: recorded 1.26.0 -> installed" in captured.err
    assert "replayed 6 generations" in captured.out
    _orig_manifest, orig_records = read_run(V1_0)
    _new_manifest, new_records = read_run(out_cli)
    assert _token_map(new_records) == _token_map(orig_records)

    # Replaying a just-written run has no package drift and stays quiet on stderr.
    out_clean = tmp_path / "clean.jsonl"
    assert main(["replay", str(out_cli), "--out", str(out_clean)]) == 0
    clean_captured = capsys.readouterr()
    assert clean_captured.err == ""
    assert "replayed 6 generations" in clean_captured.out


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
        prompts_sha256="placeholder",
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
    from mbi.prompts import file_sha256

    source_manifest = replace(base_manifest, prompts_sha256=file_sha256(prompts))
    write_run(source_out, source_manifest, ())

    opened: list[dict[str, object]] = []
    closed: list[bool] = []

    class StubBackend:
        name = "vllm-metal"

        def generate(self, batch: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            return FakeBackend().generate(batch, sampling=sampling)

        def close(self) -> None:
            closed.append(True)

    def fake_open(
        name: str, *, model: str | None, diverge_at: int | None, max_num_seqs: int | None = None
    ) -> StubBackend:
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
        installed=dict(source_manifest.packages),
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
    write_run(source_no_engine, replace(source_manifest, engine=None), ())
    opened.clear()
    closed.clear()
    replay_run(
        source_no_engine,
        out=tmp_path / "replayed-no-engine.jsonl",
        prompts_path=prompts,
        installed=dict(source_manifest.packages),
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
