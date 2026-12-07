import importlib.metadata
import json
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
from mbi import manifest
from mbi.types import Sampling


def test_manifest_records_a_fixed_timestamp_and_checksum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MBI_DENSE_IMPL", "locked")
    monkeypatch.setenv("VLLM_API_KEY", "test-credential")
    monkeypatch.setenv("UNRELATED", "no")
    monkeypatch.setattr(manifest, "apple_chip", lambda: None)
    record = manifest.collect_manifest(
        backend="fake",
        model=None,
        quantization=None,
        batch_sizes=(1, 32),
        slots="0",
        limit=4,
        sampling=Sampling(),
        prompt_count=4,
        prompts_sha256="abc",
        created_at="2026-01-01T00:00:00Z",
    )
    assert record.created_at == "2026-01-01T00:00:00Z"
    assert record.prompts_sha256 == "abc"
    assert record.batch_sizes == (1, 32)
    assert record.prompt_seed == manifest.PROMPT_SEED
    ours = record.package("metal-batch-invariance")
    assert ours is not None
    assert ours.version
    vllm = record.package("vllm")
    assert vllm is not None
    assert vllm.version is None
    assert record.package("missing") is None
    assert dict(record.env)["MBI_DENSE_IMPL"] == "locked"
    assert dict(record.env)["VLLM_API_KEY"] == "<redacted>"
    assert "UNRELATED" not in dict(record.env)
    assert record.chip is None
    with pytest.raises(ValueError):
        manifest.collect_manifest(
            backend="fake",
            model=None,
            quantization=None,
            batch_sizes=(),
            slots="0",
            limit=None,
            sampling=Sampling(),
            prompt_count=1,
            prompts_sha256="abc",
        )
    with pytest.raises(ValueError):
        manifest.collect_manifest(
            backend="fake",
            model=None,
            quantization=None,
            batch_sizes=(1,),
            slots="0",
            limit=None,
            sampling=Sampling(),
            prompt_count=1,
            prompts_sha256="",
        )


def test_commit_parser_and_chip(monkeypatch: pytest.MonkeyPatch) -> None:
    class Dist:
        def __init__(self, raw: str | None) -> None:
            self.raw = raw

        def read_text(self, name: str) -> str | None:
            assert name == "direct_url.json"
            return self.raw

    holder: dict[str, Dist] = {"dist": Dist(json.dumps({"vcs_info": {"commit_id": "abc123"}}))}

    def distribution(name: str) -> Dist:
        assert name == "mlx"
        return holder["dist"]

    monkeypatch.setattr(manifest.importlib.metadata, "distribution", distribution)
    assert manifest._commit("mlx") == "abc123"
    for raw in (None, "not-json", "[]", json.dumps({"vcs_info": []}), json.dumps({"vcs_info": {}})):
        holder["dist"] = Dist(raw)
        assert manifest._commit("mlx") is None

    def missing(name: str) -> Dist:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(manifest.importlib.metadata, "distribution", missing)
    assert manifest._commit("mlx") is None
    monkeypatch.setattr(manifest.importlib.metadata, "version", missing)
    assert manifest._version("anything") is None

    monkeypatch.setattr(manifest.sys, "platform", "darwin")

    def brand(*_args: object, **_kwargs: object) -> str:
        return "Apple M2\n"

    monkeypatch.setattr(manifest.subprocess, "check_output", brand)
    assert manifest.apple_chip() == "Apple M2"

    def blank(*_args: object, **_kwargs: object) -> str:
        return "  \n"

    monkeypatch.setattr(manifest.subprocess, "check_output", blank)
    assert manifest.apple_chip() is None

    def broken(*_args: object, **_kwargs: object) -> str:
        raise OSError("no sysctl")

    monkeypatch.setattr(manifest.subprocess, "check_output", broken)
    assert manifest.apple_chip() is None


def test_commit_of_editable_install_and_running_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "plugin with spaces"
    root.mkdir()
    git = ["git", "-C", str(root)]
    subprocess.run([*git, "init", "--quiet"], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "fixture",
        ],
        check=True,
    )
    expected = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    payload = {"url": root.as_uri(), "dir_info": {"editable": True}}

    class Dist:
        def read_text(self, name: str) -> str:
            assert name == "direct_url.json"
            return json.dumps(payload)

    monkeypatch.setattr(manifest.importlib.metadata, "distribution", lambda _name: Dist())
    assert manifest._commit("vllm-metal") == expected
    payload["url"] = tmp_path.as_uri()
    assert manifest._commit("vllm-metal") is None
    payload.clear()
    version = ModuleType("vllm._version")
    monkeypatch.setattr(version, "__commit_id__", "g62d4bc3c7", raising=False)
    monkeypatch.setitem(manifest.sys.modules, "vllm._version", version)
    assert manifest._commit("vllm") == "62d4bc3c7"
