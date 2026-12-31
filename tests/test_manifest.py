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
        version = "1.2.3"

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
    assert manifest._revision("mlx") == manifest.PackageRevision("1.2.3", "abc123")
    for raw in (None, "not-json", "[]", json.dumps({"vcs_info": []}), json.dumps({"vcs_info": {}})):
        holder["dist"] = Dist(raw)
        assert manifest._revision("mlx").commit is None

    def missing(name: str) -> Dist:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(manifest.importlib.metadata, "distribution", missing)
    assert manifest._revision("mlx") == manifest.PackageRevision(None, None)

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


def test_metal_source_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.delitem(manifest.sys.modules, "vllm_metal", raising=False)
    site = tmp_path / "site"
    archive = tmp_path / "export"
    for tree in (site, root, archive):
        package = tree / "vllm_metal"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("raise AssertionError('engine imported')")
    metadata = site / "vllm_metal-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: vllm-metal\nVersion: 1.0\n")
    (metadata / "WHEEL").write_text("Wheel-Version: 1.0\n")
    monkeypatch.syspath_prepend(str(site))
    assert manifest._revision("vllm-metal") == manifest.PackageRevision("1.0", None)
    monkeypatch.syspath_prepend(str(root))
    assert manifest._revision("vllm-metal") == manifest.PackageRevision(None, expected)

    payload = {"url": root.as_uri(), "dir_info": {"editable": True}}
    (metadata / "direct_url.json").write_text(json.dumps(payload))
    assert manifest._revision("vllm-metal") == manifest.PackageRevision("1.0", expected)
    egg = root / "vllm_metal.egg-info"
    egg.mkdir()
    (egg / "PKG-INFO").write_text("Name: vllm-metal\nVersion: 0.9\n")
    assert manifest._revision("vllm-metal") == manifest.PackageRevision(None, expected)
    monkeypatch.syspath_prepend(str(archive))
    with pytest.warns(UserWarning, match="active vllm-metal source"):
        assert manifest.installed_packages()["vllm-metal"] == manifest.PackageRevision(None, None)
    egg.rename(archive / egg.name)
    assert importlib.metadata.version("vllm-metal") == "0.9"
    with pytest.warns(UserWarning, match="active vllm-metal source"):
        assert manifest._revision("vllm-metal") == manifest.PackageRevision(None, None)
    subprocess.run(["git", "-C", str(archive), "init", "--quiet"], check=True)
    with pytest.warns(UserWarning, match="active vllm-metal source"):
        assert manifest._revision("vllm-metal") == manifest.PackageRevision(None, None)
    assert "vllm_metal" not in manifest.sys.modules


def test_loaded_vllm_wheel_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    version = ModuleType("vllm._version")
    monkeypatch.setattr(version, "__commit_id__", "g62d4bc3c7", raising=False)
    monkeypatch.setitem(manifest.sys.modules, "vllm._version", version)
    assert manifest._wheel_commit("vllm") == "62d4bc3c7"
