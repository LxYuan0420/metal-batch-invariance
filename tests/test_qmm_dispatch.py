"""CPU checks for the pinned quantized matrix/vector threshold."""

from dataclasses import replace
from importlib import metadata

import pytest
from mbi.microbench import qmm_dispatch as dispatch

_STUDY_SHA = "36969c094354086e15d2a327a9c50feb20b9cf11"
_LOCKED_SHA = "cfc675e9e59cb6ee29a647cf8fe87ef844eff879"
_RUNTIME = dispatch.QmmRuntime("0.32.4", _STUDY_SHA, "release_tag", "applegpu_g14s", "Apple M2 Max")


@pytest.mark.parametrize(
    ("architecture", "limits"),
    [
        ("applegpu_g12g", (18, 12, 10)),
        ("applegpu_g13s", (14, 10, 7)),
        ("applegpu_g13g", (14, 10, 6)),
        ("applegpu_g14s", (14, 10, 6)),
        ("applegpu_g15p", (13, 15, 13)),
        ("applegpu_g16g", (13, 15, 13)),
        ("applegpu_g17g", (33, 25, 13)),
        ("applegpu_g13d", (32, 18, 12)),
        ("applegpu_g17d", (32, 18, 12)),
    ],
)
def test_dimension_bands(architecture: str, limits: tuple[int, int, int]) -> None:
    runtime = replace(_RUNTIME, architecture=architecture)
    small, medium, large = limits
    for width, expected in [(2048, small), (2049, medium), (4096, medium), (4097, large)]:
        assert dispatch.vector_limit(runtime, 64, width) == expected
        assert dispatch.vector_limit(runtime, width, 64) == expected


@pytest.mark.parametrize("architecture", [None, "Apple M2 Max", "applegpu_g14", "applegpu_g14s2"])
def test_unknown_architecture(architecture: str | None) -> None:
    assert dispatch.vector_limit(replace(_RUNTIME, architecture=architecture), 64, 64) is None


@pytest.mark.parametrize(
    ("frontend", "metal", "kind", "commit"),
    [
        (("0.32.4", None), ("0.32.4", None), "release_tag", _STUDY_SHA),
        (("0.32.5", None), ("0.32.5", None), "release_tag", _LOCKED_SHA),
        (("0.32.6", None), ("0.32.6", None), "unknown", None),
        (("0.32.4", None), ("0.32.5", None), "unknown", None),
        (("0.32.4", None), None, "unknown", None),
        (("0.32.4", '{"dir_info":{"editable":true}}'), ("0.32.4", None), "unknown", None),
        (("0.32.4", '{"archive_info":{}}'), None, "unknown", None),
        (("0.32.4", "{"), None, "unknown", None),
        (None, None, "unknown", None),
        (None, ("0.32.5", None), "unknown", None),
        (
            ("0.32.4.dev1", '{"vcs_info":{"vcs":"git","commit_id":"' + _STUDY_SHA + '"}}'),
            None,
            "build_commit",
            _STUDY_SHA,
        ),
        (
            ("0.32.5.dev1", '{"vcs_info":{"vcs":"git","commit_id":"' + _LOCKED_SHA + '"}}'),
            None,
            "build_commit",
            _LOCKED_SHA,
        ),
        (
            ("0.32.4", '{"vcs_info":{"vcs":"git","commit_id":"' + "f" * 40 + '"}}'),
            None,
            "build_commit",
            "f" * 40,
        ),
    ],
)
def test_runtime_provenance(
    frontend: tuple[str, str | None] | None,
    metal: tuple[str, str | None] | None,
    kind: str,
    commit: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Dist:
        def __init__(self, version: str, origin: str | None) -> None:
            self.version = version
            self.origin = origin

        def read_text(self, filename: str) -> str | None:
            return self.origin if filename == "direct_url.json" else "Wheel-Version: 1.0"

    def installed(name: str) -> Dist:
        package = {"mlx": frontend, "mlx-metal": metal}[name]
        if package is None:
            raise metadata.PackageNotFoundError(name)
        return Dist(*package)

    monkeypatch.setattr(metadata, "distribution", installed)
    runtime = dispatch.collect_runtime(
        {"architecture": "applegpu_g14s", "device_name": "Apple M2 Max"}
    )
    assert runtime == replace(
        _RUNTIME,
        mlx_version=frontend[0] if frontend else "unknown",
        source_kind=kind,
        source_sha=commit,
        mlx_metal_version=metal[0] if metal else None,
    )
    expected = 14 if commit in {_STUDY_SHA, _LOCKED_SHA} else None
    assert dispatch.vector_limit(runtime, 2048, 2048) == expected
    sparse = dispatch.collect_runtime({"device_name": 123})
    assert sparse.architecture is None and sparse.device_name is None
