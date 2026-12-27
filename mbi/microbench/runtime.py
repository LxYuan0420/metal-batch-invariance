"""Runtime provenance for MLX Metal dispatch annotations."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata

# Both dense and quantized dispatch annotations have been checked at these revisions.
_RELEASE_SHAS = {
    "0.32.4": "36969c094354086e15d2a327a9c50feb20b9cf11",
    "0.32.5": "cfc675e9e59cb6ee29a647cf8fe87ef844eff879",
}
_APPLE_GPU = re.compile(r"applegpu_g([0-9]{2})([a-z])")


@dataclass(frozen=True)
class MlxRuntime:
    """The release-tag SHA is a source reference. A build commit comes from install metadata."""

    mlx_version: str
    source_sha: str | None
    source_kind: str
    architecture: str | None
    device_name: str | None
    mlx_metal_version: str | None = None

    def pinned_architecture(self) -> tuple[int, str] | None:
        """Return the Metal architecture generation and suffix for a verified source revision."""
        if self.source_sha not in _RELEASE_SHAS.values() or self.source_kind not in {
            "release_tag",
            "build_commit",
        }:
            return None
        match = _APPLE_GPU.fullmatch(self.architecture or "")
        return (int(match[1]), match[2]) if match else None


def _distribution(name: str) -> metadata.Distribution | None:
    try:
        return metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None


def _source(dist: metadata.Distribution) -> tuple[str | None, str]:
    raw = dist.read_text("direct_url.json")
    if raw is None:
        if (release_sha := _RELEASE_SHAS.get(dist.version)) and dist.read_text("WHEEL"):
            return release_sha, "release_tag"
    else:
        try:
            origin = json.loads(raw)
        except json.JSONDecodeError:
            return None, "unknown"
        if isinstance(origin, dict) and "dir_info" not in origin:
            vcs = origin.get("vcs_info")
            if isinstance(vcs, dict) and vcs.get("vcs") == "git":
                commit = vcs.get("commit_id")
                if isinstance(commit, str) and re.fullmatch(r"[0-9a-fA-F]{40}", commit):
                    return commit.lower(), "build_commit"
    return None, "unknown"


def collect_runtime(info: Mapping[str, object]) -> MlxRuntime:
    """Read package provenance and the architecture reported by mx.device_info(mx.gpu)."""
    mlx = _distribution("mlx")
    metal = _distribution("mlx-metal")
    source_sha, source_kind = None, "unknown"
    if mlx is not None:
        source_sha, source_kind = _source(mlx)
        # Release wheels ship the dispatch implementation in the separate mlx-metal package.
        if metal is not None:
            backend_sha, backend_kind = _source(metal)
            if backend_sha == source_sha:
                source_kind = backend_kind
            else:
                source_sha, source_kind = None, "unknown"
        elif source_kind == "release_tag":
            source_sha, source_kind = None, "unknown"
    architecture = info.get("architecture")
    device_name = info.get("device_name")
    return MlxRuntime(
        mlx.version if mlx else "unknown",
        source_sha,
        source_kind,
        architecture if isinstance(architecture, str) else None,
        device_name if isinstance(device_name, str) else None,
        metal.version if metal else None,
    )
