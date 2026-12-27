"""Source-backed threshold for stock transposed, shared-weight QMM on Metal."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata

# These releases share mlx/backend/metal/quantized.cpp::get_qmv_batch_limit.
_RELEASE_SHAS = {
    "0.32.4": "36969c094354086e15d2a327a9c50feb20b9cf11",
    "0.32.5": "cfc675e9e59cb6ee29a647cf8fe87ef844eff879",
}
_APPLE_GPU = re.compile(r"applegpu_g([0-9]{2})([a-z])")
# The two upper bounds partition both the input and output feature dimensions.
_SMALL = 2048
_MEDIUM = 4096


@dataclass(frozen=True)
class QmmRuntime:
    """The release-tag SHA is a source reference. A build commit comes from install metadata."""

    mlx_version: str
    source_sha: str | None
    source_kind: str
    architecture: str | None
    device_name: str | None
    mlx_metal_version: str | None = None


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


def collect_runtime(info: Mapping[str, object]) -> QmmRuntime:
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
    return QmmRuntime(
        mlx.version if mlx else "unknown",
        source_sha,
        source_kind,
        architecture if isinstance(architecture, str) else None,
        device_name if isinstance(device_name, str) else None,
        metal.version if metal else None,
    )


def vector_limit(runtime: QmmRuntime, k: int, n: int) -> int | None:
    """Return the pinned get_qmv_batch_limit(K, N) for transposed, shared weights.

    The generic matrix branch tests M >= limit. MLX 0.32.5 tries specialized
    QMV MMA and NAX split-K paths before this test.
    """
    if runtime.source_sha not in _RELEASE_SHAS.values() or runtime.source_kind not in {
        "release_tag",
        "build_commit",
    }:
        return None
    if not (architecture := _APPLE_GPU.fullmatch(runtime.architecture or "")) or min(k, n) < 1:
        return None
    generation, suffix = int(architecture[1]), architecture[2]
    # Triples follow get_qmv_batch_limit, in increasing order of feature dimensions.
    if suffix == "d":
        limits = (32, 18, 12)
    elif generation >= 17:
        limits = (33, 25, 13)
    elif generation >= 15:
        limits = (13, 15, 13)
    elif generation >= 13:
        limits = (14, 10, 7 if generation == 13 and suffix == "s" else 6)
    else:
        limits = (18, 12, 10)
    dimension = max(k, n)
    if dimension <= _SMALL:
        return limits[0]
    if dimension <= _MEDIUM:
        return limits[1]
    return limits[2]
