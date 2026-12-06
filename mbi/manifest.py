"""Everything required to replay a run, except wall-clock latency."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime

from mbi import __version__
from mbi.prompts import PROMPT_SEED
from mbi.types import Sampling

_PACKAGES = ("metal-batch-invariance", "numpy", "mlx", "mlx-lm", "vllm", "vllm-metal")
_COMMIT_PACKAGES = ("vllm", "vllm-metal", "mlx", "mlx-lm")
_ENV_PREFIXES = ("VLLM_", "MLX_", "MBI_")


@dataclass(frozen=True)
class PackageRevision:
    version: str | None
    commit: str | None


@dataclass(frozen=True)
class RunManifest:
    schema_version: int
    created_at: str
    mbi_version: str
    backend: str
    model: str | None
    quantization: str | None
    batch_sizes: tuple[int, ...]
    slots: str
    limit: int | None
    sampling: Sampling
    prompt_seed: int
    prompt_count: int
    prompts_sha256: str
    python: str
    platform: str
    system: str
    machine: str
    chip: str | None
    packages: tuple[tuple[str, PackageRevision], ...]
    env: tuple[tuple[str, str], ...]

    def package(self, name: str) -> PackageRevision | None:
        for key, revision in self.packages:
            if key == name:
                return revision
        return None


def collect_manifest(
    *,
    backend: str,
    model: str | None,
    quantization: str | None,
    batch_sizes: tuple[int, ...],
    slots: str,
    limit: int | None,
    sampling: Sampling,
    prompt_count: int,
    prompts_sha256: str,
    created_at: str | None = None,
) -> RunManifest:
    if not batch_sizes or any(size < 1 for size in batch_sizes):
        raise ValueError("batch sizes must be positive")
    if not prompts_sha256:
        raise ValueError("prompts checksum is empty")
    stamp = _timestamp(created_at)
    return RunManifest(
        schema_version=1,
        created_at=stamp,
        mbi_version=__version__,
        backend=backend,
        model=model,
        quantization=quantization,
        batch_sizes=batch_sizes,
        slots=slots,
        limit=limit,
        sampling=sampling,
        prompt_seed=PROMPT_SEED,
        prompt_count=prompt_count,
        prompts_sha256=prompts_sha256,
        python=platform.python_version(),
        platform=platform.platform(),
        system=platform.system(),
        machine=platform.machine(),
        chip=apple_chip(),
        packages=tuple(sorted(_packages().items())),
        env=tuple(sorted(relevant_env().items())),
    )


def _timestamp(created_at: str | None) -> str:
    if created_at is not None:
        return created_at
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def relevant_env() -> dict[str, str]:
    return {key: os.environ[key] for key in sorted(os.environ) if key.startswith(_ENV_PREFIXES)}


def apple_chip() -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    brand = out.strip()
    return brand or None


def _packages() -> dict[str, PackageRevision]:
    found: dict[str, PackageRevision] = {}
    for name in _PACKAGES:
        commit = _commit(name) if name in _COMMIT_PACKAGES else None
        found[name] = PackageRevision(version=_version(name), commit=commit)
    return found


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _commit(name: str) -> str | None:
    try:
        dist = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    vcs = payload.get("vcs_info")
    if not isinstance(vcs, dict):
        return None
    commit = vcs.get("commit_id")
    if isinstance(commit, str) and commit:
        return commit
    return None
