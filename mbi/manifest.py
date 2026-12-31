"""Everything required to replay a run, except wall-clock latency."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

from mbi import __version__, invariant
from mbi.prompts import PROMPT_SEED
from mbi.types import Sampling

_PACKAGES = ("metal-batch-invariance", "numpy", "mlx", "mlx-lm", "vllm", "vllm-metal")
_COMMIT_PACKAGES = ("vllm", "vllm-metal", "mlx", "mlx-lm")
_ENV_PREFIXES = ("VLLM_", "MLX_", "MBI_")
PARTIAL_KL_UNAVAILABLE = "partial_kl=unavailable"
SCHEMA_MAJOR = 1
SCHEMA_MINOR = 6
SCHEMA_VERSION = f"{SCHEMA_MAJOR}.{SCHEMA_MINOR}"


def parse_schema_version(value: object) -> tuple[int, int]:
    """Parse a manifest schema version into ``(major, minor)``.

    Accepts legacy positive integer ``N`` as ``(N, 0)`` and ``"MAJOR.MINOR"``
    strings with non-negative integer components and ``major >= 1``.
    """
    if isinstance(value, bool):
        raise ValueError(f"invalid schema_version {value!r}")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"invalid schema_version {value!r}")
        return (value, 0)
    if isinstance(value, str):
        parts = value.split(".")
        if len(parts) == 2 and all(part.isascii() and part.isdigit() for part in parts):
            major, minor = int(parts[0]), int(parts[1])
            if major >= 1:
                return (major, minor)
    raise ValueError(f"invalid schema_version {value!r}")


@dataclass(frozen=True)
class PackageRevision:
    version: str | None
    commit: str | None

    def label(self) -> str | None:
        """Display a recorded version, commit or both without inferring missing metadata."""
        if self.commit is None:
            return self.version
        return f"{self.version or ''}@{self.commit}"


@dataclass(frozen=True)
class EngineManifest:
    """Resolved vLLM settings and observations for the recorded target rows."""

    model: str
    dtype: str
    max_model_len: int
    max_num_seqs: int
    max_num_active_seqs: int
    max_num_batched_tokens: int
    max_num_scheduled_tokens: int
    logprobs_mode: str
    enable_chunked_prefill: bool
    enable_prefix_caching: bool
    notes: tuple[str, ...]


@dataclass(frozen=True)
class HttpManifest:
    """Client endpoint and server identifiers observed in completion responses."""

    base_url: str
    mode: str
    servers: tuple[str, ...] = ()
    fingerprints: tuple[str, ...] = ()


@dataclass(frozen=True)
class FakeManifest:
    """Synthetic divergence settings needed to replay a fake-backend run."""

    diverge_at: int | None = None
    diverge_from_batch: int = 2
    slot_flip: int | None = None


@dataclass(frozen=True)
class InvariantManifest:
    """Effective mode and operation bindings installed at measurement time."""

    enabled: bool = False
    swapped_ops: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunManifest:
    schema_version: str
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
    engine: EngineManifest | None = None
    notes: tuple[str, ...] = ()
    fake: FakeManifest | None = None
    repeat_control: int = 0
    invariant: InvariantManifest = InvariantManifest()
    http: HttpManifest | None = None
    target_id: str | None = None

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
    engine: EngineManifest | None = None,
    fake: FakeManifest | None = None,
    repeat_control: int = 0,
    target_id: str | None = None,
) -> RunManifest:
    if not batch_sizes or any(size < 1 for size in batch_sizes):
        raise ValueError("batch sizes must be positive")
    if not prompts_sha256:
        raise ValueError("prompts checksum is empty")
    stamp = _timestamp(created_at)
    return RunManifest(
        schema_version=SCHEMA_VERSION,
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
        packages=tuple(sorted(installed_packages().items())),
        env=tuple(sorted(relevant_env().items())),
        engine=engine,
        notes=(PARTIAL_KL_UNAVAILABLE,) if backend == "mlx-lm" else (),
        fake=fake,
        repeat_control=repeat_control,
        invariant=InvariantManifest(*invariant.snapshot()),
        target_id=target_id,
    )


def _timestamp(created_at: str | None) -> str:
    if created_at is not None:
        return created_at
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def relevant_env() -> dict[str, str]:
    return {
        key: "<redacted>" if key == "VLLM_API_KEY" else value
        for key, value in sorted(os.environ.items())
        if key.startswith(_ENV_PREFIXES)
    }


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


def installed_packages() -> dict[str, PackageRevision]:
    """Return the tracked revisions without importing the engines."""
    return {name: _revision(name) for name in _PACKAGES}


def _revision(name: str) -> PackageRevision:
    try:
        dist = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        dist = None
    version = dist.version if dist else None
    if name not in _COMMIT_PACKAGES:
        return PackageRevision(version, None)
    source = _direct_url(dist) if dist else {}
    editable = _editable_root(source)
    if name == "vllm-metal":
        override = _metal_override(dist, editable)
        if override is not None:
            return override
    vcs = source.get("vcs_info")
    if isinstance(vcs, dict) and isinstance(commit := vcs.get("commit_id"), str) and commit:
        return PackageRevision(version, commit)
    commit = _checkout_commit(editable) if editable else _wheel_commit(name)
    return PackageRevision(version, commit)


def _metal_override(
    dist: importlib.metadata.Distribution | None, editable: Path | None
) -> PackageRevision | None:
    """Check for a source override without loading the engine or its native extension."""
    spec = importlib.util.find_spec("vllm_metal")
    if spec is None or not spec.origin:
        return None
    active = Path(spec.origin).resolve().parent.parent
    if editable is not None and active == editable.resolve():
        return None
    # A checkout on PYTHONPATH can contain stale egg-info from an earlier build.
    if commit := _checkout_commit(active):
        return PackageRevision(None, commit)
    if (
        dist is not None
        and active == Path(str(dist.locate_file(""))).resolve()
        and dist.read_text("WHEEL")
    ):
        return None
    warnings.warn(
        "Cannot identify the active vllm-metal source. Use a Git checkout "
        "or a matching installation to record its revision.",
        stacklevel=3,
    )
    return PackageRevision(None, None)


def _direct_url(dist: importlib.metadata.Distribution) -> dict[str, object]:
    raw = dist.read_text("direct_url.json")
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _editable_root(source: dict[str, object]) -> Path | None:
    directory = source.get("dir_info")
    url = source.get("url")
    if not isinstance(directory, dict) or directory.get("editable") is not True:
        return None
    if not isinstance(url, str):
        return None
    location = urlsplit(url)
    if location.scheme != "file" or location.netloc not in ("", "localhost"):
        return None
    root = Path(unquote(location.path))
    return root if root.is_absolute() else None


def _checkout_commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _wheel_commit(name: str) -> str | None:
    # vLLM loads its generated build metadata on import. Reading the loaded module
    # keeps manifest collection on other backends free of engine imports.
    if name == "vllm":
        revision = getattr(sys.modules.get("vllm._version"), "__commit_id__", None)
        if isinstance(revision, str) and revision:
            return revision.removeprefix("g")
    return None
