"""Replay a measured run from its manifest and report package version drift."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path

from mbi import invariant
from mbi.backends.base import Backend, ReportsInvariant
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.open import open_backend
from mbi.backends.vllm_metal import DEFAULT_MAX_NUM_SEQS, VllmLimits, worker_operators
from mbi.invariant.ops import MLX_ABLATIONS, validate_ops
from mbi.manifest import InvariantManifest, PackageRevision, RunManifest, installed_packages
from mbi.prompts import file_sha256, repo_prompts_path
from mbi.runner import run_to_path
from mbi.store import read_run, same_path
from mbi.types import Generation

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class VersionDriftWarning(UserWarning):
    """Warning emitted when installed packages differ from a replayed manifest."""


@dataclass(frozen=True)
class PackageDrift:
    """Difference between a package revision recorded in a manifest and installed now."""

    name: str
    recorded: PackageRevision
    installed: PackageRevision

    def summary(self) -> str:
        """Render one human-readable drift entry."""
        return (
            f"{self.name}: recorded {_format_revision(self.recorded)} -> "
            f"installed {_format_revision(self.installed)}"
        )


@dataclass(frozen=True)
class ReplayResult:
    """Manifest, generated rows, and package drift collected during a replay."""

    manifest: RunManifest
    records: tuple[Generation, ...]
    drifts: tuple[PackageDrift, ...]


def detect_version_drift(
    manifest: RunManifest,
    installed: Mapping[str, PackageRevision] | None = None,
) -> tuple[PackageDrift, ...]:
    """Return each package whose installed version or commit differs from the manifest."""
    recorded_map = dict(manifest.packages)
    current_map = installed_packages() if installed is None else dict(installed)
    missing = PackageRevision(version=None, commit=None)
    drifts: list[PackageDrift] = []
    for name in sorted(set(recorded_map) | set(current_map)):
        recorded = recorded_map.get(name, missing)
        current = current_map.get(name, missing)
        if recorded != current:
            drifts.append(PackageDrift(name=name, recorded=recorded, installed=current))
    return tuple(drifts)


def format_drift_warning(drifts: Sequence[PackageDrift]) -> str:
    """Format a warning string listing every drifted package."""
    details = "; ".join(drift.summary() for drift in drifts)
    return f"package version drift detected: {details}"


def _warn_drift(message: str) -> None:
    warnings.warn(message, VersionDriftWarning, stacklevel=3)


def replay_run(
    run_path: Path,
    *,
    out: Path,
    prompts_path: Path | None = None,
    base_url: str | None = None,
    created_at: str | None = None,
    installed: Mapping[str, PackageRevision] | None = None,
    report_drift: Callable[[str], None] = _warn_drift,
) -> ReplayResult:
    """Rebuild and re-execute a sweep from a saved run manifest."""
    if same_path(run_path, out):
        raise ValueError("replay output path must differ from the source run path")
    source_manifest, source_records = read_run(run_path)
    prompts = _resolve_prompts_path(run_path, source_manifest.prompts_sha256, prompts_path)
    if same_path(prompts, out):
        raise ValueError("replay output path must differ from the prompt corpus")
    drifts = detect_version_drift(source_manifest, installed)
    if drifts:
        report_drift(format_drift_warning(drifts))
    # Only a uniform sweep bucket has a length shared by the verified corpus.
    lengths = {row.prompt_tokens for row in source_records}
    expected = source_manifest.invariant
    local_ops = validate_ops(
        tuple(op for op in MLX_ABLATIONS if f"mlx_lm.{op}" in expected.swapped_ops),
        backend="mlx-lm",
    )
    with (
        invariant.use_invariant() if expected.enabled and not local_ops else nullcontext(),
        closing(_open_from_manifest(source_manifest, base_url=base_url)) as backend,
        backend.use_ops(local_ops)
        if local_ops and isinstance(backend, MlxLmBackend)
        else nullcontext(),
    ):
        actual = (
            backend.invariant_manifest()
            if isinstance(backend, ReportsInvariant)
            else InvariantManifest(*invariant.snapshot())
        )
        if actual != expected:
            raise ValueError(f"invariant mode mismatch: recorded {expected}, available {actual}")
        new_manifest, records = run_to_path(
            backend,
            prompts_path=prompts,
            out=out,
            model=source_manifest.model,
            quantization=source_manifest.quantization,
            batch_sizes=source_manifest.batch_sizes,
            slot_spec=source_manifest.slots,
            sampling=source_manifest.sampling,
            limit=source_manifest.limit,
            created_at=created_at,
            repeat_control=source_manifest.repeat_control,
            bucket_length=next(iter(lengths)) if len(lengths) == 1 else None,
        )
    if (
        source_manifest.backend == "fake"
        and source_manifest.fake is None
        and [r.completion.token_ids for r in records]
        != [r.completion.token_ids for r in source_records]
    ):
        warnings.warn(
            "The legacy manifest omitted fake divergence settings. Replaying with defaults "
            "produced different token IDs from the source run.",
            UserWarning,
            stacklevel=2,
        )
    return ReplayResult(manifest=new_manifest, records=records, drifts=drifts)


def _resolve_prompts_path(
    run_path: Path,
    expected_sha: str,
    explicit: Path | None,
) -> Path:
    if explicit is not None:
        return _verify_prompts(explicit, expected_sha)
    if _SHA256_RE.fullmatch(expected_sha):
        prompts_dir = (run_path.parent / "prompts").resolve()
        raw_candidate = run_path.parent / "prompts" / f"{expected_sha}.jsonl"
        if raw_candidate.exists() or raw_candidate.is_symlink():
            candidate = raw_candidate.resolve()
            if candidate.parent != prompts_dir or not candidate.is_file():
                raise ValueError(f"adjacent prompt file resolves outside {prompts_dir}")
            return _verify_prompts(candidate, expected_sha)
    return _verify_prompts(repo_prompts_path(), expected_sha)


def _verify_prompts(path: Path, expected_sha: str) -> Path:
    actual_sha = file_sha256(path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"prompts checksum mismatch: manifest recorded {expected_sha}, {path} has {actual_sha}"
        )
    return path


def _open_from_manifest(manifest: RunManifest, *, base_url: str | None = None) -> Backend:
    if manifest.http is not None:
        if base_url is None:
            raise ValueError(
                "HTTP replay requires --base-url to select the destination for the prompts"
            )
        return open_backend(
            "http",
            model=manifest.model,
            diverge_at=None,
            base_url=base_url,
            http_mode=manifest.http.mode,
        )
    if base_url is not None:
        raise ValueError("--base-url is available only for HTTP replay")
    if manifest.backend == "fake":
        if manifest.fake is not None:
            return open_backend(
                "fake",
                model=manifest.model,
                diverge_at=manifest.fake.diverge_at,
                diverge_from_batch=manifest.fake.diverge_from_batch,
                slot_flip=manifest.fake.slot_flip,
            )
        return open_backend("fake", model=manifest.model, diverge_at=None)
    if manifest.backend == "vllm-metal":
        largest = max(manifest.batch_sizes)
        capacity = (
            manifest.engine.max_num_seqs
            if manifest.engine is not None
            else max(DEFAULT_MAX_NUM_SEQS, largest)
        )
        return open_backend(
            manifest.backend,
            model=manifest.model,
            diverge_at=None,
            max_num_seqs=capacity,
            vllm_limits=VllmLimits.from_env(dict(manifest.env)),
            legacy_qmm="vllm_metal.qmm" in manifest.invariant.swapped_ops,
            worker_ops=worker_operators(manifest.invariant.swapped_ops),
        )
    return open_backend(manifest.backend, model=manifest.model, diverge_at=None)


def _format_revision(revision: PackageRevision) -> str:
    if revision.version is None and revision.commit is None:
        return "not installed"
    if revision.commit is None:
        return str(revision.version)
    if revision.version is None:
        return f"@{revision.commit}"
    return f"{revision.version}@{revision.commit}"
