"""JSONL at the edge. Callers pass and receive dataclasses."""

from __future__ import annotations

import gzip
import json
import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, TypeVar, cast

from mbi.batch import validate_batch_sizes, validate_limit
from mbi.manifest import (
    PARTIAL_KL_UNAVAILABLE,
    SCHEMA_MAJOR,
    SCHEMA_MINOR,
    SCHEMA_VERSION,
    EngineManifest,
    FakeManifest,
    HttpManifest,
    InvariantManifest,
    PackageRevision,
    RunManifest,
    parse_schema_version,
)
from mbi.types import Completion, Generation, HttpCompletion, RepeatControl, Sampling, TokenLogprob

_Scalar = TypeVar("_Scalar", str, int, bool)
_MAX_RUN_BYTES = 16 * 1024 * 1024  # The 100-prompt top-five archives expand to about 3.5 MB.


def same_path(left: Path, right: Path) -> bool:
    """Compare destinations, including existing hard links and symlinks."""
    return left.resolve() == right.resolve() or (
        left.exists() and right.exists() and left.samefile(right)
    )


def _check_evidence(manifest: RunManifest, records: Sequence[Generation]) -> None:
    http = manifest.http
    required_basis = {"token-ids": "token_ids", "text": "text"}.get(http.mode) if http else None
    if (manifest.backend == "http") != (manifest.http is not None):
        raise ValueError("HTTP backend and manifest settings disagree")
    for row in records:
        if manifest.target_id is not None and row.prompt_id != manifest.target_id:
            raise ValueError("generation prompt ID differs from the manifest target_id")
        if isinstance(row.completion, HttpCompletion) != (manifest.http is not None):
            raise ValueError("HTTP output evidence and the run manifest disagree")
        if required_basis is not None and row.completion.comparison_basis != required_basis:
            raise ValueError("HTTP output evidence does not match the requested mode")


def write_run(path: Path, manifest: RunManifest, records: Sequence[Generation]) -> None:
    _check_evidence(manifest, records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp_path = Path(tmp) / "run.jsonl"
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(_manifest_json(manifest), separators=(",", ":"), allow_nan=False)
            )
            handle.write("\n")
            for record in records:
                handle.write(
                    json.dumps(_generation_json(record), separators=(",", ":"), allow_nan=False)
                )
                handle.write("\n")
        temp_path.replace(path)


def read_run(path: Path) -> tuple[RunManifest, tuple[Generation, ...]]:
    """Detect gzip by its header. Older writers emit plain JSONL for every suffix."""
    with path.open("rb") as stream:
        if stream.peek(2).startswith(b"\x1f\x8b"):
            return read_gzip_run(stream, path)
        return _parse_run(stream.read().decode("utf-8"), path)


def read_gzip_run(
    stream: BinaryIO, path: Path | str = "run archive"
) -> tuple[RunManifest, tuple[Generation, ...]]:
    """Bound the combined size of all gzip members and verify them before parsing."""
    try:
        with gzip.GzipFile(fileobj=stream, mode="rb") as archive:
            payload = archive.read(_MAX_RUN_BYTES + 1)
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f"{path}: cannot decompress corrupt or truncated gzip run") from exc
    if len(payload) > _MAX_RUN_BYTES:
        raise ValueError(f"{path}: gzip run exceeds 16 MiB uncompressed")
    return _parse_run(payload.decode("utf-8"), path)


def _parse_run(text: str, path: Path | str) -> tuple[RunManifest, tuple[Generation, ...]]:
    manifest: RunManifest | None = None
    records: list[Generation] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ValueError(f"{path}:{line_no} is not an object")
        kind = raw.get("record_type")
        if kind == "manifest":
            if manifest is not None:
                raise ValueError(f"{path}:{line_no} repeats the manifest")
            manifest = parse_manifest(raw)
        elif kind == "generation":
            records.append(_generation_from(raw))
        else:
            raise ValueError(f"{path}:{line_no} has record_type {kind!r}")
    if manifest is None:
        raise ValueError(f"{path} has no manifest")
    _check_evidence(manifest, records)
    if any(
        (row.repeat_control.trials if row.repeat_control else 0) != manifest.repeat_control
        for row in records
    ):
        raise ValueError("generation repeat trials differ from the manifest repeat_control")
    return manifest, tuple(records)


def _manifest_json(manifest: RunManifest) -> dict[str, object]:
    return {
        "record_type": "manifest",
        "schema_version": manifest.schema_version,
        "created_at": manifest.created_at,
        "mbi_version": manifest.mbi_version,
        "backend": manifest.backend,
        "model": manifest.model,
        "quantization": manifest.quantization,
        "batch_sizes": list(manifest.batch_sizes),
        "slots": manifest.slots,
        "limit": manifest.limit,
        **({"target_id": manifest.target_id} if manifest.target_id is not None else {}),
        "repeat_control": manifest.repeat_control,
        "invariant": asdict(manifest.invariant),
        "sampling": {
            "temperature": manifest.sampling.temperature,
            "max_tokens": manifest.sampling.max_tokens,
            "top_logprobs": manifest.sampling.top_logprobs,
            "seed": manifest.sampling.seed,
        },
        "prompt_seed": manifest.prompt_seed,
        "prompt_count": manifest.prompt_count,
        "prompts_sha256": manifest.prompts_sha256,
        "python": manifest.python,
        "platform": manifest.platform,
        "system": manifest.system,
        "machine": manifest.machine,
        "chip": manifest.chip,
        "packages": {
            name: {"version": revision.version, "commit": revision.commit}
            for name, revision in manifest.packages
        },
        "env": dict(manifest.env),
        "notes": list(manifest.notes),
        **({"engine": asdict(manifest.engine)} if manifest.engine is not None else {}),
        **({"fake": asdict(manifest.fake)} if manifest.fake is not None else {}),
        **({"http": asdict(manifest.http)} if manifest.http is not None else {}),
    }


def _generation_json(record: Generation) -> dict[str, object]:
    completion = record.completion
    http: dict[str, object] = {}
    if isinstance(completion, HttpCompletion):
        http["comparison_basis"] = completion.comparison_basis
        if completion.token_pieces is not None:
            http["token_pieces"] = completion.token_pieces
        if completion.top_piece_logprobs:
            http["top_piece_logprobs"] = [dict(step) for step in completion.top_piece_logprobs]
    return {
        "record_type": "generation",
        "prompt_id": record.prompt_id,
        "prompt_index": record.prompt_index,
        "slot": record.slot,
        "batch_size": record.batch_size,
        "token_ids": list(completion.token_ids)
        if completion.comparison_basis == "token_ids"
        else None,
        **http,
        "chosen_logprobs": list(record.completion.chosen_logprobs),
        "top_logprobs": [
            [{"token_id": item.token_id, "logprob": item.logprob} for item in step]
            for step in record.completion.top_logprobs
        ],
        "text": record.completion.text,
        "latency_s": record.latency_s,
        "output_tokens": record.output_tokens,
        "prompt_tokens": record.prompt_tokens,
        **({"repeat_control": asdict(record.repeat_control)} if record.repeat_control else {}),
    }


def parse_manifest(raw: Mapping[str, object]) -> RunManifest:
    """Decode the versioned header shared by runs and exported token scores."""
    schema_version = _validated_schema_version(_required(raw, "schema_version"))
    sampling_raw = _required(raw, "sampling")
    if not isinstance(sampling_raw, dict):
        raise ValueError("manifest sampling is not an object")
    packages_raw = _required(raw, "packages")
    if not isinstance(packages_raw, dict):
        raise ValueError("manifest packages is not an object")
    env_raw = _required(raw, "env")
    if not isinstance(env_raw, dict):
        raise ValueError("manifest env is not an object")
    packages: list[tuple[str, PackageRevision]] = []
    for name, revision in packages_raw.items():
        if not isinstance(revision, dict):
            raise ValueError(f"package {name} is not an object")
        version = revision.get("version")
        commit = revision.get("commit")
        packages.append(
            (
                str(name),
                PackageRevision(
                    None if version is None else str(version),
                    None if commit is None else str(commit),
                ),
            )
        )
    env = tuple((str(key), str(value)) for key, value in env_raw.items())
    slots = _required(raw, "slots")
    if not isinstance(slots, str):
        raise ValueError("slots must be a string")
    limit = validate_limit(_required(raw, "limit"))
    prompt_count = _as_int(_required(raw, "prompt_count"), "prompt_count")
    target_id = raw.get("target_id")
    if target_id is not None:
        if parse_schema_version(schema_version) < (1, 6):
            raise ValueError("target_id requires schema 1.6 or later")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("target_id must be a nonempty string")
        if limit is not None or prompt_count != 1:
            raise ValueError("target_id requires a null limit and prompt_count of 1")
    # Early mlx-lm manifests predate capability notes but also returned chosen logprobs only.
    notes = raw.get("notes", [PARTIAL_KL_UNAVAILABLE] if raw["backend"] == "mlx-lm" else [])
    if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
        raise ValueError("manifest notes must be a list of strings")
    return RunManifest(
        schema_version=schema_version,
        created_at=str(raw["created_at"]),
        mbi_version=str(raw["mbi_version"]),
        backend=str(raw["backend"]),
        model=None if raw["model"] is None else str(raw["model"]),
        quantization=None if raw["quantization"] is None else str(raw["quantization"]),
        batch_sizes=validate_batch_sizes(_as_list(raw, "batch_sizes")),
        slots=slots,
        limit=limit,
        target_id=target_id,
        sampling=Sampling(
            temperature=_as_float(sampling_raw["temperature"], "temperature"),
            max_tokens=_as_int(sampling_raw["max_tokens"], "max_tokens"),
            top_logprobs=_as_int(sampling_raw["top_logprobs"], "top_logprobs"),
            seed=_as_int(sampling_raw["seed"], "seed"),
        ),
        prompt_seed=_as_int(_required(raw, "prompt_seed"), "prompt_seed"),
        prompt_count=prompt_count,
        prompts_sha256=str(raw["prompts_sha256"]),
        python=str(raw["python"]),
        platform=str(raw["platform"]),
        system=str(raw["system"]),
        machine=str(raw["machine"]),
        chip=None if raw["chip"] is None else str(raw["chip"]),
        packages=tuple(packages),
        env=env,
        engine=_engine_from(raw.get("engine")),
        notes=tuple(notes),
        fake=_fake_from(raw.get("fake")),
        http=_http_from(raw, schema_version),
        repeat_control=_repeat_count(raw.get("repeat_control", 0)),
        invariant=(
            _invariant_from(_required(raw, "invariant"))
            if parse_schema_version(schema_version) >= (1, 3)
            else InvariantManifest()
        ),
    )


def _http_from(manifest: Mapping[str, object], version: str) -> HttpManifest | None:
    raw = manifest.get("http")
    if manifest.get("backend") != "http":
        if raw is not None:
            raise ValueError("unexpected HTTP settings for a non-HTTP backend")
        return None
    if parse_schema_version(version) < (1, 4) or not isinstance(raw, dict):
        raise ValueError("HTTP runs require schema 1.4 and an HTTP manifest")
    base_url = _required(raw, "base_url")
    mode = _required(raw, "mode")
    if (
        not isinstance(base_url, str)
        or not isinstance(mode, str)
        or mode not in ("standard", "token-ids", "text")
    ):
        raise ValueError("invalid HTTP base URL or response mode")
    return HttpManifest(base_url, mode, _strings(raw, "servers"), _strings(raw, "fingerprints"))


def _strings(raw: Mapping[str, object], key: str) -> tuple[str, ...]:
    values = _as_list(raw, key)
    if not all(isinstance(value, str) for value in values):
        raise ValueError(f"{key} must contain strings")
    return tuple(cast(str, value) for value in values)


def _invariant_from(raw: object) -> InvariantManifest:
    if not isinstance(raw, dict):
        raise ValueError("manifest invariant must be an object")
    enabled = raw.get("enabled")
    if type(enabled) is not bool:
        raise ValueError("manifest invariant.enabled must be a boolean")
    names = _as_list(raw, "swapped_ops")
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError("manifest invariant.swapped_ops must contain operation names")
    ops = tuple(cast(str, name) for name in names)
    if len(set(ops)) != len(ops) or (ops and not enabled):
        raise ValueError("manifest invariant.swapped_ops conflicts with registry state")
    return InvariantManifest(enabled, tuple(sorted(ops)))


def _validated_schema_version(raw: object) -> str:
    major, minor = parse_schema_version(raw)
    if major != SCHEMA_MAJOR:
        raise ValueError(
            f"unsupported manifest schema_version {raw!r}: "
            f"major version {major} is not supported (expected {SCHEMA_MAJOR}.x)"
        )
    if minor > SCHEMA_MINOR:
        raise ValueError(
            f"unsupported manifest schema_version {raw!r}: "
            f"minor version {minor} is newer than supported {SCHEMA_VERSION}"
        )
    return f"{major}.{minor}"


def _engine_from(raw: object) -> EngineManifest | None:
    if raw is None:
        return None  # Older run files and backends without an engine.
    if not isinstance(raw, dict):
        raise ValueError("manifest engine is not an object")
    notes = _as_list(raw, "notes")
    if not all(isinstance(note, str) for note in notes):
        raise ValueError("manifest engine notes must be strings")
    return EngineManifest(
        model=_engine_field(raw, "model", str),
        dtype=_engine_field(raw, "dtype", str),
        max_model_len=_engine_field(raw, "max_model_len", int),
        max_num_seqs=_engine_field(raw, "max_num_seqs", int),
        max_num_active_seqs=_engine_field(raw, "max_num_active_seqs", int),
        max_num_batched_tokens=_engine_field(raw, "max_num_batched_tokens", int),
        max_num_scheduled_tokens=_engine_field(raw, "max_num_scheduled_tokens", int),
        logprobs_mode=_engine_field(raw, "logprobs_mode", str),
        enable_chunked_prefill=_engine_field(raw, "enable_chunked_prefill", bool),
        enable_prefix_caching=_engine_field(raw, "enable_prefix_caching", bool),
        notes=tuple(str(note) for note in notes),
    )


def _engine_field(raw: Mapping[str, object], key: str, kind: type[_Scalar]) -> _Scalar:
    value = _required(raw, key)
    if type(value) is not kind:
        raise ValueError(f"manifest engine {key} must be {kind.__name__}")
    return cast(_Scalar, value)


def _fake_from(raw: object) -> FakeManifest | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("manifest fake is not an object")
    diverge_at = _optional_int(raw, "diverge_at")
    diverge_from_batch = _required(raw, "diverge_from_batch")
    if type(diverge_from_batch) is not int or diverge_from_batch < 2:
        raise ValueError("manifest fake diverge_from_batch must be an int >= 2")
    slot_flip = _optional_int(raw, "slot_flip")
    return FakeManifest(
        diverge_at=diverge_at,
        diverge_from_batch=diverge_from_batch,
        slot_flip=slot_flip,
    )


def _optional_int(raw: Mapping[str, object], key: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError(f"manifest fake {key} must be an int or null")
    return value


def _generation_from(raw: Mapping[str, object]) -> Generation:
    basis = raw.get("comparison_basis", "token_ids")
    if basis not in ("token_ids", "token_pieces", "text"):
        raise ValueError("unknown HTTP comparison basis")
    if basis != "token_ids" and _required(raw, "token_ids") is not None:
        raise ValueError("token IDs must be null when comparing tokens by piece or text")
    token_ids = (
        tuple(_as_int(token, "token_id") for token in _as_list(raw, "token_ids"))
        if basis == "token_ids"
        else ()
    )
    raw_chosen = _as_list(raw, "chosen_logprobs")
    top: list[tuple[TokenLogprob, ...]] = []
    for step in _as_list(raw, "top_logprobs"):
        if not isinstance(step, list):
            raise ValueError("top_logprobs step is not a list")
        items: list[TokenLogprob] = []
        for item in step:
            if not isinstance(item, dict):
                raise ValueError("top logprob is not an object")
            items.append(
                TokenLogprob(
                    _as_int(item["token_id"], "token_id"),
                    _as_float(item["logprob"], "logprob"),
                )
            )
        top.append(tuple(items))
    prompt_tokens = raw.get("prompt_tokens")
    output_tokens = _as_int(_required(raw, "output_tokens"), "output_tokens")
    text = _required(raw, "text")
    if not isinstance(text, str):
        raise ValueError("completion text must be a string")
    if "comparison_basis" in raw:
        if ("token_pieces" in raw) != (basis == "token_pieces"):
            raise ValueError("token pieces and comparison basis disagree")
        piece_top = []
        for step in _as_list(raw, "top_piece_logprobs") if "top_piece_logprobs" in raw else ():
            if not isinstance(step, dict):
                raise ValueError("top_piece_logprobs step must be an object")
            piece_top.append(tuple((key, _as_float(lp, "logprob")) for key, lp in step.items()))
        completion = HttpCompletion(
            token_ids,
            tuple(None if value is None else _as_float(value, "logprob") for value in raw_chosen),
            tuple(top),
            text,
            _strings(raw, "token_pieces") if basis == "token_pieces" else None,
            output_tokens if basis == "text" else None,
            tuple(piece_top),
        )
    else:
        completion = Completion(
            token_ids, tuple(_as_float(value, "logprob") for value in raw_chosen), tuple(top), text
        )
    return Generation(
        prompt_id=str(raw["prompt_id"]),
        prompt_index=_as_int(_required(raw, "prompt_index"), "prompt_index"),
        slot=_as_int(_required(raw, "slot"), "slot"),
        batch_size=_as_int(_required(raw, "batch_size"), "batch_size"),
        completion=completion,
        latency_s=_as_float(_required(raw, "latency_s"), "latency_s"),
        output_tokens=output_tokens,
        prompt_tokens=None if prompt_tokens is None else _as_int(prompt_tokens, "prompt_tokens"),
        repeat_control=_repeat_from(raw.get("repeat_control")),
    )


def _required(raw: Mapping[str, object], key: str) -> object:
    if key not in raw:
        raise ValueError(f"missing {key}")
    return raw[key]


def _as_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _as_float(value: object, name: str) -> float:
    error = f"{name} must be a finite number"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(error)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {name}")
    return number


def _as_list(raw: Mapping[str, object], key: str) -> list[object]:
    if key not in raw:
        raise ValueError(f"missing {key}")
    value = raw[key]
    if not isinstance(value, list):
        raise ValueError(f"{key} is not a list")
    return value


def _repeat_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("repeat control count must be a nonnegative integer")
    return value


def _repeat_from(raw: object) -> RepeatControl | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("generation repeat_control must contain matches and trials")
    target = raw.get("target_matches")
    return RepeatControl(
        matches=_repeat_count(raw.get("matches")),
        trials=_repeat_count(raw.get("trials")),
        target_matches=None if target is None else _repeat_count(target),
    )
