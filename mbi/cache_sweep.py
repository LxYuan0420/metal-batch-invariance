"""Run each cache configuration on an isolated vLLM worker."""

from __future__ import annotations

import importlib
import json
import os
import platform
import re
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path
from subprocess import CalledProcessError, TimeoutExpired, run
from tempfile import TemporaryDirectory

from mbi import invariant
from mbi.backends.vllm_metal import _admission_limits, _open_engine, _vllm_symbols, worker_operators
from mbi.cache_probe import BLOCK_SIZE, MAX_PRIMER_TOKENS, probe
from mbi.invariant.ops import PROJECTIONS
from mbi.manifest import apple_chip, installed_packages

# The longest target needs 145 prompt tokens plus 16 outputs. The largest
# primer pair needs 238 prompt tokens in a single scheduler step.
_CONTEXT = 192
_BUDGET = 256
_CACHE_BYTES = 2 * 1024**3
_TIMEOUT_SECONDS = 180
_FP8_REJECTION = "vllm-metal does not support --kv-cache-dtype fp8:"


def _measure(model: str, dtype: str, caching: bool) -> dict[str, object]:
    factory, params = _vllm_symbols()
    try:
        engine, operations = _open_engine(
            factory,
            model,
            max_num_seqs=2,
            max_model_len=_CONTEXT,
            block_size=BLOCK_SIZE,
            kv_cache_dtype=dtype,
            kv_cache_memory_bytes=_CACHE_BYTES,
            max_num_batched_tokens=_BUDGET,
            enable_prefix_caching=caching,
            async_scheduling=False,
            skip_tokenizer_init=True,
        )
    except NotImplementedError as exc:
        if dtype != "fp8" or not str(exc).startswith(_FP8_REJECTION):
            raise
        return {"unsupported": str(exc)}
    try:
        config = engine.llm_engine.vllm_config
        cache = config.cache_config
        if cache.cache_dtype != dtype or cache.block_size != BLOCK_SIZE:
            raise RuntimeError("engine changed the requested KV dtype or block size")
        scheduler = config.scheduler_config
        active, tokens = _admission_limits(scheduler)
        if min(active, scheduler.max_num_seqs) < 2 or tokens < MAX_PRIMER_TOKENS:
            raise RuntimeError("scheduler cannot admit both primer requests in one step")
        ops = worker_operators(operations)
        if invariant.is_enabled() and (
            "paged_decode" not in ops or set(ops).isdisjoint(PROJECTIONS)
        ):
            raise RuntimeError("cache sweep requires fixed projections and paged decode")
        return {
            "operations": operations,
            "model_dtype": str(config.model_config.dtype),
            "block_size": cache.block_size,
            "max_model_len": config.model_config.max_model_len,
            "max_num_active_seqs": active,
            "max_num_scheduled_tokens": tokens,
            "comparisons": probe(engine, params, caching=caching),
        }
    finally:
        engine.llm_engine.engine_core.shutdown()


def _snapshot(model: str, revision: str) -> str:
    try:
        hub = importlib.import_module("huggingface_hub")
        return hub.snapshot_download(
            model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
            local_files_only=True,
        )
    except (ImportError, FileNotFoundError) as exc:
        raise RuntimeError(
            "cache sweeps need the vLLM-Metal environment and a local snapshot of "
            f"{model} at {revision}"
        ) from exc


def run_cache_sweep(
    out: Path, model: object, revision: object, modes: tuple[bool, ...], dtypes: tuple[str, ...]
) -> str:
    """Publish the matrix only if each cell completed or explicitly rejected FP8."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty Hugging Face model ID")
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("revision must pin the full model commit")
    if set(dtypes) - {"bfloat16", "fp8"}:
        raise ValueError("kv_cache_dtype must contain bfloat16 or fp8")
    snapshot = _snapshot(model, revision)
    enabled = invariant.is_enabled()
    env = {
        **os.environ,
        invariant.ENV_VAR: str(int(enabled)),
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_NO_USAGE_STATS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    cells = []
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cache-reuse.json"
    with TemporaryDirectory(dir=out) as directory:
        result = Path(directory) / "cell.json"
        for dtype, caching in product(dtypes, modes):
            # A new interpreter isolates process-wide worker bindings and cache state.
            cmd = [
                sys.executable,
                "-m",
                "mbi.cache_sweep",
                snapshot,
                dtype,
                str(int(caching)),
                str(result),
            ]
            try:
                run(cmd, env=env, timeout=_TIMEOUT_SECONDS, check=True)
            except (CalledProcessError, TimeoutExpired) as exc:
                raise RuntimeError(
                    f"cache sweep failed for {dtype}, prefix_caching={caching}"
                ) from exc
            cell = json.loads(result.read_bytes())
            result.unlink()
            cells.append({"kv_cache_dtype": dtype, "prefix_caching": caching, **cell})
        report = {
            "model": model,
            "revision": revision,
            "invariant": enabled,
            "chip": apple_chip(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "packages": {name: asdict(info) for name, info in installed_packages().items()},
            "cells": cells,
        }
        result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        result.replace(path)
    skipped = sum("unsupported" in cell for cell in cells)
    return f"{len(cells) - skipped} cells measured, {skipped} unsupported in {path}"


if __name__ == "__main__":
    invariant.init_batch_invariance()
    checkpoint, cache_dtype, mode, destination = sys.argv[1:]
    measurement = _measure(checkpoint, cache_dtype, mode == "1")
    Path(destination).write_text(json.dumps(measurement, allow_nan=False))
