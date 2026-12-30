"""Reproduce the nine pinned baseline variants from the repository root, with one GPU worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NotRequired, TypedDict

from mbi.sweep import load_spec
from mbi.sweep_report import read_sweep_cells

STUDY = Path(__file__).resolve().parent
OUTPUT = Path("runs/baseline-177")
RAW = OUTPUT / "raw"
REFERENCE_MODEL = "Qwen2.5-0.5B-Instruct"
CONTROL_BATCH = 32
CONTROL_REPEATS = 2
AXES = ("batch_sizes", "slots", "length_buckets", "max_tokens", "prompt_count")


class Variant(TypedDict):
    model: str
    quant: str
    repo: str
    revision: str
    checkpoint: str
    kv_cache_memory_bytes: int
    max_num_batched_tokens: NotRequired[int]


def prepare(entry: Variant) -> None:
    """Resolve the relative checkpoint path used in manifests to a pinned snapshot."""
    link = Path(entry["checkpoint"])
    snapshot = Path(
        import_module("huggingface_hub").snapshot_download(
            entry["repo"],
            revision=entry["revision"],
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"],
        )
    ).resolve()
    if link.is_symlink():
        if link.resolve(strict=True) != snapshot:
            raise ValueError(f"{link} points to a different checkpoint")
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(snapshot, target_is_directory=True)


def variant_config(entry: Variant, full: Mapping[str, object]) -> str:
    """Use the full sweep axes with just this checkpoint and its weight format."""
    rows = ['backend = "vllm-metal"', f"quantizations = {json.dumps([entry['quant']])}"]
    rows.extend(f"{name} = {json.dumps(full[name])}" for name in AXES)
    model = json.dumps(entry["model"])
    quant = json.dumps(entry["quant"])
    checkpoint = json.dumps(entry["checkpoint"])
    return "\n".join([*rows, "", f"[models.{model}]", f"{quant} = {checkpoint}", ""])


def main() -> None:
    """Run the original CLI, gather its indexes, and regenerate both reports."""
    entries: list[Variant] = json.loads((STUDY / "checkpoints.json").read_text())
    if len({(item["model"], item["quant"]) for item in entries}) != len(entries):
        raise ValueError("duplicate baseline variant")
    full = tomllib.loads(Path("configs/full.toml").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Match the original stock process even when the parent opted into fixed kernels.
    startup = {k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "MLX_", "MBI_"))}
    cells = []
    control = OUTPUT / "control-qwen05-4bit.jsonl"
    cli = [sys.executable, "-m", "mbi"]
    published = RAW / "index.json"
    with TemporaryDirectory(dir=OUTPUT) as temp, ExitStack() as rollback:
        # Each sweep replaces the shared index. Preserve the previous complete
        # one on interruption, leaving new cell files available to resume.
        index = Path(temp) / "index.json"
        if published.exists():
            index.write_bytes(published.read_bytes())
            rollback.callback(index.replace, published)
        else:
            rollback.callback(published.unlink, missing_ok=True)
        config = Path(temp) / "variant.toml"
        staged_control = Path(temp) / control.name
        for entry in entries:
            prepare(entry)
            config.write_text(variant_config(entry, full), encoding="utf-8")
            env = {
                **startup,
                "HF_HUB_OFFLINE": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "VLLM_METAL_MULTIMODAL_MODE": "text-only",
                "MBI_VLLM_KV_CACHE_MEMORY_BYTES": str(entry["kv_cache_memory_bytes"]),
                "MBI_VLLM_MAX_MODEL_LEN": str(max(full["length_buckets"]) + full["max_tokens"]),
            }
            if "max_num_batched_tokens" in entry:
                env["MBI_VLLM_MAX_NUM_BATCHED_TOKENS"] = str(entry["max_num_batched_tokens"])
            subprocess.run([*cli, "sweep", config, "--out", RAW], env=env, check=True)
            expected = set(load_spec(config).cells())
            reference = None
            for run in read_sweep_cells(RAW):
                if run.cell not in expected:
                    raise ValueError(f"Unexpected cell index for {entry['checkpoint']}")
                expected.remove(run.cell)
                cells.append({"cell": asdict(run.cell), "manifest_hash": run.digest})
                if run.cell.batch_size == 1 and run.cell.length == min(full["length_buckets"]):
                    reference = run
            if expected or reference is None:
                raise ValueError(f"Incomplete index for {entry['checkpoint']}")
            if entry["model"] == REFERENCE_MODEL and entry["quant"] == "4bit":
                subprocess.run(
                    [
                        *cli,
                        "run",
                        "--backend",
                        "vllm-metal",
                        "--model",
                        entry["checkpoint"],
                        "--quantization",
                        entry["quant"],
                        "--prompts",
                        RAW / "prompts" / f"{reference.manifest.prompts_sha256}.jsonl",
                        "--max-num-seqs",
                        str(reference.cell.max_num_seqs),
                        "--batch-sizes",
                        str(CONTROL_BATCH),
                        "--slots",
                        "0",
                        "--max-tokens",
                        str(full["max_tokens"]),
                        "--limit",
                        str(full["prompt_count"]),
                        "--repeat-control",
                        str(CONTROL_REPEATS),
                        "--out",
                        staged_control,
                    ],
                    env=env,
                    check=True,
                )
        combined = Path(temp) / "combined.json"
        combined.write_text(json.dumps({"cells": cells}, indent=2) + "\n", encoding="utf-8")
        combined.replace(published)
        staged_control.replace(control)
        rollback.pop_all()
    subprocess.run([*cli, "sweep-report", RAW], check=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mbi.baseline_report",
            RAW,
            "--out",
            OUTPUT / "summary",
            "--control",
            control,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
