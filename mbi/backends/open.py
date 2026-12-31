"""Pick a backend by name. Import errors stay at this boundary."""

from __future__ import annotations

from pathlib import Path

from mbi.backends.base import Backend
from mbi.backends.fake import FakeBackend
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.vllm_metal import DEFAULT_MAX_NUM_SEQS, VllmLimits, VllmMetalBackend


def resolve_checkpoint(backend: str, model: str) -> str:
    """Pin an existing local directory before loading it and recording its identity."""
    if model and backend in ("mlx-lm", "vllm-metal"):
        path = Path(model)
        if path.is_dir():
            return str(path.resolve(strict=True))
    return model


def open_backend(
    name: str,
    *,
    model: str | None,
    diverge_at: int | None,
    max_num_seqs: int | None = None,
    diverge_from_batch: int = 2,
    slot_flip: int | None = None,
    base_url: str | None = None,
    http_mode: str | None = None,
    legacy_qmm: bool = False,
    worker_ops: tuple[str, ...] = (),
    vllm_limits: VllmLimits | None = None,
) -> Backend:
    if max_num_seqs is not None and name != "vllm-metal":
        raise ValueError("--max-num-seqs requires --backend vllm-metal")
    if name != "http" and (base_url is not None or http_mode is not None):
        raise ValueError("--base-url and --http-mode require --backend http")
    if name == "fake":
        return FakeBackend(
            diverge_at=diverge_at,
            diverge_from_batch=diverge_from_batch,
            slot_flip=slot_flip,
        )
    if model is None or model == "":
        raise ValueError(f"{name} requires --model")
    if name == "http":
        if not base_url:
            raise ValueError("--backend http requires --base-url")
        from mbi.backends.http import HttpBackend

        return HttpBackend(model, base_url=base_url, mode=http_mode or "standard")
    if name == "vllm-metal":
        capacity = DEFAULT_MAX_NUM_SEQS if max_num_seqs is None else max_num_seqs
        return VllmMetalBackend(
            model,
            max_num_seqs=capacity,
            legacy_qmm=legacy_qmm,
            worker_ops=worker_ops,
            limits=vllm_limits,
        )
    if name == "mlx-lm":
        return MlxLmBackend(model)
    raise ValueError(f"unknown backend {name}")
