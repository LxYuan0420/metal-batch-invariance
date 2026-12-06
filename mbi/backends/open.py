"""Pick a backend by name. Import errors stay at this boundary."""

from __future__ import annotations

from mbi.backends.base import Backend
from mbi.backends.fake import FakeBackend
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.vllm_metal import VllmMetalBackend


def open_backend(name: str, *, model: str | None, diverge_at: int | None) -> Backend:
    if name == "fake":
        return FakeBackend(diverge_at=diverge_at)
    if model is None or model == "":
        raise ValueError(f"{name} requires --model")
    if name == "vllm-metal":
        return VllmMetalBackend(model)
    if name == "mlx-lm":
        return MlxLmBackend(model)
    raise ValueError(f"unknown backend {name}")
