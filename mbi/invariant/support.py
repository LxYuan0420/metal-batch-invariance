"""Eligibility for offline vLLM-Metal measurements with invariant mode enabled."""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from typing import Any, Protocol

MODEL_TYPES = ("llama", "qwen2", "qwen3")
AFFINE_BITS = (4, 8)
AFFINE_GROUPS = (32, 64, 128)
ALLOW_UNSUPPORTED = "MBI_ALLOW_UNSUPPORTED"


class _ModelConfig(Protocol):
    """Resolved vLLM fields used before the first request."""

    hf_config: Any

    @property
    def dtype(self) -> object: ...

    @property
    def quantization(self) -> str | None: ...

    @property
    def is_moe(self) -> bool: ...

    @property
    def is_hybrid(self) -> bool: ...

    @property
    def use_mla(self) -> bool: ...

    @property
    def is_multimodal_model(self) -> bool: ...

    def get_sliding_window(self) -> int | None: ...


def supports_batch_invariance(
    model_config: _ModelConfig, quant_config: object | None
) -> tuple[bool, str]:
    """Check model eligibility, independent of which replacements a worker installed.

    Pass the resolved vLLM model config and its MLX hf_config.quantization
    mapping. With None, read the checkpoint metadata directly.
    """
    if model_config.is_moe:
        return False, "MoE expert routing is unverified"
    if model_config.is_hybrid:
        return False, "hybrid attention and GDN state updates are unverified"
    if model_config.use_mla:
        return False, "MLA is unverified"
    if model_config.is_multimodal_model:
        return False, "multimodal inputs are unverified"
    if model_config.get_sliding_window() is not None:
        return False, "sliding-window attention is unverified"
    family = model_config.hf_config.model_type
    if family not in MODEL_TYPES:
        return False, f"unverified model type {family!r}"
    if model_config.quantization is not None:
        return False, f"unverified vLLM quantization {model_config.quantization!r}"
    if str(model_config.dtype).removeprefix("torch.") != "bfloat16":
        return False, f"expected bfloat16 activations, got {model_config.dtype}"
    # Some MLX checkpoints have only "quantization". vLLM can report those
    # as unquantized even when the weights are packed.
    if quant_config is None:
        hf = model_config.hf_config
        quant_config = getattr(hf, "quantization", None)
        if quant_config is None:
            if getattr(hf, "quantization_config", None) is not None:
                return False, "unverified checkpoint quantization method"
            return True, "dense bfloat16"
    if not isinstance(quant_config, Mapping) or quant_config.keys() - {
        "bits",
        "group_size",
        "mode",
    }:
        return False, "expected a uniform MLX affine format without per-layer overrides"
    if quant_config.get("mode", "affine") != "affine":
        return False, "expected affine MLX quantization"
    bits, group = quant_config.get("bits"), quant_config.get("group_size")
    if type(bits) is not int or bits not in AFFINE_BITS:
        return False, f"unverified affine bit width {bits!r}"
    if type(group) is not int or group not in AFFINE_GROUPS:
        return False, f"unverified affine group size {group!r}"
    return True, f"affine {bits}-bit, group size {group}"


def allow_unsupported() -> bool:
    """Read the explicit opt-in to unverified configurations."""
    return os.environ.get(ALLOW_UNSUPPORTED) == "1"


def check_invariant_support(model_config: _ModelConfig) -> bool:
    """Reject unverified configurations unless the experimental override is explicit."""
    eligible, reason = supports_batch_invariance(model_config, None)
    if eligible:
        return True
    message = f"vLLM-Metal invariant mode unsupported: {reason}"
    if not allow_unsupported():
        raise ValueError(message)
    warnings.warn(f"{message}. Running stock with {ALLOW_UNSUPPORTED}=1", stacklevel=2)
    return False
