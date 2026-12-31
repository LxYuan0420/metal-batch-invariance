"""Capture a probe token at named MLX-LM operations during an ordinary model prefill."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, Protocol

from mbi.hooks import find_layers, pad_tokens


@dataclass(frozen=True)
class OpVector:
    """One activation slice, with original words and numeric values for comparison."""

    name: str
    dtype: str
    words: bytes
    values: tuple[float, ...]
    expert_ids: tuple[int, ...] = ()


class OpTap(Protocol):
    """Install one layer's observers and arrange for the original bindings to be restored."""

    def install(
        self, layer: object, prefix: str, record: Callable[[str, Any], None], stack: ExitStack
    ) -> tuple[str, ...]: ...


def _observer(
    original: Callable[..., Any], name: str, before: str | None, record: Callable[[str, Any], None]
) -> Callable[..., Any]:
    def observed(x: Any, *args: Any, **kwargs: Any) -> Any:
        if before is not None:
            record(before, x)
        result = original(x, *args, **kwargs)
        record(name, result)
        return result

    return observed


@dataclass(frozen=True)
class _ProjectionTap:
    """Observe a block's projections in execution order, including the attention readout."""

    attention: tuple[str, ...] = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    )
    feed_forward: tuple[str, ...] = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

    def install(
        self, layer: object, prefix: str, record: Callable[[str, Any], None], stack: ExitStack
    ) -> tuple[str, ...]:
        paths = ("input_layernorm", *self.attention, "post_attention_layernorm", *self.feed_forward)
        names = []
        for path in paths:
            parent, _, attr = path.rpartition(".")
            owner = getattr(layer, parent, None) if parent else layer
            # MLX stores submodules in its Module dictionary. Replace that binding directly
            # so the original object's identity and its position in the module tree survive.
            bindings = owner if isinstance(owner, dict) else getattr(owner, "__dict__", {})
            original = bindings.get(attr)
            name = f"{prefix}.{path}"
            if not callable(original):
                raise ValueError(f"cannot tap {name}: expected a callable submodule")
            before = None
            if path == self.attention[-1]:
                before = f"{prefix}.{parent}.attention_output"
                names.append(before)
            stack.callback(bindings.__setitem__, attr, original)
            bindings[attr] = _observer(original, name, before, record)
            names.append(name)
        return tuple(names)


_DENSE = _ProjectionTap()
_GDN = _ProjectionTap(
    attention=(
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_a",
        "linear_attn.out_proj",
    )
)
_LOW_RANK_QUERY = ("self_attn.q_a_proj", "self_attn.q_a_layernorm", "self_attn.q_b_proj")
_COMPRESSED_KV = ("self_attn.kv_a_proj_with_mqa", "self_attn.kv_a_layernorm")
_DEEPSEEK_READOUT = (*_COMPRESSED_KV, "self_attn.kv_b_proj", "self_attn.o_proj")
_MLA = _ProjectionTap(
    attention=(*_LOW_RANK_QUERY, *_COMPRESSED_KV, "self_attn.o_proj"),
    feed_forward=("mlp",),
)
_GLM = "mlx_lm.models.glm4_moe_lite.Glm4MoeLiteDecoderLayer"
_DEEPSEEK = "mlx_lm.models.deepseek_v2.DeepseekV2DecoderLayer"
_QWEN35 = "mlx_lm.models.qwen3_5.DecoderLayer"
_ADAPTERS = {
    "mlx_lm.models.qwen2.TransformerBlock": _DENSE,
    "mlx_lm.models.qwen3.TransformerBlock": _DENSE,
    _QWEN35: _DENSE,
    _GLM: _MLA,
    _DEEPSEEK: replace(_MLA, attention=(*_LOW_RANK_QUERY, *_DEEPSEEK_READOUT)),
    "mlx_lm.models.gemma3_text.TransformerBlock": _DENSE,
    "mlx_lm.models.llama.TransformerBlock": _DENSE,
}


def _adapter(layer: Any) -> OpTap:
    cls = type(layer)
    qualified = f"{cls.__module__}.{cls.__qualname__}"
    if qualified == _QWEN35 and layer.is_linear:
        return _GDN
    tap = _ADAPTERS.get(qualified)
    if tap is None:
        raise ValueError(f"unsupported op-tap layer {qualified}; supported: {', '.join(_ADAPTERS)}")
    if qualified == _DEEPSEEK and layer.self_attn.q_lora_rank is None:
        tap = replace(tap, attention=("self_attn.q_proj", *_DEEPSEEK_READOUT))
    if qualified in (_GLM, _DEEPSEEK) and type(layer.mlp).__name__ in (
        "Glm4MoeLiteMoE",
        "DeepseekV2MoE",
    ):
        return replace(tap, feed_forward=("mlp.gate", "mlp"))
    return tap


def _vector(mx: Any, name: str, row: Any, expert_ids: tuple[int, ...] = ()) -> OpVector:
    import numpy as np

    formats = {
        mx.float16: ("float16", mx.uint16),
        mx.bfloat16: ("bfloat16", mx.uint16),
        mx.float32: ("float32", mx.uint32),
    }
    if row.dtype not in formats:
        raise ValueError(f"{name} has unsupported activation dtype {row.dtype}")
    dtype, word_type = formats[row.dtype]
    words = np.asarray(row.view(word_type))
    # NumPy has no built-in bf16. Its 16 bits form the high half of a float32.
    values = (
        (words.astype(np.uint32) << 16).view(np.float32)
        if dtype == "bfloat16"
        else words.view(dtype)
    )
    return OpVector(name, dtype, words.tobytes(), tuple(values.tolist()), expert_ids)


def capture_mlx_ops(
    model: object, token_rows: Sequence[Sequence[int]], *, slot: int
) -> tuple[OpVector, ...]:
    """Capture actual call order at the last real token of the right-padded probe row."""
    if not callable(model):
        raise TypeError("model is not callable")
    padded, lengths = pad_tokens(token_rows)
    if not 0 <= slot < len(padded):
        raise ValueError("slot is outside the token rows")
    try:
        _, layers = find_layers(model)
    except LookupError as exc:
        raise ValueError(f"unsupported op-tap model: {exc}") from exc
    adapters = tuple(_adapter(layer) for layer in layers)
    mx = importlib.import_module("mlx.core")
    position = lengths[slot] - 1
    captured: dict[str, Any] = {}
    routes: dict[str, Any] = {}
    expected: list[str] = []

    def record(name: str, tensor: Any) -> None:
        if name in captured:
            raise RuntimeError(f"operator executed more than once during prefill: {name}")
        if name.endswith(".mlp.gate"):
            # The gate returns the unsorted expert IDs and the corresponding
            # mixture weights. Observe both without recomputing the selection.
            indices, tensor = tensor
            routes[name] = indices[slot, position]
        if tensor.ndim != 3 or tensor.shape[:2] != (len(padded), len(padded[0])):
            raise ValueError(f"{name} must return [batch, tokens, features], got {tensor.shape}")
        captured[name] = tensor[slot, position]

    with ExitStack() as stack:
        for index, (layer, adapter) in enumerate(zip(layers, adapters, strict=True)):
            expected.extend(adapter.install(layer, f"layers.{index}", record, stack))
        model(mx.array(padded))
    missing = [name for name in expected if name not in captured]
    if missing:
        raise RuntimeError(f"model forward skipped expected op taps: {', '.join(missing)}")
    mx.eval(*captured.values(), *routes.values())
    return tuple(
        _vector(mx, name, row, tuple(routes[name].tolist()) if name in routes else ())
        for name, row in captured.items()
    )
