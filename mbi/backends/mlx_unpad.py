"""Replay dense MLX-LM projections and full attention at each prompt's solo width."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from importlib import import_module
from itertools import pairwise
from threading import Lock, get_ident
from typing import Any

from mbi.kernels import _align_kv
from mbi.kernels.solo_qmv import solo_qmv, supports_solo_qmv

_lock = Lock()

# The solo reductions belong to MLX. These releases bypass qmv_wide and
# qmv_mma for M=1 and use a single-pass vector SDPA for short decode rows.
# Keep native per-row scheduling until the singleton bit checks pass on new versions.
_VECTOR_RELEASES = {"0.32.4", "0.32.5", "0.33.0"}


class SoloQMM:
    """Keep MLX's native quantized projection schedule for each request."""

    def __init__(self) -> None:
        self._mx = import_module("mlx.core")
        self._embedding = import_module("mlx.nn").QuantizedEmbedding
        self._prefill: Callable[..., Any]
        self._offsets: dict[int, int] = {}

    def prepare(self, encoded: Sequence[Sequence[int]]) -> None:
        """MLX-LM holds the final prompt token back for the first decode step."""
        prefixes = [len(row) - 1 for row in encoded]
        self._offsets.clear()
        mx = self._mx

        # Trace the slices once per projection shape in this batch. Only lengths
        # are captured. Same-shaped layers must supply their own weights and biases.
        @mx.compile
        def prefill(
            x: Any,
            params: dict[str, Any],
            group_size: int,
            bits: int,
            mode: str,
            offset: int,
        ) -> Any:
            width = x.shape[1]
            rows = []
            for i, length in enumerate(prefixes):
                valid = min(width, length - offset)
                result = mx.quantized_matmul(
                    x[i : i + 1, :valid],
                    params["weight"],
                    params["scales"],
                    params.get("biases"),
                    transpose=True,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                )
                if "bias" in params:
                    result = result + params["bias"]
                if valid < width:
                    result = mx.pad(result, [(0, 0), (0, width - valid), (0, 0)])
                rows.append(result)
            return mx.concatenate(rows, axis=0)

        self._prefill = prefill

    def _decode(self, layer: Any, x: Any) -> Any:
        """Keep the solo reduction for each active decode row."""
        mx = self._mx
        if (
            mx.__version__ in _VECTOR_RELEASES
            and mx.default_device() == mx.gpu
            and layer.mode == "affine"
            and layer.bits == 4
            and layer.biases is not None
            and x.dtype == layer.scales.dtype == layer.biases.dtype
            and x.dtype in (mx.float16, mx.bfloat16)
            and supports_solo_qmv(x.shape[-1], layer.weight.shape[0])
        ):
            return solo_qmv(
                x, layer.weight, layer.scales, layer.biases, group_size=layer.group_size
            )

        # Rank-2 weights let MLX flatten batch and token axes. Broadcast
        # views keep one row per matrix without copying the packed weights.
        def batched(w: Any) -> Any:
            return mx.broadcast_to(w, (x.shape[0], *w.shape))

        return mx.quantized_matmul(
            x,
            batched(layer.weight),
            batched(layer.scales),
            batched(layer.biases) if layer.biases is not None else None,
            transpose=True,
            group_size=layer.group_size,
            bits=layer.bits,
            mode=layer.mode,
        )

    def packed(self, layer: Any, x: Any, offsets: Sequence[int]) -> Any:
        """Project a packed vLLM step with one native reduction per request."""
        batch, tokens, width = x.shape
        if batch != 1:
            raise ValueError(f"expected packed projections [1, tokens, hidden], got {x.shape}")
        # The worker selects one logit row per prefill segment, even for
        # intermediate chunks, or projects the full packed stream.
        requests = len(offsets) - 1
        if (
            requests < 1
            or offsets[0] != 0
            or tokens not in (requests, offsets[-1])
            or any(start >= end for start, end in pairwise(offsets))
        ):
            raise ValueError("packed projections require matching request boundaries")
        if requests == 1:
            return self(layer, x)
        if tokens == requests:
            return self(layer, x.reshape(tokens, 1, width)).reshape(1, tokens, -1)
        return self._mx.concatenate(
            [self(layer, x[:, start:end]) for start, end in pairwise(offsets)], axis=1
        )

    def __call__(self, layer: Any, x: Any) -> Any:
        batch, width, _ = x.shape
        if batch <= 1:
            return layer.as_linear(x) if isinstance(layer, self._embedding) else layer(x)
        if width == 1:
            result = self._decode(layer, x)
            return result + layer.bias if "bias" in layer else result

        # Each supported projection runs once per prompt chunk. Preserve
        # its original M, including a shorter last chunk, before repacking.
        offset = self._offsets.get(id(layer), 0)
        self._offsets[id(layer)] = offset + width
        return self._prefill(x, layer, layer.group_size, layer.bits, layer.mode, offset)


def _attend(
    mx: Any,
    sdpa: Callable[..., Any],
    q: Any,
    k: Any,
    v: Any,
    cache: Any,
    scale: float,
    mask: Any,
    padding: Sequence[int],
    *,
    prefill: bool,
) -> Any:
    """Remove right padding during prefill or left padding during decode."""
    # MLX assigns keys to reduction lanes by position. A mask alone leaves
    # real keys shifted. Rotate the inputs together, then call native SDPA once.
    if (
        not prefill
        and mx.__version__ in _VECTOR_RELEASES
        and mx.default_device() == mx.gpu
        and mask.dtype == mx.bool_
        and _align_kv.supports(q, k, v, mask)
    ):
        k, v, mask = _align_kv.align(k, v, mask, cache.left_padding)
        return sdpa(q, k, v, cache=cache, scale=scale, mask=mask)
    outputs = []
    for i, pad in enumerate(padding):
        row = slice(i, i + 1)
        queries = slice(None, q.shape[2] - pad) if prefill else slice(None)
        keys = slice(None, k.shape[2] - pad) if prefill else slice(pad, None)
        result = sdpa(
            q[row, :, queries],
            k[row, :, keys],
            v[row, :, keys],
            cache=cache,
            scale=scale,
            mask=mask[row, :, queries, keys],
        )
        if prefill and pad:
            # Keep the batched output projection and the cache layout unchanged.
            result = mx.pad(result, [(0, 0), (0, 0), (0, pad), (0, 0)])
        outputs.append(result)
    return mx.concatenate(outputs, axis=0)


@contextmanager
def unpadded_attention(encoded: Sequence[Sequence[int]], module: str) -> Generator[None]:
    """Scope the SDPA intervention to a single synchronous batch_generate call."""
    lengths = [len(row) for row in encoded]
    width = max(lengths)
    if min(lengths) == width:
        yield
        return

    mx = import_module("mlx.core")
    batch_cache = import_module("mlx_lm.models.cache").BatchKVCache
    left: list[int] = []

    def attend(
        native: Callable[..., Any], q: Any, k: Any, v: Any, *, cache: Any, scale: float, mask: Any
    ) -> Any:
        nonlocal left
        if not isinstance(cache, batch_cache):
            raise ValueError("unpad requires MLX-LM BatchKVCache")
        # BatchGenerator preserves insertion order and reserves the last prompt
        # token for decode. All rows in this backend have the same prefill step
        # count, so only the last prompt chunk can contain right padding.
        prefill = not left and k.shape[2] < width
        if prefill:
            padding = [max(0, k.shape[2] - length + 1) for length in lengths]
        else:
            # After EOS the cache drops finished rows and common left padding.
            if len(left) != q.shape[0]:
                left = cache.left_padding.tolist()
            padding = left
        if not any(padding):
            return native(q, k, v, cache=cache, scale=scale, mask=mask)
        return _attend(mx, native, q, k, v, cache, scale, mask, padding, prefill=prefill)

    with attention_override(module, attend):
        yield
    if not left:
        raise RuntimeError("unpad did not observe MLX-LM decode attention")


@contextmanager
def attention_override(module: str, attend: Callable[..., Any]) -> Generator[None]:
    """Pass the original SDPA to a single synchronous experiment on the calling thread."""
    attention: Any = import_module(module)
    owner = get_ident()

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        if get_ident() != owner:
            return native(*args, **kwargs)
        return attend(native, *args, **kwargs)

    # MLX-LM 0.32.2 calls a module binding rather than a per-layer callback.
    # Replace this hook when the attention modules accept an SDPA callable.
    if not _lock.acquire(blocking=False):
        raise RuntimeError("another attention experiment is active")
    try:
        native = attention.scaled_dot_product_attention
        attention.scaled_dot_product_attention = dispatch
        try:
            yield
        finally:
            attention.scaled_dot_product_attention = native
    finally:
        _lock.release()
