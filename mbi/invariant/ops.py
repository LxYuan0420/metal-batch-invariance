"""Select fixed projections on one MLX-LM model without changing the global sampler."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib import import_module
from typing import Any

from mbi import invariant
from mbi.kernels.metal_ops import locked_matmul
from mbi.kernels.quantized import DEFAULT_TILE_ROWS, TileRows, invariant_qmm, validate_affine_format

PROJECTIONS = ("matmul", "qmm")
MLX_ABLATIONS = (*PROJECTIONS, "solo_qmm", "unpad")
_SUPPORTED_MODELS = {"mlx_lm.models.llama", "mlx_lm.models.qwen2", "mlx_lm.models.qwen3"}


def parse_ops(spec: str, *, backend: str = "mlx-lm") -> tuple[str, ...]:
    """An empty tuple requests the backend defaults on the loaded model."""
    if spec == "all":
        return ()
    return validate_ops(tuple(name.strip() for name in spec.split(",")), backend=backend)


def validate_ops(names: tuple[str, ...], *, backend: str) -> tuple[str, ...]:
    """Canonicalize the named swaps supplied by the CLI or reported by the worker."""
    allowed = MLX_ABLATIONS if backend == "mlx-lm" else (*PROJECTIONS, "paged_decode")
    for name in names:
        if name in allowed:
            continue
        if name not in invariant.KNOWN_OPS and name not in MLX_ABLATIONS:
            raise ValueError(f"unknown operator {name!r}")
        raise ValueError(f"{name} has no {backend.upper()} replacement")
    if len(set(names)) != len(names):
        raise ValueError("duplicate operators in selection")
    if "qmm" in names and "solo_qmm" in names:
        raise ValueError("choose one projection schedule: qmm or solo_qmm")
    return tuple(sorted(names))


def project(layer: Any, op: str, x: Any, *, qmm_tile_rows: TileRows = DEFAULT_TILE_ROWS) -> Any:
    """Apply the fixed projection, including any output bias, and restore leading axes."""
    rows = x.reshape(-1, x.shape[-1])
    if op == "qmm":
        result = invariant_qmm(
            rows,
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=layer.group_size,
            tile_rows=qmm_tile_rows,
            bits=layer.bits,
        )
    else:
        result = locked_matmul(rows, layer.weight.T)
    if "bias" in layer:
        result = result + layer.bias
    return result.reshape(*x.shape[:-1], layer.weight.shape[0])


class ProjectionPlan:
    """Keep the original MLX leaves for the lifetime of a single, serial experiment."""

    def __init__(self, model: Any) -> None:
        self.attention_module = type(model).__module__
        if self.attention_module == "mlx_lm.models.qwen3_5":
            # Full-attention layers reuse Qwen3NextAttention from its own module.
            self.attention_module = "mlx_lm.models.qwen3_next"
            # The text model owns both the GDN blocks and the tied vocabulary readout.
            model = model.language_model
            if model.args.num_experts:
                raise ValueError("projection ablation does not cover Qwen3.5 routed experts")
        elif self.attention_module not in _SUPPORTED_MODELS:
            raise ValueError(
                "projection ablation supports MLX-LM Llama, Qwen2, Qwen3 and dense Qwen3.5"
            )
        nn = import_module("mlx.nn")
        types = {nn.Linear: "matmul", nn.QuantizedLinear: "qmm"}
        if model.args.tie_word_embeddings:
            types.update({nn.Embedding: "matmul", nn.QuantizedEmbedding: "qmm"})
        # Paged attention hides the original attention module after model load.
        # Hold its own bindings so shutdown never traverses the new wrapper tree.
        modules = dict(model.named_modules())
        self._bindings: list[tuple[Any, str, Any]] = []
        self._ops: dict[int, str] = {}
        for path, layer in modules.items():
            if type(layer) in types:
                owner, _, key = path.rpartition(".")
                self._bindings.append((modules[owner], key, layer))
                self._ops[id(layer)] = types[type(layer)]
        self.available = tuple(sorted(set(self._ops.values())))
        self.active: tuple[str, ...] = ()
        self._called: set[int] = set()
        self._expected: set[int] = set()

    def select(self, requested: tuple[str, ...]) -> tuple[str, ...]:
        """Fail before the stock sweep if an explicit arm would have no effect."""
        missing = set(requested).difference(self.available)
        if missing or not self.available:
            raise ValueError(f"no matching projection for {sorted(missing) or 'this model'}")
        selected = requested or self.available
        mx = import_module("mlx.core")
        for _, _, layer in self._bindings:
            op = self._ops[id(layer)]
            if op not in selected:
                continue
            if op == "qmm":
                if layer.mode != "affine":
                    raise ValueError(f"qmm requires affine quantization, got {layer.mode}")
                validate_affine_format(layer.group_size, layer.bits)
            dtype = layer.scales.dtype if op == "qmm" else layer.weight.dtype
            if dtype not in (mx.float16, mx.bfloat16):
                raise ValueError(f"{op} requires float16 or bfloat16, got {dtype}")
        return selected

    @contextmanager
    def use(
        self,
        names: tuple[str, ...],
        *,
        observe: Callable[[Any, str, Any], None] | None = None,
        qmm_override: Callable[[Any, Any], Any] | None = None,
    ) -> Generator[None]:
        """Swap only projection calls, leaving input embedding lookup unchanged."""
        if invariant.is_enabled():
            raise ValueError("projection ablation requires stock sampling and no active swaps")
        with self.bind(names, observe=observe, qmm_override=qmm_override):
            yield

    @contextmanager
    def bind(
        self,
        names: tuple[str, ...],
        *,
        qmm_tile_rows: TileRows = DEFAULT_TILE_ROWS,
        observe: Callable[[Any, str, Any], None] | None = None,
        qmm_override: Callable[[Any, Any], Any] | None = None,
    ) -> Generator[None, None, None]:
        """Bind one loaded model in a worker or an isolated projection experiment."""
        if self.active:
            raise ValueError("projection ablation requires stock sampling and no active swaps")
        if not names:
            yield
            return
        self.select(names)
        nn = import_module("mlx.nn")
        called = self._called
        ops = self._ops

        class Projection(nn.Module):
            def __init__(self, layer: Any) -> None:
                super().__init__()
                self.original = layer
                # Paged attention infers Qwen's head width from the K projection.
                self.out_features = layer.weight.shape[0]

            def __call__(self, x: Any) -> Any:
                if type(self.original) in (nn.Embedding, nn.QuantizedEmbedding):
                    return self.original(x)
                return self.as_linear(x)

            def as_linear(self, x: Any) -> Any:
                key = id(self.original)
                called.add(key)
                if observe is not None:
                    observe(self.original, ops[key], x)
                if qmm_override is not None and ops[key] == "qmm":
                    return qmm_override(self.original, x)
                return project(self.original, ops[key], x, qmm_tile_rows=qmm_tile_rows)

        targets = [entry for entry in self._bindings if ops[id(entry[2])] in names]
        try:
            for owner, key, layer in targets:
                owner[key] = Projection(layer)
            self._expected = {key for key, op in ops.items() if op in names}
            self.active = tuple(sorted(names))
            yield
        finally:
            for owner, key, layer in targets:
                owner[key] = layer
            self.active = ()
            called.clear()
            self._expected.clear()

    def check_generation(self) -> None:
        """Reject a bypassed replacement before recording a successful generation."""
        complete = self._called == self._expected
        self._called.clear()
        if invariant.is_enabled():
            raise RuntimeError("global invariant mode changed during projection ablation")
        if not complete:
            raise RuntimeError("generation did not call every selected projection")
