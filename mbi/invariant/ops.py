"""Select fixed projections on one MLX-LM model without changing the global sampler."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib import import_module
from typing import Any

from mbi import invariant
from mbi.kernels.metal_ops import locked_matmul
from mbi.kernels.quantized import invariant_qmm, validate_affine_format

PROJECTIONS = ("matmul", "qmm")
_SUPPORTED_MODELS = {"mlx_lm.models.llama", "mlx_lm.models.qwen2", "mlx_lm.models.qwen3"}


def parse_ops(spec: str) -> tuple[str, ...]:
    """An empty tuple means discover every applicable projection on this model."""
    if spec == "all":
        return ()
    names = tuple(name.strip() for name in spec.split(","))
    for name in names:
        if name not in invariant.KNOWN_OPS:
            raise ValueError(f"unknown operator {name!r}")
        if name not in PROJECTIONS:
            raise ValueError(f"{name} has no MLX-LM projection replacement")
    if len(set(names)) != len(names):
        raise ValueError("duplicate operators in --ops")
    return tuple(sorted(names))


def project(layer: Any, op: str, x: Any) -> Any:
    """Apply the fixed projection, including any output bias, and restore leading axes."""
    rows = x.reshape(-1, x.shape[-1])
    if op == "qmm":
        result = invariant_qmm(
            rows,
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=layer.group_size,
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
        if type(model).__module__ not in _SUPPORTED_MODELS:
            raise ValueError("projection ablation supports MLX-LM Llama, Qwen2 and Qwen3")
        nn = import_module("mlx.nn")
        types = {nn.Linear: "matmul", nn.QuantizedLinear: "qmm"}
        if model.args.tie_word_embeddings:
            types.update({nn.Embedding: "matmul", nn.QuantizedEmbedding: "qmm"})
        self._model = model
        self._leaves = model.leaf_modules()
        self._ops = {id(m): types[type(m)] for m in model.modules() if type(m) in types}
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
        for layer in self._model.modules():
            op = self._ops.get(id(layer))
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
    ) -> Generator[None]:
        """Swap only projection calls, leaving input embedding lookup unchanged."""
        if self.active or invariant.is_enabled():
            raise ValueError("projection ablation requires stock sampling and no active swaps")
        if not names:
            yield
            return
        self.select(names)
        nn = import_module("mlx.nn")
        utils = import_module("mlx.utils")
        called = self._called
        ops = self._ops

        class Projection(nn.Module):
            def __init__(self, layer: Any) -> None:
                super().__init__()
                self.original = layer

            def __call__(self, x: Any) -> Any:
                if type(self.original) in (nn.Embedding, nn.QuantizedEmbedding):
                    return self.original(x)
                return self.as_linear(x)

            def as_linear(self, x: Any) -> Any:
                key = id(self.original)
                called.add(key)
                if observe is not None:
                    observe(self.original, ops[key], x)
                return project(self.original, ops[key], x)

        def swap(layer: Any) -> Any:
            return Projection(layer) if ops.get(id(layer)) in names else layer

        leaves = utils.tree_map(swap, self._leaves, is_leaf=nn.Module.is_module)
        try:
            self._model.update_modules(leaves)
            self._expected = {key for key, op in ops.items() if op in names}
            self.active = tuple(sorted(names))
            yield
        finally:
            self._model.update_modules(self._leaves)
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
