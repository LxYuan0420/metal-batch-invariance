"""Select fixed projections on one MLX-LM model without changing the global sampler."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib import import_module
from typing import Any

from mbi import invariant
from mbi.kernels.metal_ops import locked_matmul, padded_matmul
from mbi.kernels.quantized import DEFAULT_TILE_ROWS, TileRows, invariant_qmm, validate_qmm_format

PROJECTIONS = ("matmul", "qmm")
_ALTERNATIVES = {"solo_qmm": "qmm", "matmul_tile32": "matmul"}
MLX_ABLATIONS = (*PROJECTIONS, "moe", *_ALTERNATIVES, "unpad")
_QWEN3_MOE = "mlx_lm.models.qwen3_moe"
_SUPPORTED_MODELS = {
    "mlx_lm.models.llama",
    "mlx_lm.models.qwen2",
    "mlx_lm.models.qwen3",
    _QWEN3_MOE,
}


def parse_ops(spec: str, *, backend: str = "mlx-lm") -> tuple[str, ...]:
    """An empty tuple requests the backend defaults on the loaded model."""
    if spec == "all":
        return ()
    return validate_ops(tuple(name.strip() for name in spec.split(",")), backend=backend)


def validate_ops(names: tuple[str, ...], *, backend: str) -> tuple[str, ...]:
    """Canonicalize the named swaps supplied by the CLI or reported by the worker."""
    worker = (*PROJECTIONS, "paged_decode", "solo_qmm", "solo_paged")
    allowed = MLX_ABLATIONS if backend == "mlx-lm" else worker
    for name in names:
        if name in allowed:
            continue
        if name not in invariant.KNOWN_OPS and name not in MLX_ABLATIONS and name not in worker:
            raise ValueError(f"unknown operator {name!r}")
        raise ValueError(f"{name} has no {backend.upper()} replacement")
    if len(set(names)) != len(names):
        raise ValueError("duplicate operators in selection")
    if "solo_paged" in names and "paged_decode" in names:
        raise ValueError("choose one attention schedule: paged_decode or solo_paged")
    for alternative, default in _ALTERNATIVES.items():
        if alternative in names and default in names:
            raise ValueError(f"choose one projection schedule: {default} or {alternative}")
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
            mode=layer.mode,
        )
    elif op == "matmul_tile32":
        result = padded_matmul(rows, layer.weight.T, tile_rows=32)
    else:
        result = locked_matmul(rows, layer.weight.T)
    if "bias" in layer:
        result = result + layer.bias
    return result.reshape(*x.shape[:-1], layer.weight.shape[0])


def _ordered_experts(block: Any, x: Any) -> Any:
    """Run an unsharded Qwen3 MoE block with one row per selected expert."""
    mx = import_module("mlx.core")
    probabilities = mx.softmax(block.gate(x), axis=-1, precise=True)
    # MLX argsort is stable. Equal probabilities keep the lower expert ID first.
    ids = mx.argsort(-probabilities, axis=-1)[..., : block.top_k]
    scores = mx.take_along_axis(probabilities, ids, axis=-1)
    if block.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)

    # SwitchGLU changes to sorted grouped projections at 64 assignments.
    # Use its native unsorted projections until it exposes a fixed dispatch.
    experts = block.switch_mlp
    rows = x[..., None, None, :]
    hidden = experts.activation(experts.up_proj(rows, ids), experts.gate_proj(rows, ids))
    values = experts.down_proj(hidden, ids).squeeze(-2)
    return (values * scores[..., None]).sum(axis=-2).astype(values.dtype)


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
                "MLX-LM ablation supports Llama, Qwen2, Qwen3, Qwen3 MoE and dense Qwen3.5"
            )
        nn = import_module("mlx.nn")
        types = {nn.Linear: "matmul", nn.QuantizedLinear: "qmm"}
        if self.attention_module == _QWEN3_MOE:
            types[import_module(_QWEN3_MOE).Qwen3MoeSparseMoeBlock] = "moe"
        if model.args.tie_word_embeddings:
            types.update({nn.Embedding: "matmul", nn.QuantizedEmbedding: "qmm"})
        # Paged attention hides the original attention module after model load.
        # Hold its own bindings so shutdown never traverses the new wrapper tree.
        modules = dict(model.named_modules())
        self._bindings: list[tuple[Any, str, Any]] = []
        self._ops: dict[int, str] = {}
        for path, layer in modules.items():
            cls = type(layer)
            # A tied readout can still be eligible when all transformer projections
            # use a different primitive. BitLinear also creates a kernel on import.
            if f"{cls.__module__}.{cls.__name__}" in {
                "mlx.nn.layers.quantized.QQLinear",
                "mlx_lm.models.bitlinear_layers.BitLinear",
            }:
                raise ValueError(
                    f"{path} uses {cls.__name__}. Projection ablation requires "
                    "dense or weight-only MLX projections."
                )
            if cls in types:
                owner, _, key = path.rpartition(".")
                self._bindings.append((modules[owner], key, layer))
                self._ops[id(layer)] = types[cls]
        self.available = tuple(sorted(set(self._ops.values())))
        self.active: tuple[str, ...] = ()
        self._called: set[int] = set()
        self._expected: set[int] = set()

    def select(self, requested: tuple[str, ...]) -> tuple[str, ...]:
        """Default to projection leaves for callers that measure only matmul cost."""
        selected = requested or tuple(op for op in self.available if op in PROJECTIONS)
        self._schedules(selected)
        return selected

    def _schedules(self, selected: tuple[str, ...]) -> dict[str, str]:
        """Map each layer type to its selected implementation before replacing any layers."""
        schedules = {("matmul" if op == "matmul_tile32" else op): op for op in selected}
        if len(schedules) != len(selected):
            raise ValueError("choose one projection schedule per layer type")
        missing = schedules.keys() - self.available
        if missing or not selected:
            raise ValueError(f"no matching projection for {sorted(missing) or 'this model'}")
        mx = import_module("mlx.core")
        for _, _, layer in self._bindings:
            op = self._ops[id(layer)]
            if op not in schedules:
                continue
            if op == "moe":
                if layer.sharding_group is not None:
                    raise ValueError("moe requires unsharded Qwen3 experts")
                continue
            if op == "qmm":
                validate_qmm_format(layer.mode, layer.bits, layer.group_size)
                if layer.mode != "affine":
                    # Microfloat scales encode exponents, not the activation dtype.
                    continue
            dtype = layer.scales.dtype if op == "qmm" else layer.weight.dtype
            if dtype not in (mx.float16, mx.bfloat16):
                raise ValueError(f"{op} requires float16 or bfloat16, got {dtype}")
        return schedules

    @contextmanager
    def use(
        self,
        names: tuple[str, ...],
        *,
        observe: Callable[[Any, str, Any], None] | None = None,
        qmm_override: Callable[[Any, Any], Any] | None = None,
    ) -> Generator[None]:
        """Swap selected projections or expert blocks, leaving input lookups unchanged."""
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
        schedules = self._schedules(names)
        nn = import_module("mlx.nn")
        called = self._called
        ops = {key: schedules[op] for key, op in self._ops.items() if op in schedules}

        class RoutedExperts(nn.Module):
            def __init__(self, block: Any) -> None:
                super().__init__()
                self.original = block

            def __call__(self, x: Any) -> Any:
                called.add(id(self.original))
                return _ordered_experts(self.original, x)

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

        targets = [entry for entry in self._bindings if id(entry[2]) in ops]
        try:
            for owner, key, layer in targets:
                owner[key] = RoutedExperts(layer) if ops[id(layer)] == "moe" else Projection(layer)
            self._expected = set(ops)
            self.active = tuple(sorted(names))
            yield
        finally:
            for owner, key, layer in targets:
                owner[key] = layer
            self.active = ()
            called.clear()
            self._expected.clear()

    @contextmanager
    def generation(self) -> Generator[None]:
        """Count only this forward sequence, even when a prior attempt failed."""
        self._called.clear()
        yield
        self.check_generation()

    def check_generation(self) -> None:
        """Reject a bypassed replacement before recording a successful generation."""
        complete = self._called == self._expected
        self._called.clear()
        if invariant.is_enabled():
            raise RuntimeError("global invariant mode changed during projection ablation")
        if not complete:
            raise RuntimeError("generation did not call every selected projection")
