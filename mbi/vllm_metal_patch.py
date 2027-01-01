"""Worker-local replacements for the offline Metal backend.

vLLM resolves this worker path only for an enabled engine. A driver-side
registry cannot change dispatch in a separately spawned worker.
"""

from __future__ import annotations

from contextlib import ExitStack
from importlib import import_module
from typing import Any

from mbi.backends.mlx_unpad import SoloQMM
from mbi.invariant.ops import ProjectionPlan
from mbi.invariant.paged import _context, paged_scope
from mbi.invariant.support import supports_batch_invariance
from mbi.kernels.quantized import DEFAULT_TILE_ROWS, TileRows

MetalWorker = import_module("vllm_metal.v1.worker").MetalWorker

# One packed projection at batch 32. The same schedule must also handle solo.
_WORKER_TILE_ROWS: TileRows = 32


class _PackedQMM(SoloQMM):
    def project(self, layer: Any, x: Any) -> Any:
        """Use native shapes for the startup profile before the paged cache exists."""
        ctx = _context()
        if ctx is None:
            return self(layer, x)
        if ctx.cu_seqlens is None:
            raise ValueError("solo_qmm requires packed request boundaries")
        return self.packed(layer, x, ctx.cu_seqlens)


class InvariantWorker(MetalWorker):
    """Bind projections before the engine hides attention leaves in paged wrappers."""

    _operations: tuple[str, ...] = ()
    _bindings: ExitStack | None = None

    def load_model(self) -> None:
        super().load_model()
        supported, _ = supports_batch_invariance(self.vllm_config.model_config, None)
        if not supported:
            # The driver rejects these configurations or explicitly warns and runs stock.
            return
        config = self.vllm_config.additional_config
        # Missing selection means normal invariant mode. Decode alone must
        # leave every projection stock, even on a fully quantized model.
        selected = config.get("mbi_ops")
        decode = selected is None or "paged_decode" in selected
        prefill = config.get("mbi_fixed_prefill", False)
        if prefill and not decode:
            raise ValueError("fixed prefill requires fixed paged decode")
        solo_paged = "solo_paged" in (selected or ())
        projections = tuple(
            name for name in selected or () if name not in ("paged_decode", "solo_paged")
        )
        with ExitStack() as bindings:
            labels: tuple[str, ...] = ()
            if projections or selected is None:
                plan = ProjectionPlan(self.get_model())
                names = projections or plan.select(())
                # Older manifests used 16-row tiles for every projection.
                legacy = config.get("mbi_legacy_qmm", False)
                tile_rows = DEFAULT_TILE_ROWS if legacy else _WORKER_TILE_ROWS
                solo = _PackedQMM() if "solo_qmm" in names else None
                active = tuple("qmm" if op == "solo_qmm" else op for op in names)
                bindings.enter_context(
                    plan.bind(
                        active, qmm_tile_rows=tile_rows, qmm_override=solo.project if solo else None
                    )
                )
                qmm = "qmm" if legacy else f"qmm_tile{tile_rows}"
                labels = tuple(qmm if name == "qmm" else name for name in names)
            self._operations = (*labels, "paged_decode") if decode else labels
            if solo_paged:
                self._operations += ("solo_paged",)
            if prefill:
                self._operations += ("paged_prefill",)
            self._bindings = bindings.pop_all()

    def mbi_operations(self) -> tuple[str, ...]:
        """Report the effective worker bindings after the engine has built its cache."""
        if "paged_decode" in self._operations or "solo_paged" in self._operations:
            cache = self.model_runner.paged_attention_runtime.kv_cache
            if (
                cache.turboquant
                or cache.block_size not in (16, 32)
                or cache.head_dim not in (64, 128)
            ):
                raise ValueError(
                    "paged attention requires uncompressed KV, blocks 16/32 and heads 64/128"
                )
        return self._operations

    def execute_model(self, scheduler_output: Any) -> Any:
        solo = "solo_paged" in self._operations
        if not solo and "paged_decode" not in self._operations:
            return super().execute_model(scheduler_output)
        with paged_scope(include_prefill="paged_prefill" in self._operations, solo=solo):
            return super().execute_model(scheduler_output)

    def shutdown(self) -> None:
        try:
            if self._bindings is not None:
                self._bindings.close()
                self._bindings = None
                self._operations = ()
        finally:
            super().shutdown()
