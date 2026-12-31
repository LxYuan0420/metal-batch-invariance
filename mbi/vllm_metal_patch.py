"""Worker-local replacements for the offline Metal backend.

vLLM resolves this worker path only for an enabled engine. A driver-side
registry cannot change dispatch in a separately spawned worker.
"""

from __future__ import annotations

from contextlib import ExitStack
from importlib import import_module
from typing import Any

from mbi.invariant.ops import ProjectionPlan
from mbi.invariant.paged import paged_scope
from mbi.invariant.support import supports_batch_invariance
from mbi.kernels.quantized import DEFAULT_TILE_ROWS, TileRows

MetalWorker = import_module("vllm_metal.v1.worker").MetalWorker

# One packed projection at batch 32. The same schedule must also handle solo.
_WORKER_TILE_ROWS: TileRows = 32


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
        projections = tuple(name for name in selected or () if name != "paged_decode")
        with ExitStack() as bindings:
            labels: tuple[str, ...] = ()
            if projections or selected is None:
                plan = ProjectionPlan(self.get_model())
                names = projections or plan.select(())
                # Older manifests used 16-row tiles for every projection.
                legacy = config.get("mbi_legacy_qmm", False)
                tile_rows = DEFAULT_TILE_ROWS if legacy else _WORKER_TILE_ROWS
                bindings.enter_context(plan.bind(names, qmm_tile_rows=tile_rows))
                qmm = "qmm" if legacy else f"qmm_tile{tile_rows}"
                labels = tuple(qmm if name == "qmm" else name for name in names)
            self._operations = (*labels, "paged_decode") if decode else labels
            if prefill:
                self._operations += ("paged_prefill",)
            self._bindings = bindings.pop_all()

    def mbi_operations(self) -> tuple[str, ...]:
        """Report the effective worker bindings after the engine has built its cache."""
        if "paged_decode" in self._operations:
            metal = import_module("vllm_metal.metal")
            if not metal.paged_attention_capabilities(metal.get_ops())["decode_routing_metadata"]:
                raise ValueError("fixed decode requires native decode routing metadata")
            cache = self.model_runner.paged_attention_runtime.kv_cache
            if (
                cache.turboquant
                or cache.block_size not in (16, 32)
                or cache.head_dim not in (64, 128)
            ):
                raise ValueError(
                    "fixed decode requires uncompressed KV, blocks 16/32 and heads 64/128"
                )
        return self._operations

    def execute_model(self, scheduler_output: Any) -> Any:
        if "paged_decode" not in self._operations:
            return super().execute_model(scheduler_output)
        with paged_scope(include_prefill="paged_prefill" in self._operations):
            return super().execute_model(scheduler_output)

    def shutdown(self) -> None:
        try:
            if self._bindings is not None:
                self._bindings.close()
                self._bindings = None
                self._operations = ()
        finally:
            super().shutdown()
