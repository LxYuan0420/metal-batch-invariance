"""Observe the last real prompt token in a native paged prefill on one Metal worker."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from mbi.backends.vllm_metal import (
    VllmLimits,
    _check_uncached,
    _open_engine,
    _vllm_env,
    _vllm_symbols,
)
from mbi.bisect import LayerActivation
from mbi.hooks import find_layers, observe_layer_outputs
from mbi.metal_probe import metal_status

_TRACE_ENV = "MBI_VLLM_TRACE_LAYERS"
_RPC_TIMEOUT_SECONDS = 60
_EXTENSION = "mbi.engine_bisect.LayerTraceWorker"


class _Prefill(Protocol):
    req_id: str
    prompt_len: int | None
    token_ids: Sequence[int]


class _Trace(TypedDict):
    request_id: str
    prompt_tokens: int
    scheduled_requests: int
    scheduled_slot: int
    layers: tuple[tuple[float, ...], ...]


class _Recorder:
    """Select the marked request's last chunk in the packed native forward."""

    def __init__(self, runner: Any, request_id: str) -> None:
        self.runner = runner
        self.request_id = request_id
        self.original = runner._start_paged_forward
        self.result: _Trace | None = None

    def forward(
        self,
        batch: Any,
        prefill_reqs: Sequence[_Prefill],
        decode_reqs: Sequence[Any],
        scheduler_output: Any,
    ) -> None:
        def submit() -> None:
            self.original(batch, prefill_reqs, decode_reqs, scheduler_output)

        # v0.34 packs decode rows first, followed by each prefill chunk in order.
        # Counting from the tail also handles multi-token decode segments.
        position = -1
        size = len(prefill_reqs) + len(decode_reqs)
        for offset, request in enumerate(reversed(prefill_reqs), start=1):
            if request.req_id == self.request_id and request.prompt_len is not None:
                if self.result is not None:
                    raise RuntimeError("engine bisect observed a second final probe prefill")
                values = _packed_vectors(self.runner._forward_model, submit, position)
                self.result = {
                    "request_id": request.req_id,
                    "prompt_tokens": request.prompt_len,
                    "scheduled_requests": size,
                    "scheduled_slot": size - offset,
                    "layers": values,
                }
                return
            position -= len(request.token_ids)
        submit()


def _packed_vectors(
    model: Any, submit: Callable[[], None], position: int
) -> tuple[tuple[float, ...], ...]:
    _, layers = find_layers(model)

    def select(output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.ndim != 3 or hidden.shape[0] != 1:
            raise ValueError(
                f"expected packed hidden states [1, tokens, width], got {hidden.shape}"
            )
        return hidden[0, position]

    rows = observe_layer_outputs(layers, submit, select)
    # The native forward submitted its graph before any host transfer.
    return tuple(tuple(row.tolist()) for row in rows)


@contextmanager
def _observe_runner(runner: Any, request_id: str) -> Generator[_Recorder, None, None]:
    """Patch only this runner and restore even an existing instance-level override."""
    missing = object()
    original = vars(runner).get("_start_paged_forward", missing)
    recorder = _Recorder(runner, request_id)
    # The engine can drop this bridge when it exposes packed per-request layer outputs.
    runner._start_paged_forward = recorder.forward
    try:
        yield recorder
    finally:
        if original is missing:
            del runner._start_paged_forward
        else:
            runner._start_paged_forward = original


class LayerTraceWorker:
    """Named worker RPCs used only by the dedicated bisect engine."""

    if TYPE_CHECKING:
        model_runner: Any

    def mbi_begin_layer_trace(self, request_id: str) -> None:
        if "_mbi_trace_scope" in vars(self):
            raise RuntimeError("engine layer trace is already active")
        scope = _observe_runner(self.model_runner, request_id)
        self._mbi_recorder = scope.__enter__()
        self._mbi_trace_scope = scope

    def mbi_end_layer_trace(self) -> _Trace | None:
        result = self._mbi_recorder.result
        self._mbi_trace_scope.__exit__(None, None, None)
        del self._mbi_recorder, self._mbi_trace_scope
        return result


@contextmanager
def _hold_scheduler(engine: Any) -> Generator[None, None, None]:
    """Queue the whole cohort before vLLM admits the first request to a forward."""
    # vLLM level zero suspends only scheduling. Model weights and KV stay resident.
    engine.sleep(level=0, mode="keep")
    try:
        yield
    finally:
        if not engine.wake_up(tags=["scheduling"]):
            raise RuntimeError("engine bisect could not resume scheduling")


@contextmanager
def _worker_trace(engine: Any, request_id: str) -> Generator[list[_Trace | None], None, None]:
    snapshots: list[_Trace | None] = []
    engine.collective_rpc("mbi_begin_layer_trace", args=(request_id,), timeout=_RPC_TIMEOUT_SECONDS)
    try:
        yield snapshots
    finally:
        snapshots.extend(engine.collective_rpc("mbi_end_layer_trace", timeout=_RPC_TIMEOUT_SECONDS))


def _capture(
    engine: Any, params_factory: Callable[..., Any], prompts: Sequence[str], slot: int
) -> tuple[_Trace, tuple[int, ...]]:
    params = params_factory(temperature=0, max_tokens=1, seed=0)
    with ExitStack() as scope:
        with _hold_scheduler(engine):
            ids = engine.enqueue(list(prompts), params, use_tqdm=False)
            snapshots = scope.enter_context(_worker_trace(engine, ids[slot]))
        outputs = engine.wait_for_completion(use_tqdm=False)
    if len(snapshots) != 1 or snapshots[0] is None:
        raise RuntimeError("engine bisect requires one worker that ran the probe's final prefill")
    trace: _Trace = snapshots[0]
    if len(outputs) != len(prompts) or trace["request_id"] != ids[slot]:
        raise RuntimeError("engine bisect captured a different request from the enqueued probe")
    if trace["scheduled_requests"] != len(prompts):
        raise RuntimeError(
            f"requested {len(prompts)} concurrent rows, but the probe's native forward contained "
            f"{trace['scheduled_requests']}"
        )
    if trace["scheduled_slot"] != slot:
        raise RuntimeError(
            f"requested probe slot {slot}, but the native forward placed it at "
            f"{trace['scheduled_slot']}"
        )
    for output in outputs:
        _check_uncached(output)
    probe = outputs[slot]
    # The offline API assigns numeric external IDs. enqueue() can append a random suffix.
    if probe.request_id != ids[slot].partition("-")[0]:
        raise RuntimeError("completed request ID does not match the native probe")
    raw_ids = probe.prompt_token_ids
    if raw_ids is None:
        raise RuntimeError("engine bisect requires prompt token IDs in the completed output")
    prompt_ids = tuple(raw_ids)
    if len(prompt_ids) != trace["prompt_tokens"]:
        raise RuntimeError("engine trace and completed request disagree on the prompt length")
    return trace, prompt_ids


@_vllm_env()
def capture_engine_blocks(
    model: str, prompts: Sequence[str], *, slot: int
) -> tuple[tuple[LayerActivation, ...], tuple[LayerActivation, ...], tuple[int, ...]]:
    """Compare solo and batched native prefill with prefix caching off and one generated token."""
    if os.environ.get(_TRACE_ENV) != "1":
        raise ValueError(f"set {_TRACE_ENV}=1 to enable the native worker layer trace")
    if not 0 <= slot < len(prompts):
        raise ValueError("slot is outside the prompt rows")
    if find_spec("vllm_metal") is None:
        raise RuntimeError("engine bisect requires the vllm-metal plugin")
    available, reason = metal_status()
    if not available:
        raise RuntimeError(f"engine bisect requires Metal: {reason}")
    options: dict[str, Any] = {
        "worker_extension_cls": _EXTENSION,
        **VllmLimits.from_env(os.environ).engine_options(),
    }
    try:
        llm_cls, params_cls = _vllm_symbols()
    except ImportError as exc:
        raise RuntimeError("engine bisect requires vLLM and the vllm-metal plugin") from exc

    engine, _ = _open_engine(llm_cls, model, max_num_seqs=len(prompts), **options)
    try:
        solo, solo_tokens = _capture(engine, params_cls, [prompts[slot]], 0)
        batched, batched_tokens = _capture(engine, params_cls, prompts, slot)
    finally:
        engine.llm_engine.engine_core.shutdown()
    if solo_tokens != batched_tokens:
        raise RuntimeError("the solo and batched probe have different input token IDs")

    def activations(trace: _Trace) -> tuple[LayerActivation, ...]:
        return tuple(
            LayerActivation(f"layer.{index}", index, tuple(vector))
            for index, vector in enumerate(trace["layers"])
        )

    return activations(solo), activations(batched), solo_tokens
