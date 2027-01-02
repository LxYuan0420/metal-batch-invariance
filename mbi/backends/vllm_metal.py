"""Adapter for vLLM's offline LLM.generate.

The engine itself is not started in CI. What is checked here is the mapping
from a RequestOutput onto our Completion, and that generate asks for greedy
sampling with logprobs and prefix caching off.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from mbi import invariant
from mbi.backends.base import batch_size
from mbi.invariant.ops import validate_ops
from mbi.invariant.support import allow_unsupported, check_invariant_support
from mbi.manifest import EngineManifest, InvariantManifest
from mbi.types import Completion, Generation, Sampling, TokenLogprob

DEFAULT_MAX_NUM_SEQS = 64  # Largest batch in the standard sweep.
_LIMIT_ENV = {
    "MBI_VLLM_KV_CACHE_MEMORY_BYTES": "kv_cache_memory_bytes",
    "MBI_VLLM_MAX_MODEL_LEN": "max_model_len",
    "MBI_VLLM_MAX_NUM_BATCHED_TOKENS": "max_num_batched_tokens",
}


@dataclass(frozen=True)
class VllmLimits:
    """Explicit engine limits, retaining their original spelling for sweep identity."""

    env: tuple[tuple[str, str], ...]

    @classmethod
    def from_env(cls, source: Mapping[str, str]) -> VllmLimits:
        """Read the optional limits from the live environment or a recorded run."""
        return cls(tuple((key, source[key]) for key in _LIMIT_ENV if key in source))

    def engine_options(self) -> dict[str, int]:
        """Translate the configured positive integers into vLLM constructor options."""
        options: dict[str, int] = {}
        for key, raw in self.env:
            if not raw.isascii() or not raw.isdecimal() or int(raw) <= 0:
                raise ValueError(f"{key} must be a positive integer")
            options[_LIMIT_ENV[key]] = int(raw)
        return options

    def manifest_env(self, env: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
        """Record the limits supplied to this backend alongside the other runtime variables."""
        other = ((key, value) for key, value in env if key not in _LIMIT_ENV)
        return tuple(sorted((*other, *self.env)))


_WORKER = "mbi.vllm_metal_patch.InvariantWorker"
_RPC_TIMEOUT_SECONDS = 30  # Only query initialized workers, never wait for model loading.


@contextmanager
def _vllm_env() -> Generator[None]:
    """vLLM reads this flag as an integer at startup and in SamplingParams."""
    raw = os.environ.get(invariant.ENV_VAR)
    if raw in (None, "0", "1"):
        yield
        return
    os.environ[invariant.ENV_VAR] = "1" if invariant.env_requested() else "0"
    try:
        yield
    finally:
        os.environ[invariant.ENV_VAR] = raw


def worker_operators(swapped_ops: tuple[str, ...]) -> tuple[str, ...]:
    """Translate schedule-specific manifest labels to the operator axes of a sweep."""
    labels = (op.removeprefix("vllm_metal.") for op in swapped_ops if op.startswith("vllm_metal."))
    names = tuple("qmm" if op == "qmm_tile32" else op for op in labels)
    return validate_ops(names, backend="vllm-metal")


def _worker_operations(engine: Any) -> tuple[str, ...]:
    replies = engine.collective_rpc("mbi_operations", timeout=_RPC_TIMEOUT_SECONDS)
    if not replies or not replies[0] or any(row != replies[0] for row in replies):
        raise RuntimeError("invariant workers did not confirm the same active replacements")
    names = tuple(sorted(f"vllm_metal.{op}" for op in replies[0]))
    for name in names:
        print(f"Enabled {name}", file=sys.stderr)
    return names


class VllmMetalBackend:
    """Load vllm.LLM when preparing a sweep or generating directly.

    Prefix caching is requested off so a shared prefix does not change the kernel.
    worker_ops selects replacements only while invariant mode is active.
    This lets a paired benchmark open an unmodified stock engine as its control.
    """

    name = "vllm-metal"

    def __init__(
        self,
        model: str,
        *,
        max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
        legacy_qmm: bool = False,
        worker_ops: tuple[str, ...] = (),
        limits: VllmLimits | None = None,
    ) -> None:
        if not model:
            raise ValueError("vllm-metal requires a model id")
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
        if importlib.util.find_spec("vllm") is None:
            raise RuntimeError(
                "vllm is not installed. This backend is not run in CI; "
                "use it on a Mac with vllm-metal."
            )
        self.model = model
        self.max_num_seqs = max_num_seqs
        self._legacy_qmm = legacy_qmm
        self._worker_ops = validate_ops(worker_ops, backend="vllm-metal")
        self._checked_override: bool | None = None
        self._operations: tuple[str, ...] = ()
        self.limits = VllmLimits.from_env(os.environ) if limits is None else limits
        self._llm: Any = None  # The optional engine is imported only on this backend.
        self._params_cls: Callable[..., object]

    def prepare(self, batch_size: int, sampling: Sampling) -> None:
        """Start the engine and check that it can admit this sweep."""
        _check_capacity(batch_size, "max_num_seqs", self.max_num_seqs)
        config = self._engine().llm_engine.vllm_config
        scheduler = config.scheduler_config
        active, tokens = _admission_limits(scheduler)
        _check_capacity(batch_size, "max_num_seqs", scheduler.max_num_seqs)
        _check_capacity(batch_size, "max_num_active_seqs", active)
        _check_capacity(batch_size, "max_num_scheduled_tokens", tokens)
        max_logprobs = config.model_config.max_logprobs
        if max_logprobs >= 0 and sampling.top_logprobs > max_logprobs:
            raise ValueError(
                f"requested {sampling.top_logprobs} logprobs exceeds max_logprobs={max_logprobs}"
            )

    @_vllm_env()
    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        self.prepare(batch_size(prompts), sampling)
        params = self._params_cls(
            temperature=sampling.temperature,
            max_tokens=sampling.max_tokens,
            logprobs=sampling.top_logprobs,
            seed=sampling.seed,
        )
        outputs = _invoke_generate(self._llm, prompts, params)
        return tuple(completion_from_output(output) for output in outputs)

    def close(self) -> None:
        # Shutdown can fail after the worker has already released resources.
        engine, self._llm = self._llm, None
        self._operations = ()
        self._checked_override = None
        if engine is not None:
            engine.llm_engine.engine_core.shutdown()

    def invariant_manifest(self) -> InvariantManifest:
        """Record only replacements confirmed by this engine's workers."""
        if invariant.is_enabled():
            self._engine()
            return InvariantManifest(True, self._operations)
        return InvariantManifest()

    def engine_manifest(self, records: Sequence[Generation], sampling: Sampling) -> EngineManifest:
        """Capture resolved engine settings and count short top-k steps in saved target rows."""
        config = self._engine().llm_engine.vllm_config
        scheduler = config.scheduler_config
        active, tokens = _admission_limits(scheduler)
        short = sum(
            len(step) < sampling.top_logprobs
            for row in records
            for step in row.completion.top_logprobs
        )
        return EngineManifest(
            model=config.model_config.model,
            dtype=str(config.model_config.dtype),
            max_model_len=config.model_config.max_model_len,
            max_num_seqs=scheduler.max_num_seqs,
            max_num_active_seqs=active,
            max_num_batched_tokens=scheduler.max_num_batched_tokens,
            max_num_scheduled_tokens=tokens,
            logprobs_mode=config.model_config.logprobs_mode,
            enable_chunked_prefill=scheduler.enable_chunked_prefill,
            enable_prefix_caching=config.cache_config.enable_prefix_caching,
            notes=(
                f"{short} target token steps returned fewer than {sampling.top_logprobs} "
                "requested top logprobs.",
            )
            if short
            else (),
        )

    @_vllm_env()
    def _engine(self) -> Any:
        override = allow_unsupported() if invariant.is_enabled() else None
        if self._llm is not None and (override is None) != (self._checked_override is None):
            # A worker's model bindings live until shutdown. Change modes with a fresh engine.
            self.close()
        if self._llm is None:
            limits = self.limits.engine_options()
            llm_cls, self._params_cls = _vllm_symbols()
            self._llm, self._operations = _open_engine(
                llm_cls,
                self.model,
                max_num_seqs=self.max_num_seqs,
                legacy_qmm=self._legacy_qmm,
                worker_ops=self._worker_ops if invariant.is_enabled() else (),
                enable_prefix_caching=False,
                **limits,
            )
        elif override is not None and override != self._checked_override:
            # Python callers can enter a new scope or revoke a previous opt-in.
            check_invariant_support(self._llm.llm_engine.vllm_config.model_config)
        self._checked_override = override
        return self._llm


def _open_engine(
    factory: Callable[..., Any],
    model: str,
    *,
    max_num_seqs: int,
    legacy_qmm: bool = False,
    worker_ops: tuple[str, ...] = (),
    enable_prefix_caching: bool = False,
    **options: Any,
) -> tuple[Any, tuple[str, ...]]:
    """Start the engine and verify its prefix policy and worker bindings."""
    enabled = invariant.is_enabled()
    if enabled:
        if (
            os.environ.get("VLLM_METAL_BACKEND") == "mps"
            or os.environ.get("VLLM_MLX_DEVICE") == "cpu"
        ):
            raise ValueError("invariant vLLM-Metal requires the MLX GPU backend")
        options["worker_cls"] = _WORKER
        if legacy_qmm or worker_ops:
            additional = options.setdefault("additional_config", {})
            if legacy_qmm:
                additional["mbi_legacy_qmm"] = True
            if worker_ops:
                additional["mbi_ops"] = list(worker_ops)
    engine = factory(
        model=model,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=enable_prefix_caching,
        **options,
    )
    with ExitStack() as cleanup:
        cleanup.callback(engine.llm_engine.engine_core.shutdown)
        config = engine.llm_engine.vllm_config
        if config.cache_config.enable_prefix_caching != enable_prefix_caching:
            action = "disabled" if enable_prefix_caching else "enabled"
            raise RuntimeError(f"vLLM {action} prefix caching against the requested policy")
        operations = ()
        if enabled and check_invariant_support(config.model_config):
            operations = _worker_operations(engine)
        if worker_ops and worker_operators(operations) != worker_ops:
            raise RuntimeError(f"worker did not activate {worker_ops}, got {operations}")
        cleanup.pop_all()
    return engine, operations


def _check_capacity(size: int, name: str, limit: int) -> None:
    if size > limit:
        raise ValueError(f"batch size {size} exceeds {name}={limit}")


def _admission_limits(scheduler: Any) -> tuple[int, int]:
    # vLLM 0.30 has no active-sequence override. An unset override inherits
    # the corresponding model-runner budget on both old and new engines.
    active = getattr(scheduler, "max_num_active_seqs", None)
    tokens = getattr(scheduler, "max_num_scheduled_tokens", None)
    return (
        scheduler.max_num_seqs if active is None else active,
        scheduler.max_num_batched_tokens if tokens is None else tokens,
    )


def _check_uncached(output: object) -> None:
    if getattr(output, "num_cached_tokens", 0):
        raise ValueError("vLLM returned cached prompt tokens with prefix caching disabled")


def completion_from_output(output: object) -> Completion:
    _check_uncached(output)
    return parse_completion(output)


def parse_completion(output: object) -> Completion:
    """Parse the greedy choice after the caller verifies the expected prefix-cache use."""
    choices = getattr(output, "outputs", None)
    if not isinstance(choices, list) or not choices:
        raise ValueError("vLLM request has no completion")
    choice = choices[0]
    token_ids = tuple(_as_int(token) for token in _token_ids(choice))
    steps = _logprob_steps(choice)
    chosen: list[float] = []
    top: list[tuple[TokenLogprob, ...]] = []
    if len(steps) != len(token_ids):
        raise ValueError(f"vLLM returned {len(steps)} logprob steps for {len(token_ids)} tokens")
    for index, (token_id, mapping) in enumerate(zip(token_ids, steps, strict=True)):
        if not isinstance(mapping, Mapping) or token_id not in mapping:
            raise ValueError(f"missing chosen logprob for token {token_id} at step {index}")
        items: list[TokenLogprob] = []
        for tid, entry in sorted(mapping.items(), key=_token_key):
            logprob = _logprob_of(entry)
            if logprob == -math.inf and tid != token_id:
                continue  # The Metal sampler pads unavailable alternatives with -inf.
            if not math.isfinite(logprob):
                raise ValueError(f"non-finite logprob for token {tid} at step {index}")
            items.append(TokenLogprob(_as_int(tid), logprob))
            if tid == token_id:
                chosen.append(logprob)
        top.append(tuple(items))
    text = getattr(choice, "text", "")
    return Completion(token_ids, tuple(chosen), tuple(top), str(text))


def _token_ids(choice: object) -> list[int] | tuple[int, ...]:
    raw = getattr(choice, "token_ids", None)
    if isinstance(raw, list | tuple):
        return raw
    raise ValueError("vLLM completion has no token_ids")


def _logprob_steps(choice: object) -> Sequence[object]:
    raw = getattr(choice, "logprobs", None)
    if raw is None:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        raise ValueError("vLLM logprobs are not a sequence")
    return raw


def _token_key(item: tuple[int, object]) -> int:
    return _as_int(item[0])


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("token id is not an int")
    return value


def _logprob_of(entry: object) -> float:
    return _as_float(getattr(entry, "logprob", None))


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("logprob is not a float")
    return float(value)


def _vllm_symbols() -> tuple[Callable[..., Any], Callable[..., object]]:
    """Resolve the engine only if vLLM selected the Metal plugin."""
    module = importlib.import_module("vllm")
    # MetalPlatform also advertises device_type="cpu". Check the plugin itself.
    platform = importlib.import_module("vllm.platforms").current_platform
    message = (
        f"vLLM selected {type(platform).__name__}, expected MetalPlatform. "
        "Check the vllm-metal installation and ensure VLLM_PLUGINS allows metal."
    )
    try:
        plugin = importlib.import_module("vllm_metal.platform")
    except ModuleNotFoundError as exc:
        if exc.name not in {"vllm_metal", "vllm_metal.platform"}:
            raise
        raise RuntimeError(message) from exc
    if not isinstance(platform, plugin.MetalPlatform):
        raise RuntimeError(message)
    llm_cls = getattr(module, "LLM", None)
    params_cls = getattr(module, "SamplingParams", None)
    if not callable(llm_cls) or not callable(params_cls):
        raise RuntimeError("vllm is installed but LLM or SamplingParams is missing")
    return llm_cls, params_cls


def _invoke_generate(engine: object, prompts: list[str], params: object) -> list[object]:
    generate = getattr(engine, "generate", None)
    if not callable(generate):
        raise RuntimeError("vLLM engine has no generate")
    outputs = generate(prompts, params, use_tqdm=False)
    if not isinstance(outputs, list):
        raise RuntimeError("vLLM generate did not return a list")
    return outputs
