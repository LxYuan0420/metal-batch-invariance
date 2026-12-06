"""Adapter for vLLM's offline LLM.generate.

The engine itself is not started in CI. What is checked here is the mapping
from a RequestOutput onto our Completion, and that generate asks for greedy
sampling with logprobs and prefix caching off.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable

from mbi.types import Completion, Sampling, TokenLogprob


class VllmMetalBackend:
    """Build vllm.LLM on the first generate call.

    max_num_seqs is raised to the prompt count so the rows can share a step.
    Prefix caching is requested off so a shared prefix does not change the kernel.
    This class has not been executed against a real vllm-metal engine.
    """

    name = "vllm-metal"

    def __init__(self, model: str, *, max_num_seqs: int = 64) -> None:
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
        self._llm: object | None = None

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        engine = self._engine(max(self.max_num_seqs, len(prompts)))
        params = _sampling_params(sampling)
        outputs = _invoke_generate(engine, prompts, params)
        return tuple(completion_from_output(output) for output in outputs)

    def close(self) -> None:
        self._llm = None

    def _engine(self, max_num_seqs: int) -> object:
        if self._llm is not None:
            return self._llm
        llm_cls, _params_cls = _vllm_symbols()
        self._llm = llm_cls(
            model=self.model,
            max_num_seqs=max_num_seqs,
            enable_prefix_caching=False,
        )
        return self._llm


def completion_from_output(output: object) -> Completion:
    choices = getattr(output, "outputs", None)
    if not isinstance(choices, list) or not choices:
        raise ValueError("vLLM request has no completion")
    choice = choices[0]
    token_ids = tuple(_as_int(token) for token in _token_ids(choice))
    steps = _logprob_steps(choice)
    chosen: list[float] = []
    top: list[tuple[TokenLogprob, ...]] = []
    for index, token_id in enumerate(token_ids):
        mapping = steps[index] if index < len(steps) else {}
        items = tuple(
            TokenLogprob(_as_int(tid), _logprob_of(entry))
            for tid, entry in sorted(mapping.items(), key=_token_key)
        )
        picked = mapping.get(token_id)
        chosen.append(_logprob_of(picked) if picked is not None else 0.0)
        top.append(items)
    text = getattr(choice, "text", "")
    return Completion(token_ids, tuple(chosen), tuple(top), str(text))


def _token_ids(choice: object) -> list[int] | tuple[int, ...]:
    raw = getattr(choice, "token_ids", None)
    if isinstance(raw, list | tuple):
        return raw
    raise ValueError("vLLM completion has no token_ids")


def _logprob_steps(choice: object) -> list[dict[int, object]]:
    raw = getattr(choice, "logprobs", None)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("vLLM logprobs are not a list")
    steps: list[dict[int, object]] = []
    for step in raw:
        if step is None:
            steps.append({})
            continue
        if not isinstance(step, dict):
            raise ValueError("vLLM logprob step is not a map")
        steps.append(step)
    return steps


def _token_key(item: tuple[int, object]) -> int:
    return item[0]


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


def _vllm_symbols() -> tuple[Callable[..., object], Callable[..., object]]:
    module = importlib.import_module("vllm")
    llm_cls = getattr(module, "LLM", None)
    params_cls = getattr(module, "SamplingParams", None)
    if not callable(llm_cls) or not callable(params_cls):
        raise RuntimeError("vllm is installed but LLM or SamplingParams is missing")
    return llm_cls, params_cls


def _sampling_params(sampling: Sampling) -> object:
    _llm_cls, params_cls = _vllm_symbols()
    return params_cls(
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        logprobs=sampling.top_logprobs,
        seed=sampling.seed,
    )


def _invoke_generate(engine: object, prompts: list[str], params: object) -> list[object]:
    generate = getattr(engine, "generate", None)
    if not callable(generate):
        raise RuntimeError("vLLM engine has no generate")
    outputs = generate(prompts, params, use_tqdm=False)
    if not isinstance(outputs, list):
        raise RuntimeError("vLLM generate did not return a list")
    return outputs
