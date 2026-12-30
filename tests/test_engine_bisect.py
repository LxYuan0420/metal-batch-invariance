"""Exercise the native packed-row selection and worker RPC lifecycle on CPU."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi.cli import main
from mbi.engine_bisect import LayerTraceWorker, _capture, _observe_runner


@dataclass
class Params:
    temperature: float
    max_tokens: int
    seed: int


@dataclass
class Prefill:
    req_id: str
    token_ids: list[int]
    prompt_len: int | None


class Block:
    def __init__(self, bias: int) -> None:
        self.bias = bias

    def __call__(self, hidden: np.ndarray) -> np.ndarray:
        return hidden + self.bias


class InheritedBlock(Block):
    pass


class Runner:
    def __init__(self) -> None:
        self._forward_model = SimpleNamespace(layers=[InheritedBlock(1), Block(4)])
        self.outputs: list[list[float]] = []

    def _start_paged_forward(
        self, batch: object, prefills: list[Prefill], decodes: list[list[int]], schedule: object
    ) -> None:
        tokens = [token for segment in decodes for token in segment]
        tokens.extend(token for request in prefills for token in request.token_ids)
        hidden = np.array(tokens, dtype=np.float32).reshape(1, -1, 1)
        for layer in self._forward_model.layers:
            hidden = layer(hidden)
        self.outputs.append(hidden.ravel().tolist())


def test_final_chunk_uses_last_packed_token_with_a_decode_prefix() -> None:
    runner = Runner()
    with _observe_runner(runner, "id-a") as capture:
        runner._start_paged_forward(None, [Prefill("id-a", [2, 3], None)], [], None)
        assert capture.result is None
        prefills = [
            Prefill("id-b", [8, 6], 2),
            Prefill("id-a", [7, 11], 4),
            Prefill("id-c", [17], 1),
        ]
        runner._start_paged_forward(None, prefills, [[23, 29, 31]], None)
    assert capture.result == {
        "request_id": "id-a",
        "prompt_tokens": 4,
        "scheduled_requests": 4,
        "scheduled_slot": 2,
        "layers": ((12.0,), (16.0,)),
    }
    assert runner.outputs[-1] == [28, 34, 36, 13, 11, 12, 16, 22]
    assert "_start_paged_forward" not in vars(runner)
    assert "__call__" not in vars(InheritedBlock)


class LocalWorker(LayerTraceWorker):
    def __init__(self) -> None:
        self.model_runner = Runner()


class Transport:
    """A synchronous engine can run immediately after its scheduler is released."""

    def __init__(self) -> None:
        self.worker = LocalWorker()
        cache = SimpleNamespace(enable_prefix_caching=False)
        self.llm_engine = SimpleNamespace(
            engine_core=self, vllm_config=SimpleNamespace(cache_config=cache)
        )
        self.request_ids: list[str] = []
        self.tokens: list[list[int]] = []
        self.fail = False
        self.split = False
        self.reorder = False
        self.wrong_id = False
        self.wrong_output = False
        self.cached_filler = False
        self.held = False
        self.closed = False

    def shutdown(self) -> None:
        self.closed = True

    def collective_rpc(self, name: str, *, args: tuple[Any, ...] = (), timeout: int) -> list[Any]:
        result = getattr(self.worker, name)(*args)
        if name == "mbi_end_layer_trace" and self.wrong_id:
            result["request_id"] = "another-request"
        return [result]

    def sleep(self, *, level: int, mode: str) -> None:
        assert level == 0 and mode == "keep" and not self.held
        self.held = True

    def wake_up(self, *, tags: list[str]) -> bool:
        assert tags == ["scheduling"] and self.held
        self.held = False
        chunks = [
            Prefill(id_, tokens, len(tokens))
            for id_, tokens in zip(self.request_ids, self.tokens, strict=True)
        ]
        if self.reorder:
            chunks.reverse()
        self.worker.model_runner._start_paged_forward(
            None, chunks[1:] if self.split else chunks, [], None
        )
        return True

    def enqueue(self, prompts: list[str], params: Params, *, use_tqdm: bool) -> list[str]:
        assert self.held
        self.request_ids = [f"{i}-c1b7af24" for i in range(len(prompts))]
        self.tokens = [[len(prompt), len(prompt) + 1] for prompt in prompts]
        return self.request_ids

    def wait_for_completion(self, *, use_tqdm: bool) -> list[object]:
        assert not self.held
        if self.fail:
            raise RuntimeError("engine stopped")
        return [
            SimpleNamespace(
                request_id="99" if self.wrong_output else str(i),
                prompt_token_ids=tokens,
                num_cached_tokens=int(self.cached_filler and i == 0),
            )
            for i, tokens in enumerate(self.tokens)
        ]


def test_captures_only_the_chosen_request_even_with_identical_prompt_text() -> None:
    transport = Transport()
    result, tokens = _capture(transport, Params, ["same", "same"], 1)
    assert tokens == (4, 5)
    assert result["request_id"] == "1-c1b7af24"
    assert result["layers"] == ((6,), (10,))
    assert vars(transport.worker).keys() == {"model_runner"}


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("fail", "engine stopped"),
        ("split", "contained 1"),
        ("wrong_id", "different request"),
        ("wrong_output", "completed request ID"),
        ("reorder", "placed it at 0"),
    ],
)
def test_failed_or_misidentified_capture_restores_worker(setting: str, message: str) -> None:
    transport = Transport()
    setattr(transport, setting, True)
    runner = transport.worker.model_runner
    bound = runner._start_paged_forward
    runner._start_paged_forward = bound
    with pytest.raises(RuntimeError, match=message):
        _capture(transport, Params, ["first", "target"], 1)
    assert vars(runner)["_start_paged_forward"] is bound
    assert vars(transport.worker).keys() == {"model_runner"}


def test_cached_filler_rejects_the_comparison() -> None:
    transport = Transport()
    transport.cached_filler = True
    with pytest.raises(ValueError, match="cached prompt tokens"):
        _capture(transport, Params, ["filler", "target"], 1)


@pytest.mark.parametrize(("prompts", "slot"), [([], 0), (["target"], -1), (["target"], 1)])
def test_invalid_slot_fails_before_engine_start(
    prompts: list[str], slot: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mbi.engine_bisect import capture_engine_blocks

    monkeypatch.setenv("MBI_VLLM_TRACE_LAYERS", "1")
    with pytest.raises(ValueError, match="slot is outside"):
        capture_engine_blocks("unused", prompts, slot=slot)


def test_worker_is_disarmed_if_resume_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = Transport()
    monkeypatch.setattr(transport, "wake_up", lambda *, tags: False)
    with pytest.raises(RuntimeError, match="could not resume scheduling"):
        _capture(transport, Params, ["target"], 0)
    assert vars(transport.worker).keys() == {"model_runner"}
    assert "_start_paged_forward" not in vars(transport.worker.model_runner)


def test_engine_bisect_cli_requires_a_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "trace.json"
    assert main(["bisect", "--backend", "vllm-metal", "--out", str(out)]) == 2
    assert "requires --model" in capsys.readouterr().err
    assert not out.exists()


def test_engine_bisect_defaults_to_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MBI_VLLM_TRACE_LAYERS", raising=False)
    out = tmp_path / "trace.json"
    assert (
        main(["bisect", "--backend", "vllm-metal", "--model", "local-model", "--out", str(out)])
        == 2
    )
    assert "MBI_VLLM_TRACE_LAYERS=1" in capsys.readouterr().err
    assert not out.exists()


def test_cli_drives_solo_and_grouped_traces_and_closes_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mbi import engine_bisect
    from mbi.prompts import load_prompts, repo_prompts_path

    transport = Transport()

    def open_engine(**options: Any) -> Any:
        assert options["enable_prefix_caching"] is False
        assert options["max_num_seqs"] == 3
        assert options["worker_extension_cls"] == "mbi.engine_bisect.LayerTraceWorker"
        assert options["max_model_len"] == 2112
        assert options["kv_cache_memory_bytes"] == 2 * 1024**3
        assert options["max_num_batched_tokens"] == 8192
        return transport

    monkeypatch.setenv("MBI_VLLM_TRACE_LAYERS", "1")
    monkeypatch.setenv("MBI_VLLM_MAX_MODEL_LEN", "2112")
    monkeypatch.setenv("MBI_VLLM_KV_CACHE_MEMORY_BYTES", str(2 * 1024**3))
    monkeypatch.setenv("MBI_VLLM_MAX_NUM_BATCHED_TOKENS", "8192")
    monkeypatch.setattr(engine_bisect, "find_spec", lambda _: object())
    monkeypatch.setattr(engine_bisect, "metal_status", lambda: (True, "test transport"))
    monkeypatch.setattr(engine_bisect, "_vllm_symbols", lambda: (open_engine, Params))
    out = tmp_path / "trace.json"
    assert (
        main(
            [
                "bisect",
                "--backend",
                "vllm-metal",
                "--model",
                "local-checkpoint",
                "--batch-size",
                "3",
                "--slot",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_bytes())
    length = len(load_prompts(repo_prompts_path())[0].text)
    encoded = f"[{length},{length + 1}]".encode("ascii")
    assert result["backend"] == "vllm-metal" and result["first_layer"] is None
    assert (
        result["prompt_tokens"] == 2
        and result["prompt_token_ids_sha256"] == hashlib.sha256(encoded).hexdigest()
    )
    assert transport.closed
