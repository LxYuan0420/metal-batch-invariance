import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from mbi.backends import vllm_metal
from mbi.backends.vllm_metal import VllmMetalBackend, completion_from_output
from mbi.cli import main
from mbi.store import read_run
from mbi.types import Sampling


class _Entry:
    def __init__(self, logprob: float) -> None:
        self.logprob = logprob


class _Choice:
    def __init__(self) -> None:
        self.token_ids = [3, 4]
        self.text = "ok"
        self.logprobs = (
            {3: _Entry(-0.1), 9: _Entry(-1.0)},
            {4: _Entry(-0.25), 0: _Entry(float("-inf"))},
        )


class _Output:
    def __init__(self) -> None:
        self.outputs = [_Choice()]


def test_completion_reads_the_sampled_logprob() -> None:
    row = completion_from_output(_Output())
    assert row.token_ids == (3, 4)
    assert row.chosen_logprobs[0] == pytest.approx(-0.1)
    assert row.chosen_logprobs[1] == -0.25
    assert row.top_logprobs[0][0].token_id == 3
    assert [entry.token_id for entry in row.top_logprobs[1]] == [4]
    assert row.text == "ok"
    with pytest.raises(ValueError):
        completion_from_output(object())


@pytest.mark.parametrize(
    ("logprobs", "error"),
    [
        (None, "0 logprob steps for 2 tokens"),
        ([{3: _Entry(-0.1)}], "1 logprob steps for 2 tokens"),
        ([{3: _Entry(-0.1)}, None], "chosen logprob for token 4 at step 1"),
        ([{3: _Entry(-0.1)}, {9: _Entry(-0.5)}], "chosen logprob for token 4 at step 1"),
        ([{3: _Entry(float("-inf"))}, {4: _Entry(-0.1)}], "non-finite logprob for token 3"),
        ([{3: _Entry(-0.1), 9: _Entry(float("nan"))}, {4: _Entry(0)}], "non-finite logprob"),
    ],
)
def test_missing_chosen_measurement_fails(logprobs: object, error: str) -> None:
    choice = SimpleNamespace(token_ids=[3, 4], logprobs=logprobs)
    with pytest.raises(ValueError, match=error):
        completion_from_output(SimpleNamespace(outputs=[choice]))


def test_missing_vllm_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        VllmMetalBackend("toy")
    with pytest.raises(ValueError):
        VllmMetalBackend("")


@dataclass
class _EngineCalls:
    constructors: list[dict[str, object]] = field(default_factory=list)
    calls: list[tuple[list[str], dict[str, object], bool]] = field(default_factory=list)
    prefix_caching: bool = False
    scheduler: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=128, enable_chunked_prefill=True
        )
    )


@pytest.fixture
def stub_engine(monkeypatch: pytest.MonkeyPatch) -> _EngineCalls:
    seen = _EngineCalls()

    class Params:
        def __init__(self, **kwargs: object) -> None:
            self.values = kwargs

    class Engine:
        def __init__(self, **kwargs: object) -> None:
            seen.constructors.append(kwargs)
            self.llm_engine = SimpleNamespace(
                vllm_config=SimpleNamespace(
                    scheduler_config=seen.scheduler,
                    model_config=SimpleNamespace(
                        model="toy",
                        dtype="float16",
                        max_model_len=2048,
                        logprobs_mode="raw_logprobs",
                    ),
                    cache_config=SimpleNamespace(enable_prefix_caching=seen.prefix_caching),
                )
            )

        def generate(self, prompts: list[str], params: Params, *, use_tqdm: bool) -> list[object]:
            seen.calls.append((prompts, params.values, use_tqdm))
            return [_Output() for _ in prompts]

    monkeypatch.setattr(vllm_metal, "_vllm_symbols", lambda: (Engine, Params))
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    return seen


def test_generate_uses_effective_capacity(stub_engine: _EngineCalls) -> None:
    backend = VllmMetalBackend("toy", max_num_seqs=16)
    rows = backend.generate(["hello"], sampling=Sampling(max_tokens=4, top_logprobs=2, seed=7))
    assert rows[0].token_ids == (3, 4)
    assert stub_engine.constructors == [
        {"model": "toy", "enable_prefix_caching": False, "max_num_seqs": 16}
    ]
    with pytest.raises(ValueError, match="batch size 9 exceeds max_num_seqs=8"):
        backend.generate(["hello"] * 9, sampling=Sampling())
    assert stub_engine.calls == [
        (["hello"], {"temperature": 0.0, "max_tokens": 4, "logprobs": 2, "seed": 7}, False)
    ]
    backend.close()


@pytest.mark.parametrize("limit", ["max_num_active_seqs", "max_num_scheduled_tokens"])
def test_rejects_smaller_admission_limit(stub_engine: _EngineCalls, limit: str) -> None:
    setattr(stub_engine.scheduler, limit, 1)
    with pytest.raises(ValueError, match=f"batch size 2 exceeds {limit}=1"):
        VllmMetalBackend("toy").generate(["a", "b"], sampling=Sampling())
    assert stub_engine.calls == []


def test_refuses_effective_prefix_caching(stub_engine: _EngineCalls) -> None:
    stub_engine.prefix_caching = True
    with pytest.raises(RuntimeError, match="enabled prefix caching"):
        VllmMetalBackend("toy").generate(["hello"], sampling=Sampling())
    assert stub_engine.calls == []


def test_sweep_records_engine_settings_and_shortfall(
    stub_engine: _EngineCalls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run.jsonl"
    report = tmp_path / "report.md"
    env = {"VLLM_TEST": "1", "VLLM_METAL_TEST": "2", "MLX_TEST": "3", "MBI_TEST": "4"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args = [
        "run",
        "--backend",
        "vllm-metal",
        "--model",
        "toy",
        "--batch-sizes",
        "1,2",
        "--limit",
        "1",
        "--slots",
        "0",
        "--top-logprobs",
        "2",
        "--out",
        str(out),
    ]
    assert main([*args, "--max-num-seqs", "1"]) == 2
    assert not stub_engine.constructors
    assert main(args) == 0
    assert len(stub_engine.constructors) == 1
    assert [len(prompts) for prompts, _, _ in stub_engine.calls] == [1, 2]
    manifest, _ = read_run(out)
    assert env.items() <= dict(manifest.env).items()
    expected = {
        "model": "toy",
        "dtype": "float16",
        "max_model_len": 2048,
        "max_num_seqs": 8,
        "max_num_active_seqs": 8,
        "max_num_batched_tokens": 128,
        "max_num_scheduled_tokens": 128,
        "logprobs_mode": "raw_logprobs",
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "notes": ["2 target token steps returned fewer than 2 requested top logprobs."],
    }
    assert json.loads(out.read_text().splitlines()[0])["engine"] == expected
    assert manifest.engine is not None and list(manifest.engine.notes) == expected["notes"]
    assert main(["report", str(out), "--report", str(report)]) == 0
    assert manifest.engine.notes[0] in report.read_text()
    assert main([*args, "--top-logprobs", "1"]) == 0
    complete, _ = read_run(out)
    assert complete.engine is not None and not complete.engine.notes
