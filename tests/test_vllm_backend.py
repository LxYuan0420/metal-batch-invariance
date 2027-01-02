import importlib.machinery
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from mbi import invariant
from mbi.backends.vllm_metal import VllmMetalBackend, completion_from_output
from mbi.cli import main
from mbi.perf import run_perf
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.store import read_run
from mbi.types import Sampling

from support_examples import Model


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
    model_settings: Model = field(default_factory=lambda: Model(is_moe=True, dtype="float16"))
    workers: tuple[tuple[str, ...], ...] = (("qmm", "paged_decode"),)
    worker_replies: list[tuple[str, ...]] = field(default_factory=list)
    startup_calls: int = 0
    shutdowns: int = 0

    scheduler: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=128, enable_chunked_prefill=True
        )
    )

    def shutdown(self) -> None:
        self.shutdowns += 1


@pytest.fixture
def stub_engine(monkeypatch: pytest.MonkeyPatch) -> _EngineCalls:
    seen = _EngineCalls()

    class Params:
        def __init__(self, **kwargs: object) -> None:
            int(os.getenv(invariant.ENV_VAR, "0"))  # vLLM parses the flag again when sampling.
            self.values = kwargs

    class Engine:
        def __init__(self, **kwargs: object) -> None:
            int(os.getenv(invariant.ENV_VAR, "0"))
            seen.constructors.append(kwargs)
            self.llm_engine = SimpleNamespace(
                engine_core=seen,
                vllm_config=SimpleNamespace(
                    scheduler_config=seen.scheduler,
                    model_config=SimpleNamespace(
                        model="toy",
                        **vars(seen.model_settings),
                        get_sliding_window=seen.model_settings.get_sliding_window,
                        max_model_len=2048,
                        logprobs_mode="raw_logprobs",
                        max_logprobs=20,
                    ),
                    cache_config=SimpleNamespace(enable_prefix_caching=seen.prefix_caching),
                ),
            )

        def collective_rpc(self, name: str, *, timeout: float) -> tuple[tuple[str, ...], ...]:
            assert name == "mbi_operations" and timeout > 0
            seen.startup_calls += 1
            return (seen.worker_replies.pop(0),) if seen.worker_replies else seen.workers

        def generate(self, prompts: list[str], params: Params, *, use_tqdm: bool) -> list[object]:
            seen.calls.append((prompts, params.values, use_tqdm))
            return [_Output() for _ in prompts]

    class MetalPlatform:
        device_type = device_name = "cpu"

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=Params))
    monkeypatch.setitem(
        sys.modules, "vllm.platforms", SimpleNamespace(current_platform=MetalPlatform())
    )
    monkeypatch.setitem(
        sys.modules, "vllm_metal.platform", SimpleNamespace(MetalPlatform=MetalPlatform)
    )
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: importlib.machinery.ModuleSpec(name, None)
    )
    return seen


@pytest.mark.parametrize("installed", [True, False])
def test_cpu_fallback_cannot_record_a_metal_run(
    stub_engine: _EngineCalls,
    installed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class CpuPlatform:
        device_type = device_name = "cpu"

    monkeypatch.setitem(
        sys.modules, "vllm.platforms", SimpleNamespace(current_platform=CpuPlatform())
    )
    if not installed:
        monkeypatch.setitem(sys.modules, "vllm_metal.platform", None)
    out = tmp_path / "run.jsonl"
    args = [
        "run",
        "--backend",
        "vllm-metal",
        "--model",
        "toy",
        "--batch-sizes",
        "1",
        "--limit",
        "1",
    ]
    assert main([*args, "--out", str(out)]) == 1
    error = capsys.readouterr().err
    assert "CpuPlatform" in error and "VLLM_PLUGINS" in error
    assert not stub_engine.constructors
    assert not out.exists()


def test_recorded_environment_limits_reach_offline_engine(
    stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MBI_VLLM_MAX_MODEL_LEN", "2112")
    monkeypatch.setenv("MBI_VLLM_MAX_NUM_BATCHED_TOKENS", "2048")
    monkeypatch.setenv("MBI_VLLM_KV_CACHE_MEMORY_BYTES", "2147483648")
    VllmMetalBackend("toy").prepare(1, Sampling())
    settings = stub_engine.constructors[0]
    assert settings["max_model_len"] == 2112
    assert settings["max_num_batched_tokens"] == 2048
    assert settings["kv_cache_memory_bytes"] == 2 * 1024**3


@pytest.mark.parametrize(
    "recorded",
    [
        {},
        {"MBI_VLLM_MAX_MODEL_LEN": "02112"},
        {"MBI_VLLM_MAX_NUM_BATCHED_TOKENS": "2112"},
        {"MBI_VLLM_KV_CACHE_MEMORY_BYTES": "2147483648", "MBI_VLLM_MAX_MODEL_LEN": "2112"},
    ],
)
def test_replay_uses_recorded_limits_across_process_environments(
    recorded: dict[str, str],
    stub_engine: _EngineCalls,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    names = (
        "MBI_VLLM_KV_CACHE_MEMORY_BYTES",
        "MBI_VLLM_MAX_MODEL_LEN",
        "MBI_VLLM_MAX_NUM_BATCHED_TOKENS",
    )
    source = tmp_path / "source.jsonl"
    for name in names:
        monkeypatch.delenv(name, raising=False)
    for name, raw in recorded.items():
        monkeypatch.setenv(name, raw)
    assert (
        main(
            [
                "run",
                "--backend",
                "vllm-metal",
                "--model",
                "toy",
                "--max-num-seqs",
                str(stub_engine.scheduler.max_num_seqs),
                "--batch-sizes",
                "1",
                "--limit",
                "1",
                "--slots",
                "0",
                "--out",
                str(source),
            ]
        )
        == 0
    )
    original = stub_engine.constructors[0]

    # First replay in a clean environment and replay that result from a conflicting shell.
    for attempt, ambient in enumerate((None, "invalid-ambient-value")):
        for name in names:
            if ambient is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, ambient)
        monkeypatch.setenv("MBI_TEST_REPLAY", str(attempt))
        out = tmp_path / f"replayed-{attempt}.jsonl"
        assert main(["replay", str(source), "--out", str(out)]) == 0
        assert stub_engine.constructors[-1] == original
        manifest_env = dict(read_run(out)[0].env)
        assert {key: manifest_env[key] for key in names if key in manifest_env} == recorded
        assert manifest_env["MBI_TEST_REPLAY"] == str(attempt)
        assert all(os.environ.get(key) == ambient for key in names)
        source = out


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_invalid_memory_budget_rejected_before_engine_start(
    value: str, stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MBI_VLLM_KV_CACHE_MEMORY_BYTES", value)
    with pytest.raises(ValueError, match="MBI_VLLM_KV_CACHE_MEMORY_BYTES"):
        VllmMetalBackend("toy").prepare(1, Sampling())
    assert not stub_engine.constructors


def test_generate_uses_effective_capacity(stub_engine: _EngineCalls) -> None:
    backend = VllmMetalBackend("toy", max_num_seqs=16)
    with pytest.raises(ValueError, match="batch size 17 exceeds max_num_seqs=16"):
        backend.generate(["hello"] * 17, sampling=Sampling())
    assert not stub_engine.constructors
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
    backend.close()
    assert stub_engine.shutdowns == 1


@pytest.mark.parametrize("limit", ["max_num_active_seqs", "max_num_scheduled_tokens"])
def test_rejects_smaller_admission_limit(stub_engine: _EngineCalls, limit: str) -> None:
    setattr(stub_engine.scheduler, limit, 1)
    with pytest.raises(ValueError, match=f"batch size 2 exceeds {limit}=1"):
        VllmMetalBackend("toy").generate(["a", "b"], sampling=Sampling())
    assert stub_engine.calls == []


def test_rejects_logprobs_above_engine_limit(stub_engine: _EngineCalls) -> None:
    with pytest.raises(ValueError, match="max_logprobs=20"):
        VllmMetalBackend("toy").generate(["prompt"], sampling=Sampling(top_logprobs=21))
    assert not stub_engine.calls


def test_refuses_cached_output() -> None:
    with pytest.raises(ValueError, match="cached prompt tokens"):
        completion_from_output(SimpleNamespace(num_cached_tokens=1))


def test_engine_starts_before_first_timing(
    stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def clock() -> float:
        assert len(stub_engine.constructors) == 1
        return float(len(stub_engine.calls))

    monkeypatch.setattr("mbi.runner.time.perf_counter", clock)
    backend = VllmMetalBackend("toy")
    records = sweep(backend, build_prompts(1), batch_sizes=[1], slot_spec="0", sampling=Sampling())
    assert records[0].latency_s == 1
    backend.close()


def test_shutdown_failure_detaches_engine(
    stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_shutdown() -> None:
        raise RuntimeError("worker disconnected")

    backend = VllmMetalBackend("toy")
    backend.prepare(1, Sampling())
    with monkeypatch.context() as patch:
        patch.setattr(stub_engine, "shutdown", fail_shutdown)
        with pytest.raises(RuntimeError, match="worker disconnected"):
            backend.close()
        backend.close()
    backend.generate(["retry"], sampling=Sampling())
    backend.close()
    assert len(stub_engine.constructors) == 2
    assert stub_engine.shutdowns == 1


def test_refuses_effective_prefix_caching(stub_engine: _EngineCalls) -> None:
    stub_engine.prefix_caching = True
    with pytest.raises(RuntimeError, match="enabled prefix caching"):
        VllmMetalBackend("toy").generate(["hello"], sampling=Sampling())
    assert stub_engine.calls == []
    assert stub_engine.shutdowns == 1


@pytest.mark.parametrize(
    ("name", "value"), [("VLLM_METAL_BACKEND", "mps"), ("VLLM_MLX_DEVICE", "cpu")]
)
def test_reject_incompatible_worker_before_startup(
    stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    monkeypatch.setenv(invariant.ENV_VAR, "true")
    with invariant.use_invariant(), pytest.raises(ValueError, match="MLX GPU"):
        VllmMetalBackend("toy").prepare(1, Sampling())
    assert not stub_engine.constructors
    assert os.environ[invariant.ENV_VAR] == "true"


def test_unsupported_invariant_startup_closes_engine(
    stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MBI_ALLOW_UNSUPPORTED", raising=False)
    with invariant.use_invariant(), pytest.raises(ValueError, match="MoE"):
        VllmMetalBackend("toy").generate(["hello"], sampling=Sampling())
    assert stub_engine.calls == []
    assert stub_engine.shutdowns == 1


def test_invariant_guard_also_checks_reused_stock_engine(
    stub_engine: _EngineCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = VllmMetalBackend("toy")
    backend.prepare(1, Sampling())
    monkeypatch.delenv("MBI_ALLOW_UNSUPPORTED", raising=False)
    with invariant.use_invariant():
        with pytest.raises(ValueError, match="MoE"):
            backend.generate(["hello"], sampling=Sampling())
        monkeypatch.setenv("MBI_ALLOW_UNSUPPORTED", "1")
        with pytest.warns(UserWarning, match="MoE.*MBI_ALLOW_UNSUPPORTED=1") as warnings:
            backend.generate(["hello"], sampling=Sampling())
            backend.generate(["hello"], sampling=Sampling())
        assert len(warnings) == 1
        monkeypatch.delenv("MBI_ALLOW_UNSUPPORTED")
        with pytest.raises(ValueError, match="MoE"):
            backend.generate(["hello"], sampling=Sampling())
    backend.close()
    assert len(stub_engine.calls) == 2
    assert stub_engine.shutdowns == len(stub_engine.constructors) == 3
    assert not stub_engine.startup_calls


@pytest.mark.parametrize("qmm", ["qmm_tile32", "qmm"])
def test_worker_replacements_follow_mode_and_replay(
    qmm: str,
    stub_engine: _EngineCalls,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub_engine.model_settings = Model()
    stub_engine.workers = ((qmm, "paged_decode"),)
    monkeypatch.setenv(invariant.ENV_VAR, " YES ")
    monkeypatch.setenv("MBI_VLLM_MAX_MODEL_LEN", "2112")
    out = tmp_path / "run.jsonl"
    assert (
        main(
            [
                "run",
                "--backend",
                "vllm-metal",
                "--model",
                "toy",
                "--batch-sizes",
                "1,2",
                "--slots",
                "0",
                "--limit",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert os.environ[invariant.ENV_VAR] == " YES "
    assert stub_engine.constructors[0]["worker_cls"] == "mbi.vllm_metal_patch.InvariantWorker"
    expected = ("vllm_metal.paged_decode", f"vllm_metal.{qmm}")
    manifest, rows = read_run(out)
    assert manifest.invariant.enabled and manifest.invariant.swapped_ops == expected
    logs = capsys.readouterr().err.splitlines()
    assert all(logs.count(f"Enabled {op}") == 1 for op in expected)
    assert stub_engine.startup_calls == 1
    monkeypatch.delenv(invariant.ENV_VAR)
    monkeypatch.setenv("MBI_VLLM_MAX_MODEL_LEN", "4096")
    replay = tmp_path / "replay.jsonl"
    assert main(["replay", str(out), "--out", str(replay)]) == 0
    other, repeated = read_run(replay)
    assert "additional_config" not in stub_engine.constructors[0]
    expected_config: dict[str, object] = {"mbi_ops": ["paged_decode", "qmm"]}
    if qmm == "qmm":
        expected_config["mbi_legacy_qmm"] = True
    assert stub_engine.constructors[1].get("additional_config") == expected_config
    assert stub_engine.constructors[1]["max_model_len"] == 2112
    assert dict(other.env)["MBI_VLLM_MAX_MODEL_LEN"] == "2112"
    assert other.invariant == manifest.invariant
    assert [r.completion for r in repeated] == [r.completion for r in rows]
    assert stub_engine.startup_calls == stub_engine.shutdowns == 2


def test_worker_ablation_uses_fresh_engines_and_replays_each_subset(
    stub_engine: _EngineCalls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(invariant.ENV_VAR, "0")
    stub_engine.model_settings = Model()
    stub_engine.scheduler.max_num_seqs = 65
    decode, qmm = "paged_decode", "qmm_tile32"
    stub_engine.worker_replies = [(qmm, decode), (decode,), (qmm,), (qmm,), (decode,)]
    out = tmp_path / "matrix"
    args = [
        "ablate",
        "--backend",
        "vllm-metal",
        "--model",
        "toy",
        "--batch-size",
        "65",
        "--limit",
        "2",
        "--out",
        str(out),
    ]
    assert main(args) == 0
    assert stub_engine.shutdowns == len(stub_engine.constructors) == 4
    assert {c["max_num_seqs"] for c in stub_engine.constructors} == {65}
    combined, stock, decode_only, projection_only = stub_engine.constructors
    assert "additional_config" not in combined
    assert "worker_cls" not in stock and "additional_config" not in stock
    assert decode_only["additional_config"] == {"mbi_ops": ["paged_decode"]}
    assert projection_only["additional_config"] == {"mbi_ops": ["qmm"]}
    assert "stock (all operators off)" in (out / "ablation.md").read_text()
    assert not read_run(out / "stock.jsonl")[0].invariant.enabled
    both, _ = read_run(out / "paged_decode-qmm.jsonl")
    assert both.invariant.swapped_ops == ("vllm_metal.paged_decode", "vllm_metal.qmm_tile32")
    for name, label, options in (("qmm", qmm, projection_only), (decode, decode, decode_only)):
        path = out / f"{name}.jsonl"
        manifest, rows = read_run(path)
        assert manifest.invariant.swapped_ops == (f"vllm_metal.{label}",)
        assert len(rows) == 4
        replay = tmp_path / f"{name}.jsonl"
        assert main(["replay", str(path), "--out", str(replay)]) == 0
        assert stub_engine.constructors[-1] == {
            **options,
            "max_num_seqs": stub_engine.scheduler.max_num_seqs,
        }
        assert read_run(replay)[0].invariant == manifest.invariant
    assert os.environ[invariant.ENV_VAR] == "0"
    assert not invariant.is_enabled()


def test_worker_selection_is_order_independent(stub_engine: _EngineCalls) -> None:
    stub_engine.model_settings = Model()
    stub_engine.workers = (("qmm_tile32", "paged_decode"),)
    backend = VllmMetalBackend("toy", worker_ops=("qmm", "paged_decode"))
    with invariant.use_invariant():
        backend.prepare(1, Sampling())
    backend.close()
    assert stub_engine.constructors[0]["additional_config"] == {"mbi_ops": ["paged_decode", "qmm"]}


def test_ablation_rejects_unconfirmed_subset_before_generation(
    stub_engine: _EngineCalls, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stub_engine.model_settings = Model()
    args = [
        "ablate",
        "--backend",
        "vllm-metal",
        "--model",
        "toy",
        "--ops",
        "qmm",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 1
    assert "did not activate" in capsys.readouterr().err
    assert not stub_engine.calls and stub_engine.shutdowns == 1
    assert not list(tmp_path.iterdir()) and not invariant.is_enabled()


def test_stock_worker_does_not_inherit_a_previous_scope(stub_engine: _EngineCalls) -> None:
    stub_engine.model_settings = Model()
    backend = VllmMetalBackend("toy")
    with invariant.use_invariant():
        backend.prepare(1, Sampling())
    backend.generate(["hello"], sampling=Sampling())
    backend.close()
    assert (
        "worker_cls" in stub_engine.constructors[0]
        and "worker_cls" not in stub_engine.constructors[1]
    )
    assert stub_engine.shutdowns == 2


@pytest.mark.parametrize("workers", [(), ((),), (("qmm",), ("matmul",))])
def test_worker_disagreement_prevents_measurement(
    stub_engine: _EngineCalls, workers: tuple[tuple[str, ...], ...]
) -> None:
    stub_engine.model_settings = Model()
    stub_engine.workers = workers
    with invariant.use_invariant(), pytest.raises(RuntimeError, match="same active replacements"):
        VllmMetalBackend("toy").generate(["hello"], sampling=Sampling())
    assert not stub_engine.calls and stub_engine.shutdowns == 1


def test_compare_times_only_warmed_calls_on_separate_workers(stub_engine: _EngineCalls) -> None:
    stub_engine.model_settings = Model()
    endpoints = []

    def clock() -> float:
        engines = len(stub_engine.constructors)
        assert stub_engine.shutdowns == engines - 1
        endpoints.append((engines, len(stub_engine.calls)))
        return float(len(stub_engine.calls))

    run = run_perf(
        VllmMetalBackend("toy"),
        build_prompts(2),
        model="toy",
        batch_sizes=(1, 2),
        sampling=Sampling(),
        mode="compare",
        warmups=2,
        repeats=6,
        clock=clock,
    )
    modes = ["worker_cls" in args for args in stub_engine.constructors]
    assert modes == [True, False, False, True] * 3
    assert stub_engine.shutdowns == 12 and stub_engine.startup_calls == 6
    # Every engine warms and then measures each size. Only calls 3 and 6 are timed.
    assert endpoints == [
        (engine, (engine - 1) * 6 + offset) for engine in range(1, 13) for offset in (2, 3, 5, 6)
    ]
    assert len({tuple(prompts) for prompts, _, _ in stub_engine.calls}) == 2
    assert [mode.batch_size for mode in run.modes] == [1, 1, 2, 2]
    for mode in run.modes:
        expected = ("vllm_metal.paged_decode", "vllm_metal.qmm") if mode.mode == "on" else ()
        assert mode.swapped_ops == expected and len(mode.trials) == 6


def test_perf_rejects_stock_override_before_timing_either_mode(
    stub_engine: _EngineCalls,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MBI_ALLOW_UNSUPPORTED", "1")
    out = tmp_path / "perf.json"
    command = ["perf", "--backend", "vllm-metal", "--model", "toy", "--compare"]
    with pytest.warns(UserWarning, match="Running stock"):
        result = main([*command, "--batch-sizes", "2", "--out", str(out)])
    assert result == 2 and "no active invariant operation" in capsys.readouterr().err
    assert not stub_engine.calls and stub_engine.shutdowns == 1
    assert not out.exists() and not invariant.is_enabled()


def test_perf_invariant_only_starts_no_stock_worker(
    stub_engine: _EngineCalls, tmp_path: Path
) -> None:
    stub_engine.model_settings = Model()
    out = tmp_path / "perf.json"
    command = ["perf", "--backend", "vllm-metal", "--model", "toy", "--mode", "on"]
    options = ["--batch-sizes", "1,2", "--warmups", "1", "--repeats", "2"]
    assert main([*command, *options, "--out", str(out)]) == 0
    assert len(stub_engine.constructors) == stub_engine.startup_calls == stub_engine.shutdowns == 1
    assert len(stub_engine.calls) == 6
    results = json.loads(out.read_text())["modes"]
    assert [r["batch_size"] for r in results] == [1, 2]
    assert all(r["swapped_ops"] == ["vllm_metal.paged_decode", "vllm_metal.qmm"] for r in results)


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
