"""End-to-end controls for projection subset measurements."""

import importlib
import json
import shutil
from pathlib import Path

import pytest
from examples import chat_batch
from mbi import invariant
from mbi.backends import mlx_sampling
from mbi.cli import main
from mbi.invariant.ops import parse_ops
from mbi.manifest import InvariantManifest
from mbi.store import read_run
from mbi.types import Completion


@pytest.mark.parametrize(
    ("backend", "ops", "reason"),
    [
        ("mlx-lm", "qmm,missing", "unknown operator 'missing'"),
        ("vllm-metal", "unpad", "no VLLM-METAL"),
        ("vllm-metal", "solo_paged,paged_decode", "choose one attention"),
        ("vllm-metal", "solo_qmm,qmm", "choose one projection"),
        ("vllm-metal", "matmul_tile32", "no VLLM-METAL"),
        ("vllm-metal", "paged_decode,missing", "unknown operator 'missing'"),
        ("mlx-lm", "qmm,qmm", "duplicate"),
        ("mlx-lm", "qmm,solo_qmm", "choose one projection"),
        ("mlx-lm", "softmax", "no MLX-LM"),
    ],
)
def test_invalid_ablation_request_fails_before_model_load(
    tmp_path: Path, backend: str, ops: str, reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["ablate", "--backend", backend, "--model", "missing", "--ops", ops]
    assert main([*args, "--out", str(tmp_path)]) == 2
    assert reason in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command", ["run", "perf", "ablate"])
def test_dense_schedules_are_mutually_exclusive(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [command, "--backend", "mlx-lm", "--ops", "matmul,matmul_tile32"]
    assert main([*args, "--model", "missing", "--out", str(tmp_path / "out")]) == 2
    assert "choose one projection" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_projection_order_is_canonical() -> None:
    assert parse_ops("qmm, matmul") == ("matmul", "qmm")
    assert parse_ops("all") == ()
    assert parse_ops("unpad,qmm") == ("qmm", "unpad")
    assert parse_ops("qmm,matmul_tile32") == ("matmul_tile32", "qmm")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--batch-size", "1"], "batch-size"),
        (["--slot", "32"], "slot"),
        (["--limit", "0"], "limit"),
    ],
)
def test_ablation_requires_comparable_batches(
    tmp_path: Path, args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ablate", "--model", "missing", "--out", str(tmp_path), *args]) == 2
    assert message in capsys.readouterr().err


def test_ablation_refuses_active_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(invariant.ENV_VAR, "1")
    assert main(["ablate", "--model", "missing", "--out", str(tmp_path)]) == 2
    assert "stock sampling" in capsys.readouterr().err


@pytest.fixture
def quantized_llama(tmp_path: Path, tiny_llama: Path) -> Path:
    """Save the tied model with affine 4-bit weights."""
    nn = importlib.import_module("mlx.nn")
    mlx_lm = importlib.import_module("mlx_lm")
    utils = importlib.import_module("mlx_lm.utils")
    model, _ = mlx_lm.load(str(tiny_llama))
    checkpoint = tmp_path / "quantized"
    shutil.copytree(tiny_llama, checkpoint)
    config_file = checkpoint / "config.json"
    config = json.loads(config_file.read_text())
    config["quantization"] = {"group_size": 64, "bits": 4}
    nn.quantize(model, **config["quantization"])
    config_file.write_text(json.dumps(config))
    utils.save_model(checkpoint, model)
    return checkpoint


def test_chat_difference_checks_ids_before_score_bits() -> None:
    solo = Completion((16, 17), (-0.25, 0.0), (), "12")
    changed = Completion((16, 21), (-0.25, -1.25), (), "16")
    score_only = Completion((16, 17), (-0.25, -0.0), (), "12")
    assert chat_batch.difference(solo, changed) == "first difference at token 2"
    assert chat_batch.difference(solo, score_only) == "same tokens, different scores"


@pytest.mark.metal
def test_chat_example_compares_both_batches_to_solo(
    quantized_llama: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The tiny checkpoint echoes the last word. Only the rendered target ends in blue.
    (quantized_llama / "chat_template.jinja").write_text(
        "{{ 'red blue' if messages[0]['content'] == 'test' and add_generation_prompt "
        "and not enable_thinking else 'blue red red' }}"
    )
    chat_batch.main(["--model", str(quantized_llama), "test"])
    lines = capsys.readouterr().out.splitlines()
    answer = " ".join(["blue"] * 16)
    assert lines[-3:] == [
        f"Stock solo: '{answer}'",
        f"Stock batch: '{answer}' (same tokens and scores)",
        f"solo_qmm,unpad batch: '{answer}' (same tokens and scores)",
    ]


@pytest.mark.metal
def test_qmm_matrix_and_replay(
    tmp_path: Path, quantized_llama: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load a real affine checkpoint and replay the arm with the original sampler."""
    original = mlx_sampling.batch_options
    out = tmp_path / "matrix"
    monkeypatch.chdir(quantized_llama)
    args = [
        "ablate",
        "--model",
        ".",
        "--out",
        str(out),
        "--limit",
        "2",
        "--max-tokens",
        "2",
        "--batch-size",
        "3",
        "--slot",
        "2",
    ]
    assert main(args) == 0
    assert "stock (all operators off)" in (out / "ablation.md").read_text()
    stock, _ = read_run(out / "stock.jsonl")
    active, rows = read_run(out / "qmm.jsonl")
    assert stock.model == active.model == str(quantized_llama.resolve())
    assert stock.invariant == InvariantManifest()
    assert active.invariant == InvariantManifest(True, ("mlx_lm.qmm",))
    assert len(rows) == 4
    replay = tmp_path / "replay.jsonl"
    monkeypatch.chdir(out)
    assert main(["replay", str(out / "qmm.jsonl"), "--out", str(replay)]) == 0
    manifest, replayed = read_run(replay)
    assert manifest.invariant == active.invariant
    assert [r.completion for r in rows] == [r.completion for r in replayed]
    assert mlx_sampling.batch_options is original
    assert not invariant.is_enabled()


@pytest.mark.metal
def test_direct_solo_run_and_replay(quantized_llama: Path, tmp_path: Path) -> None:
    """Verify the full-attention Llama route at two batch slots."""
    out = tmp_path / "run.jsonl"
    args = [
        "run",
        "--backend",
        "mlx-lm",
        "--model",
        str(quantized_llama),
        "--ops",
        "solo_qmm,unpad",
        "--batch-sizes",
        "1,3",
        "--slots",
        "0,last",
        "--max-tokens",
        "2",
        "--limit",
        "2",
        "--out",
        str(out),
    ]
    assert main(args) == 0
    original, rows = read_run(out)
    assert original.invariant.swapped_ops == ("mlx_lm.solo_qmm", "mlx_lm.unpad")
    solo = {r.prompt_id: r.completion for r in rows if r.batch_size == 1}
    assert {r.slot for r in rows if r.batch_size == 3} == {0, 2}
    assert all(r.completion == solo[r.prompt_id] for r in rows)
    replay = tmp_path / "replay.jsonl"
    assert main(["replay", str(out), "--out", str(replay)]) == 0
    assert [r.completion for r in rows] == [r.completion for r in read_run(replay)[1]]
