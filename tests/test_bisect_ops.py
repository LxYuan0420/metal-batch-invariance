"""Operator-level comparisons and CLI reporting contracts."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mbi import cli, op_taps
from mbi.bisect import GateComparison, compare_ops
from mbi.op_taps import OpVector


def _vector(name: str, value: float, ids: tuple[int, ...] = ()) -> OpVector:
    return OpVector(name, "float32", struct.pack("=f", value), (value,), ids)


def test_native_words_distinguish_signed_zero_and_numeric_drift() -> None:
    left = tuple(_vector(name, 0.0) for name in ("norm", "q", "k"))
    right = (_vector("norm", 0.0), _vector("q", -0.0), _vector("k", 0.25))
    rows = compare_ops(left, right)
    assert [(r.name, r.bitwise_equal, r.max_abs_diff) for r in rows] == [
        ("norm", True, 0.0),
        ("q", False, 0.0),
        ("k", False, 0.25),
    ]
    for invalid in (right[:1], (_vector("other", 0.0), *right[1:])):
        with pytest.raises(ValueError):
            compare_ops(left, invalid)
    with pytest.raises(ValueError, match=r"non-finite.*norm"):
        compare_ops(left, (_vector("norm", float("inf")), *right[1:]))


def test_gate_separates_expert_selection_from_permutation_and_weight_drift() -> None:
    def gate(ids: tuple[int, int], weights: tuple[float, float]) -> OpVector:
        return OpVector("mlp.gate", "float32", struct.pack("=ff", *weights), weights, ids)

    solo = gate((4, 1), (0.75, 0.25))
    changed, reordered, shifted = compare_ops(
        (solo, solo, solo),
        (
            gate((4, 2), (0.75, 0.25)),
            gate((1, 4), (0.25, 0.75)),
            gate((4, 1), (0.5, 0.5)),
        ),
    )
    assert isinstance(changed, GateComparison) and not changed.bitwise_equal
    assert not changed.same_experts and changed.same_weights_by_expert is None
    assert isinstance(reordered, GateComparison) and not reordered.bitwise_equal
    assert reordered.same_experts and reordered.same_weights_by_expert
    assert isinstance(shifted, GateComparison) and shifted.same_experts
    assert shifted.same_weights_by_expert is False


@pytest.fixture
def loaded_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    class Layer:
        def __init__(self, shift: int) -> None:
            self.shift = shift

        def __call__(self, states: np.ndarray) -> np.ndarray:
            return states + (self.shift if len(states) > 1 else 0)

    class Model:
        def __init__(self) -> None:
            self.layers = [Layer(0), Layer(1)]

        def __call__(self, tokens: np.ndarray) -> np.ndarray:
            states = tokens[:, :, None]
            for layer in self.layers:
                states = layer(states)
            return states

    class Engine:
        def __init__(self, model: str) -> None:
            assert model == "small"

        def prefill_inputs(self, prompts: tuple[str, ...]) -> tuple[object, None, list[list[int]]]:
            assert len(prompts) == 2
            return Model(), None, [[7, 9, 3], [11, 1]]

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "MlxLmBackend", Engine)
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(array=np.asarray))


def test_default_block_uses_the_selected_last_real_token(
    tmp_path: Path, loaded_engine: None
) -> None:
    out = tmp_path / "blocks.json"
    assert (
        cli.main(
            [
                "bisect",
                "--backend",
                "mlx-lm",
                "--model",
                "small",
                "--batch-size",
                "2",
                "--slot",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text())
    assert payload["first_layer"] == 1 and payload["layer_name"] == "layer.1"
    assert payload["batch_size"] == 2 and payload["slot"] == 1


@pytest.mark.parametrize("routed", [False, True])
def test_cli_writes_both_first_ops_and_ordered_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded_engine: None, routed: bool
) -> None:
    def trace(model: object, rows: list[list[int]], *, slot: int) -> tuple[OpVector, ...]:
        assert rows[slot] == [11, 1]
        grouped = len(rows) == 2
        ops = (_vector("norm", -0.0 if grouped else 0.0), _vector("q", float(grouped)))
        if routed:
            return (*ops, _vector("mlp.gate", 1, ids=(int(grouped),)))
        return ops

    monkeypatch.setattr(op_taps, "capture_mlx_ops", trace)
    out = tmp_path / "bisect.json"
    assert (
        cli.main(
            [
                "bisect",
                "--granularity",
                "op",
                "--backend",
                "mlx-lm",
                "--model",
                "small",
                "--out",
                str(out),
                "--batch-size",
                "2",
                "--slot",
                "1",
            ]
        )
        == 0
    )
    doc = json.loads(out.read_text())
    assert doc["first_bitwise_op"] == "norm" and doc["first_op_above_tol"] == "q"
    assert doc["probe_tokens"] == 2 and doc["batch_token_width"] == 3
    assert "chip" in doc and "version" in doc["packages"]["mlx"]
    assert [row["name"] for row in doc["ops"][:2]] == ["norm", "q"]
    if routed:
        assert doc["first_expert_set_change"] == "mlp.gate"
        assert doc["ops"][2]["solo_ids"] == [0] and doc["ops"][2]["batch_ids"] == [1]
    else:
        assert "first_expert_set_change" not in doc
    assert out.with_suffix(".png").read_bytes().startswith(bytes.fromhex("89504e47"))


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--granularity", "op"], "requires --backend mlx-lm"),
        (["--granularity", "op", "--backend", "mlx-lm"], "requires --model"),
        (["--backend", "mlx-lm"], "requires --model"),
        (["--tol", "nan"], "--tol"),
    ],
)
def test_invalid_request_has_no_output(
    args: list[str], error: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "out.json"
    assert cli.main(["bisect", *args, "--out", str(path)]) == 2
    assert error in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize("suffix", [".png", ".PNG"])
def test_op_json_cannot_alias_its_plot_before_creation(tmp_path: Path, suffix: str) -> None:
    out = tmp_path / ("bisect" + suffix)
    assert (
        cli.main(
            [
                "bisect",
                "--granularity",
                "op",
                "--backend",
                "mlx-lm",
                "--model",
                "small",
                "--out",
                str(out),
            ]
        )
        == 2
    )
    assert not list(tmp_path.iterdir())


def test_op_plot_cannot_overwrite_prompt_input(tmp_path: Path) -> None:
    source = tmp_path / "bisect.png"
    corpus = (Path(__file__).resolve().parents[1] / "data" / "prompts.jsonl").read_bytes()
    source.write_bytes(corpus)
    target = source.with_suffix(".json")
    assert (
        cli.main(
            [
                "bisect",
                "--granularity",
                "op",
                "--backend",
                "mlx-lm",
                "--model",
                "small",
                "--prompts",
                str(source),
                "--out",
                str(target),
            ]
        )
        == 2
    )
    assert source.read_bytes() == corpus and not target.exists()
