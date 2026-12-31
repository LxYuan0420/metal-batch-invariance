"""A stock calibration includes work outside the measured projections exactly once."""

import json
from pathlib import Path

import numpy as np
import pytest
from mbi import invariant
from mbi.cli import main
from mbi.microbench import decode_cost
from mbi.microbench.cost import CostCell, ProjectionCost, ProjectionShape
from mbi.microbench.decode_cost import _Inventory
from mbi.microbench.paired import PairedLatency


def test_prediction_counts_layers_and_tied_readout_once() -> None:
    qkv = ProjectionCost(
        ProjectionShape("qmm", 64, 128, "bfloat16", True, 4, 64),
        {"0": 3, "1": 3},
        PairedLatency((1, 3, 1), (2, 2, 5)),
    )
    output = ProjectionCost(
        ProjectionShape("matmul", 64, 256, "bfloat16", False, None, None),
        {"readout": 1},
        PairedLatency((3,), (2,)),
    )
    cell = CostCell(4, (qkv, output), PairedLatency((10,), (14,)))
    row = cell.report()
    assert row["layer_projections"] == {
        "0": {"stock_ms": 3, "fixed_ms": 6},
        "1": {"stock_ms": 3, "fixed_ms": 6},
        "readout": {"stock_ms": 3, "fixed_ms": 2},
    }
    assert row["predicted_ms"] == 15
    assert row["predicted_ms_per_token"] == 3.75
    assert row["predicted_ratio"] == 1.5
    assert row["measured_ratio"] == 1.4
    assert row["residual_ratio"] == pytest.approx(-0.1)
    assert row["projections"][0]["timing"]["stock_ms"] == (1, 3, 1)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (["--compare-invariant"], "needs --model"),
        (["--model", "x"], "require --compare-invariant"),
        (["--compare-invariant", "--model", "x", "--op", "sdpa"], "op sweep"),
        (["--compare-invariant", "--model", "x", "--m-range", "1:2"], "op sweep"),
        (["--compare-invariant", "--model", "x", "--compare-locked"], "op sweep"),
        (["--compare-invariant", "--model", "x", "--batch-sizes", "101"], "batch sizes"),
        (["--compare-invariant", "--model", "x", "--repeats", "0"], "repeats"),
    ],
)
def test_cli_rejects_invalid_comparisons_before_loading(
    options: list[str], reason: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["bench", *options, "--out", str(tmp_path / "bench.json")]) == 2
    assert reason in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.metal
def test_cached_step_counts_all_layers_and_readout(tiny_llama: Path, tmp_path: Path) -> None:
    path = tmp_path / "cost.json"
    assert (
        main(
            [
                "bench",
                "--compare-invariant",
                "--quick",
                "--model",
                str(tiny_llama),
                "--out",
                str(path),
                "--repeats",
                "1",
            ]
        )
        == 0
    )
    results = json.loads(path.read_bytes())
    assert [row["batch_size"] for row in results["cells"]] == [1, 2]
    for row in results["cells"]:
        assert set(row["layer_projections"]) == {"0", "readout"}
        assert sum(sum(p["calls_by_layer"].values()) for p in row["projections"]) == 8
        assert row["measured_ratio"] > 0
        assert row["residual_ratio"] == pytest.approx(
            row["measured_ratio"] - row["predicted_ratio"]
        )
    assert path.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
    assert path.with_suffix(".md").stat().st_size > 0


def test_trace_counts_repeated_shapes_but_separates_bias_and_quantization() -> None:
    class Layer(dict[str, object]):
        weight = np.zeros((32, 64))
        bits = 4
        group_size = 32
        mode = "affine"

    left, right, biased, tied = Layer(), Layer(), Layer(bias=True), Layer()
    floating = Layer()
    floating.mode = "mxfp4"
    inventory = _Inventory(2, {id(left): "0", id(right): "1", id(biased): "0"})
    first = np.zeros((2, 1, 64), dtype=np.float16)
    inventory.observe(left, "qmm", first)
    for layer in (left, right, biased, floating):
        inventory.observe(layer, "qmm", first.copy())
    inventory.observe(tied, "matmul", first)
    plain, bias, mxfp4, dense = inventory.groups
    assert plain == ProjectionShape("qmm", 64, 32, "float16", False, 4, 32, "affine")
    assert mxfp4 == ProjectionShape("qmm", 64, 32, "float16", False, 4, 32, "mxfp4")
    assert bias.bias and dense.bits is None and dense.mode is None
    assert inventory.groups[plain].counts == {"0": 2, "1": 1}
    assert inventory.groups[plain].calls[0][1] is first
    assert inventory.groups[plain].calls[-1][0] is right
    assert inventory.groups[dense].counts == {"readout": 1}
    with pytest.raises(RuntimeError, match="one row per request"):
        inventory.observe(left, "qmm", first[:1])


def test_cli_publishes_raw_and_rendered_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timing = PairedLatency((1.0,), (2.0,))
    shape = ProjectionShape("matmul", 64, 128, "float16", False, None, None)

    def measured(
        model: str, sizes: tuple[int, ...], repeats: int
    ) -> tuple[dict[str, str], tuple[CostCell, ...]]:
        assert (model, sizes, repeats) == ("checkpoint", (4,), 1)
        projection = ProjectionCost(shape, {"0": 1}, timing)
        return {"model": model}, (CostCell(4, (projection,), timing),)

    monkeypatch.setattr(decode_cost, "measure", measured)
    path = tmp_path / "cost.json"
    args = [
        "bench",
        "--compare-invariant",
        "--out",
        str(path),
        "--model",
        "checkpoint",
        "--batch-sizes",
        "4",
        "--repeats",
        "1",
    ]
    assert main(args) == 0
    doc = json.loads(path.read_bytes())
    assert doc["model"] == "checkpoint"
    assert doc["cells"][0]["step"]["fixed_ms"] == [2.0]
    assert "2.000x" in path.with_suffix(".md").read_text()
    assert path.with_suffix(".png").read_bytes().startswith(b"\x89PNG")


def test_rejects_invariant_sampler_before_loading() -> None:
    with invariant.use_invariant(), pytest.raises(ValueError, match="stock sampling"):
        decode_cost.measure("checkpoint", [1], 1)


@pytest.mark.parametrize("destination", ["wrong.md", "existing.json", "directory.json"])
def test_preflight_protects_existing_cost_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], destination: str
) -> None:
    existing = tmp_path / "existing.md"
    existing.write_text("previous results")
    (tmp_path / "existing.png").hardlink_to(existing)
    (tmp_path / "directory.md").mkdir()
    path = tmp_path / destination
    assert main(["bench", "--compare-invariant", "--model", "x", "--out", str(path)]) == 2
    error = capsys.readouterr().err
    assert "distinct" in error or "directory" in error
    assert existing.read_text() == "previous results"
    assert not path.exists()


def test_cost_comparison_requires_a_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(decode_cost, "metal_status", lambda: (False, "no GPU available"))
    with pytest.raises(RuntimeError, match="no GPU available"):
        decode_cost.measure("checkpoint", [1], 1)
