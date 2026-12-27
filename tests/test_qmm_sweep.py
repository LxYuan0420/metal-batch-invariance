"""Verify that reported QMM mismatches describe the measured physical probe slots."""

import importlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mbi.cli import main
from mbi.metal_probe import metal_status
from mbi.microbench.qmm_sweep import measure


@pytest.mark.parametrize("rows", [range(0), range(0, 3), range(3, 0, -1)])
def test_invalid_qmm_rows_fail_before_loading_mlx(rows: range) -> None:
    with pytest.raises(ValueError, match="positive"):
        measure(rows, quick=True)


@pytest.mark.metal
def test_quick_sweep_counts_the_actual_probe_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    project = mx.quantized_matmul
    observed: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    def capture(batch: Any, *args: Any, **kwargs: Any) -> Any:
        assert mx.default_device() == mx.Device(mx.gpu)
        output = project(batch, *args, **kwargs)
        # Preserve BF16 and fp16 words when crossing from MLX to NumPy.
        dtype_name = str(batch.dtype).removeprefix("mlx.core.")
        observed[dtype_name].append(
            (np.asarray(batch.view(mx.uint16)), np.asarray(output.view(mx.uint16)))
        )
        return output

    monkeypatch.setattr(mx, "quantized_matmul", capture)
    out = tmp_path / "qmm.json"
    args = ["bench", "--quick", "--op", "quantized_matmul", "--m-range", "1:6", "--out", str(out)]
    with mx.stream(mx.cpu):
        assert main(args) == 0
        assert mx.default_device() == mx.Device(mx.cpu)
    study = json.loads(out.read_text())
    assert study["op"] == "quantized_matmul"
    assert study["reference_M"] == 1
    assert isinstance(study["input_seed"], int) and isinstance(study["weight_seed"], int)
    assert study["runtime"]["device_name"] == mx.device_info(mx.gpu)["device_name"]
    assert out.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert {case["dtype"] for case in study["series"]} == {"float16", "bfloat16"}
    for case in study["series"]:
        reference_call, *batches = observed[case["dtype"]]
        probe, expected = (array[0] for array in reference_call)
        measurements = case["measurements"]
        assert [row["m"] for row in measurements] == list(range(1, 7))
        by_size = groupby(batches, key=lambda call: len(call[0]))
        for row, (m, group) in zip(measurements, by_size, strict=True):
            assert m == row["m"]
            slots = sorted({0, m // 2, m - 1})
            assert row["slots"] == slots
            calls = list(group)
            # The first call probes slot zero, so the remaining rows are the fillers.
            fillers = calls[0][0][1:]
            assert len(np.unique(fillers, axis=0)) == m - 1
            counts = []
            for slot, (inputs, outputs) in zip(slots, calls, strict=True):
                assert inputs.shape == (m, case["k"])
                assert outputs.shape == (m, case["n"])
                assert np.flatnonzero(np.all(inputs == probe, axis=1)).tolist() == [slot]
                np.testing.assert_array_equal(np.delete(inputs, slot, axis=0), fillers)
                counts.append(np.count_nonzero(outputs[slot] != expected))
            assert counts == row["mismatches"]
            assert row["mismatch_fraction"] == sum(counts) / (case["n"] * len(counts))
        assert measurements[0]["mismatches"] == [0]
