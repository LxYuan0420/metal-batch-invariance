"""Check the published reference bytes and exercise their physical batches."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from mbi import spec
from mbi.kernels.reference import sequential_matmul
from mbi.prompts import repo_data_dir

from kernel_harness import assert_row_invariant


def test_generates_published_references_and_checks_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert spec.main(["generate", "--check"]) == 0
    manifest = capsys.readouterr().out.encode("ascii")
    args = ["generate", "--out", str(tmp_path)]
    assert spec.main(args) == 0
    assert (tmp_path / "SHA256SUMS").read_bytes() == manifest
    for line in manifest.decode().splitlines():
        digest, filename = line.split("  ")
        assert hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest() == digest
    assert spec.main([*args, "--check"]) == 0

    vector = tmp_path / "dense-3x32x8.json"
    vector.write_bytes(b"truncated")
    assert spec.main([*args, "--check"]) == 1
    assert vector.name in capsys.readouterr().err
    assert vector.read_bytes() == b"truncated"
    vector.unlink()
    assert spec.main([*args, "--check"]) == 1
    assert vector.name in capsys.readouterr().err
    assert not vector.exists()


@pytest.mark.parametrize("name", ["dense-3x32x8.json", "dense-4x64x16.json"])
def test_every_canonical_batch_matches_the_independent_cpu_kernel(name: str) -> None:
    vector = json.loads((repo_data_dir() / "invariance-v1" / name).read_bytes())
    shape = vector["shape"]
    inputs = np.array(vector["input_numerators"], dtype=np.float32) / vector["operand_denominator"]
    weight = np.array(vector["weight_numerators"], dtype=np.float32) / vector["operand_denominator"]
    expected = (
        np.array(vector["output_numerators"], dtype=np.float64) / vector["output_denominator"]
    )
    assert inputs.shape == (shape["m"], shape["k"])
    assert weight.shape == (shape["k"], shape["n"])
    assert expected.shape == (shape["m"], shape["n"])
    assert len(set(map(tuple, inputs))) == shape["m"]
    placements: list[list[int]] = []

    def project(row_ids: np.ndarray) -> np.ndarray:
        rows = row_ids[:, 0]
        placements.append(rows.tolist())
        actual = sequential_matmul(inputs[rows], weight)
        np.testing.assert_array_equal(actual.view(np.uint64), expected[rows].view(np.uint64))
        return actual

    size = shape["m"]
    assert_row_invariant(
        project, lambda m: np.arange(m)[:, None], (1, 2, size), probe_rows=range(size)
    )
    assert placements == [batch["rows"] for batch in vector["batches"]]
    for batch in vector["batches"]:
        assert batch["rows"][batch["slot"]] == batch["probe"]
