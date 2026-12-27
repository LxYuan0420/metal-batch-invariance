"""The row study publishes an interpretable table and a matching raw file."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mbi import cli
from mbi.microbench import row_ops


def test_cli_lists_the_first_tested_difference_and_native_word_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def measured(*, quick: bool) -> dict[str, object]:
        assert quick
        series = []
        for op, mismatches in (("softmax", [0, 0, 0]), ("lm_head", [0, 1, 0])):
            series.append(
                {
                    "op": op,
                    "hidden_size": 4,
                    "dtype": "float16",
                    "output_width": 4,
                    "first_tested_mismatch_M": 3 if any(mismatches) else None,
                    "measurements": [
                        {"m": 1, "slots": [0], "mismatches": [0]},
                        {"m": 3, "slots": [0, 1, 2], "mismatches": mismatches},
                    ],
                }
            )
        return {
            "series": series,
            "runtime": {"device_name": "Test GPU", "mlx_version": "1", "mlx_metal_version": "2"},
        }

    monkeypatch.setattr(row_ops, "measure", measured)
    target = tmp_path / "results" / "study.json"
    assert cli.main(["bench", "--op", "row_ops", "--quick", "--out", str(target)]) == 0
    assert json.loads(target.read_text()) == measured(quick=True)
    table = target.with_suffix(".md").read_text()
    assert "Test GPU with MLX 1 and MLX Metal 2" in table
    assert (
        "| softmax | 4 | float16 | 4 | none | 0/16 | No kernel needed for tested slots |" in table
    )
    assert "| lm_head | 4 | float16 | 4 | 3 | 1/16 | Different bits |" in table


@pytest.mark.parametrize(
    ("name", "opts", "status", "message"),
    [
        ("out.MD", [], 2, ".json"),
        ("out.json", ["--repeats", "2"], 2, "--repeats"),
        ("out.json", ["--compare-locked"], 2, "--compare-locked"),
        ("out.json", ["--m-range", "1:4"], 2, "--m-range"),
        ("out.json", [], 1, "Metal"),
    ],
)
def test_base_cli_validates_before_optional_runtime(
    tmp_path: Path, name: str, opts: list[str], status: int, message: str
) -> None:
    target = tmp_path / "nested" / name
    result = subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            "-m",
            "mbi",
            "bench",
            "--op",
            "row_ops",
            *opts,
            "--out",
            str(target),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == status
    assert message in result.stderr and "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "command", [("bench", "--op", "row_ops"), ("bench", "--op", "sdpa"), ("perf",)]
)
def test_directory_output_preserves_existing_json(
    command: tuple[str, ...],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "study.json"
    out.write_bytes(b"previous measurement")
    report = out.with_suffix(".md")
    report.mkdir()
    args = [*command, "--out", str(out)]
    if command == ("perf",):
        monkeypatch.setattr(cli, "open_backend", lambda *a, **kw: pytest.fail("opened backend"))
        args += [
            "--report",
            str(report),
            "--batch-sizes",
            "1",
            "--max-tokens",
            "1",
            "--repeats",
            "2",
        ]
    assert cli.main(args) == 2
    assert str(report) in capsys.readouterr().err
    assert out.read_bytes() == b"previous measurement"
    assert report.is_dir()
