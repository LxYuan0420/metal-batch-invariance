"""Compatibility snapshots of the Python exports and supported command-line invocations."""

from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import fields
from importlib import metadata
from pathlib import Path

import pytest
from mbi.cli import _parser
from mbi.invariant import InvariantRegistry, OpReplacement
from mbi.invariant.sampling import GreedySample

_REGISTRY_METHODS = {
    "register",
    "unregister",
    "registered_ops",
    "get",
    "supports",
    "enable",
    "disable",
    "is_enabled",
    "snapshot",
    "use_invariant",
    "init_batch_invariance",
}
_EXPORTS = {
    "mbi": {"__version__"},
    "mbi.invariant": _REGISTRY_METHODS
    | {
        "ENV_VAR",
        "KNOWN_OPS",
        "InvariantRegistry",
        "OpReplacement",
        "SupportsFn",
        "env_requested",
    },
    "mbi.invariant.sampling": {"GreedySample", "greedy_sample", "supports"},
    "mbi.kernels": {"metal_ops", "paged_decode", "plan", "quantized", "reference"},
    "mbi.kernels.metal_ops": {
        "locked_matmul",
        "padded_matmul",
        "split_k_matmul",
        "supports_matmul",
    },
    "mbi.kernels.paged_decode": {"fixed_paged_decode"},
    "mbi.kernels.quantized": {"invariant_qmm"},
    "mbi.kernels.plan": {"kv_chunks", "tile_spans"},
    "mbi.kernels.reference": {"sequential_matmul", "sequential_fma32"},
}


@pytest.mark.parametrize(("path", "names"), _EXPORTS.items())
def test_python_exports(path: str, names: set[str]) -> None:
    module = importlib.import_module(path)
    assert set(module.__all__) == names
    assert names <= set(dir(module))
    for name in names:
        assert getattr(module, name) is not None


def test_public_version_matches_installed_metadata() -> None:
    import mbi

    assert mbi.__version__ == metadata.version("metal-batch-invariance")


def test_public_registry_and_sampling_objects() -> None:
    assert {
        name for name in dir(InvariantRegistry) if not name.startswith("_")
    } == _REGISTRY_METHODS
    assert tuple(field.name for field in fields(OpReplacement)) == (
        "name",
        "target",
        "attr",
        "replacement",
        "supports",
    )
    assert tuple(field.name for field in fields(GreedySample)) == ("token_ids", "centered_logits")
    assert "chosen_logprobs" in dir(GreedySample)


@pytest.mark.parametrize(
    "invocation",
    [
        "run --backend fake --model model --quantization 4bit --prompts corpus.jsonl "
        "--batch-sizes 1,4 --max-num-seqs 4 --slots 0 --max-tokens 8 --top-logprobs 2 "
        "--seed 42 --limit 3 --repeat-control 2 --diverge-at 1 --out run.jsonl",
        "replay run.jsonl --prompts corpus.jsonl --out replay.jsonl",
        "sweep config.toml --out runs",
        "sweep-report runs",
        "report run.jsonl --report report.md --json report.json --plots figures",
        "compare ref.jsonl run.jsonl --report report.md --json report.json --plots figs",
    ],
)
def test_public_cli_accepts_existing_invocations(invocation: str) -> None:
    argv = invocation.split()
    args = _parser().parse_args(argv)
    assert args.command == argv[0]
    if args.command == "compare":
        assert (args.reference, args.candidate) == (Path("ref.jsonl"), Path("run.jsonl"))


def _base_cli(*args: str) -> subprocess.CompletedProcess[str]:
    # -S excludes site packages, including the test environment's NumPy and MLX.
    return subprocess.run(
        [sys.executable, "-E", "-S", "-m", "mbi", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )


def test_console_help_needs_only_the_base_install() -> None:
    result = _base_cli("--help")
    result.check_returncode()
    assert "usage: mbi" in result.stdout


@pytest.mark.parametrize(
    ("opts", "code", "message"),
    [
        ((), 1, "MLX is not installed"),
        (("--op", "quantized_matmul"), 1, "NumPy and Metal"),
        (("--op", "quantized_matmul", "--repeats", "2"), 2, "--repeats"),
        (("--op", "matmul"), 1, "NumPy and Metal"),
        (("--op", "matmul", "--repeats", "2"), 2, "--repeats"),
        (("--op", "matmul", "--compare-locked", "--repeats", "0"), 2, "--repeats"),
        (("--op", "sdpa"), 1, "Metal"),
        (("--op", "sdpa", "--repeats", "2"), 2, "--repeats"),
        (("--op", "sdpa", "--m-range", "1:4"), 2, "--m-range"),
        (("--op", "sdpa", "--compare-locked"), 2, "--compare-locked"),
        (("--op", "paged_decode"), 2, "paged decode heatmap requires matplotlib"),
        (("--op", "paged_decode", "--compare-locked"), 2, "--compare-locked"),
    ],
)
def test_base_bench_reports_invalid_use_and_missing_engines(
    opts: tuple[str, ...], code: int, message: str, tmp_path: Path
) -> None:
    target = tmp_path / "out.json"
    result = _base_cli("bench", *opts, "--out", str(target))
    assert result.returncode == code
    assert message in result.stderr and "Traceback" not in result.stderr
    assert not target.exists()


@pytest.mark.parametrize("command", ["report", "compare"])
def test_missing_plot_dependency_preserves_existing_reports(command: str, tmp_path: Path) -> None:
    fixture = str(Path(__file__).parent / "fixtures" / "fake-v1-0.jsonl")
    inputs = (fixture, fixture) if command == "compare" else (fixture,)
    report, document, plots = (tmp_path / name for name in ("out.md", "out.json", "plots"))
    for path in (report, document):
        path.write_text("previous result", encoding="utf-8")
    result = _base_cli(
        command, *inputs, "--report", str(report), "--json", str(document), "--plots", str(plots)
    )
    assert result.returncode == 2
    assert "--plots requires matplotlib" in result.stderr and "Traceback" not in result.stderr
    assert not plots.exists()
    assert report.read_text() == document.read_text() == "previous result"
