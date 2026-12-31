"""Exercise the cache-specific TOML boundary and isolate backend failures."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mbi import cache_sweep, invariant
from mbi.cli import main
from mbi.sweep import run_config

CONFIG = Path(__file__).parents[1] / "configs" / "kv.toml"


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("false, true", "0, 1", "prefix_caching"),
        ("false, true", "false, false", "duplicates"),
        ('"fp8"', '"fp16"', "kv_cache_dtype"),
        ("vllm-metal", "fake", "vllm-metal"),
        ("revision = ", "revision = 0 #", "revision"),
        ("prefix_caching", "batch_sizes", "cache sweeps require only"),
    ],
)
def test_bad_cache_config_fails_before_startup(
    tmp_path: Path, old: str, new: str, error: str
) -> None:
    config = tmp_path / "probe.toml"
    config.write_text(CONFIG.read_text().replace(old, new))
    with pytest.raises(ValueError, match=error):
        run_config(config, tmp_path)


def test_cache_cli_runs_matrix_and_preserves_previous_result_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(invariant.ENV_VAR, "1")
    monkeypatch.setattr(cache_sweep, "_snapshot", lambda model, revision: "local")
    arms = []

    def run(cmd: list[str], *, env: dict[str, str], timeout: int, check: bool) -> None:
        assert env[invariant.ENV_VAR] == "1" and check and timeout > 0
        assert cmd[2:4] == ["mbi.cache_sweep", "local"]
        dtype, caching, target = cmd[-3:]
        arms.append((dtype, caching))
        if len(arms) > 4:
            raise subprocess.TimeoutExpired(cmd, timeout)
        data = {"unsupported": "fp8"} if dtype == "fp8" else {"comparisons": []}
        Path(target).write_text(json.dumps(data))

    monkeypatch.setattr(cache_sweep, "run", run)
    argv = ["sweep", str(CONFIG), "--out", str(tmp_path)]
    assert main(argv) == 0
    path = tmp_path / "cache-reuse.json"
    original = path.read_bytes()
    report = json.loads(original)
    assert report["invariant"] is True
    assert arms == [("bfloat16", "0"), ("bfloat16", "1"), ("fp8", "0"), ("fp8", "1")]
    assert [cell["prefix_caching"] for cell in report["cells"]] == [False, True] * 2
    assert main(argv) == 1
    assert path.read_bytes() == original


def test_only_explicit_metal_fp8_rejections_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(**options: Any) -> None:
        assert options["enable_prefix_caching"] is True
        raise NotImplementedError(message)

    monkeypatch.setattr(cache_sweep, "_vllm_symbols", lambda: (reject, object))
    message = "vllm-metal does not support --kv-cache-dtype fp8: unsupported layout"
    assert cache_sweep._measure("toy", "fp8", True) == {"unsupported": message}
    message = "unrelated failure during fp8 startup"
    with pytest.raises(NotImplementedError, match="unrelated"):
        cache_sweep._measure("toy", "fp8", True)


@pytest.mark.parametrize(
    ("active", "tokens", "bindings", "error"),
    [
        (1, 256, (), "scheduler"),
        (2, 237, (), "scheduler"),
        (2, 256, ("vllm_metal.paged_decode",), "fixed projections"),
        (2, 256, ("vllm_metal.qmm_tile32",), "paged decode"),
    ],
)
def test_incomplete_worker_cannot_report_success(
    monkeypatch: pytest.MonkeyPatch,
    active: int,
    tokens: int,
    bindings: tuple[str, ...],
    error: str,
) -> None:
    closed = []
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="bfloat16", block_size=16),
        scheduler_config=SimpleNamespace(max_num_seqs=active, max_num_batched_tokens=tokens),
    )
    engine = SimpleNamespace(
        llm_engine=SimpleNamespace(
            vllm_config=config, engine_core=SimpleNamespace(shutdown=lambda: closed.append(True))
        )
    )
    monkeypatch.setattr(cache_sweep, "_vllm_symbols", lambda: (object, object))
    monkeypatch.setattr(cache_sweep, "_open_engine", lambda *args, **kwargs: (engine, bindings))
    with invariant.use_invariant(), pytest.raises(RuntimeError, match=error):
        cache_sweep._measure("toy", "bfloat16", True)
    assert closed == [True]
