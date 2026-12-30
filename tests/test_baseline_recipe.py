"""Exercise the published recipe with CPU generation in place of the offline engine."""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mbi import cli, sweep
from mbi.backends.fake import FakeBackend
from mbi.store import read_run
from mbi.sweep_report import read_sweep_cells

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/baseline-2027-01"


def test_stock_recipe_checks_each_variant_before_replacing_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = runpy.run_path(str(STUDY / "measure.py"))["main"]
    entries = json.loads((STUDY / "checkpoints.json").read_text())[:2]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints.json").write_text(json.dumps(entries))
    (tmp_path / "configs").mkdir()
    config = ROOT / "configs/quick.toml"
    axes = sweep.load_spec(config)
    (tmp_path / "configs/full.toml").write_bytes(config.read_bytes())
    monkeypatch.setitem(main.__globals__, "STUDY", tmp_path)
    monkeypatch.setitem(main.__globals__, "prepare", lambda entry: None)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "10")
    monkeypatch.setenv("MBI_VLLM_MAX_NUM_BATCHED_TOKENS", "1")

    # Keep the real run and sweep commands, including their manifest and index writes.
    monkeypatch.setattr(sweep, "open_backend", lambda *args, **kwargs: FakeBackend())
    monkeypatch.setattr(cli, "open_backend", lambda *args, **kwargs: FakeBackend())
    tokenizer = SimpleNamespace(from_pretrained=lambda model: None)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=tokenizer))
    stale = False

    def launch(
        command: list[str | Path], *, check: bool, env: dict[str, str] | None = None
    ) -> None:
        if env is None:  # The final reporting commands have separate integration tests.
            return
        assert check and env["HF_HUB_OFFLINE"] == "1"
        args = list(map(str, command[3:]))
        if stale and args[0] == "sweep" and "8bit" in Path(args[1]).read_text():
            return  # Leave the previous variant's complete, equally sized index in place.
        with monkeypatch.context() as process:
            process.setattr(os, "environ", env)
            assert cli.main(args) == 0

    monkeypatch.setitem(main.__globals__, "subprocess", SimpleNamespace(run=launch))
    main()
    raw = tmp_path / "runs/baseline-177/raw"
    cells = list(read_sweep_cells(raw))
    assert {run.cell.checkpoint for run in cells} == {entry["checkpoint"] for entry in entries}
    control = raw.parent / "control-qwen05-4bit.jsonl"
    manifest, rows = read_run(control)
    assert manifest.repeat_control == 2 and rows
    for recorded in [manifest, *(run.manifest for run in cells)]:
        assert not recorded.invariant.enabled
        assert dict(recorded.env) == {
            "VLLM_METAL_MULTIMODAL_MODE": "text-only",
            "VLLM_NO_USAGE_STATS": "1",
            "MBI_VLLM_KV_CACHE_MEMORY_BYTES": str(entries[0]["kv_cache_memory_bytes"]),
            "MBI_VLLM_MAX_MODEL_LEN": str(max(axes.length_buckets) + axes.max_tokens),
        }

    stale = True
    before = {path: path.read_bytes() for path in (raw / "index.json", control)}
    with pytest.raises(ValueError, match="Unexpected cell index"):
        main()
    assert all(path.read_bytes() == content for path, content in before.items())

    # A failed index replacement must also leave the previous control intact.
    stale = False
    replace = Path.replace

    def fail_index_commit(source: Path, destination: str | os.PathLike[str]) -> Path:
        if source.name == "combined.json":
            raise OSError("index unavailable")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", fail_index_commit)
    with pytest.raises(OSError, match="index unavailable"):
        main()
    assert all(path.read_bytes() == content for path, content in before.items())
