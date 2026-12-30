"""Exercise the baseline publication workflow without the external measurements."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest
from mbi import manifest
from mbi.baseline_report import write_summary
from mbi.cli import main
from scripts import result_sources
from scripts.reproduce_baseline import documents


def test_baseline_rebuilds_all_tables_from_an_offline_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake backend runs without the Metal packages installed on Ubuntu.
    revisions = {
        name: manifest.PackageRevision(version="1.2.3", commit=None)
        for name in ("vllm", "vllm-metal", "mlx", "mlx-lm", "numpy")
    }
    monkeypatch.setattr(manifest, "installed_packages", lambda: revisions)
    config = tmp_path / "test.toml"
    config.write_text(
        """backend = "fake"
quantizations = ["4bit", "8bit", "bf16"]
batch_sizes = [32]
slots = ["0", "last"]
length_buckets = [128, 511, 512, 513]
max_tokens = 2
prompt_count = 2
[models."Qwen2.5-0.5B-Instruct"]
4bit = "fake"
8bit = "fake"
bf16 = "fake"
"""
    )
    raw = tmp_path / "raw"
    assert main(["sweep", str(config), "--out", str(raw)]) == 0
    # A slot-zero change must count once in the pooled length and in the headline.
    cells = json.loads((raw / "index.json").read_text())["cells"]
    first = raw / f"{cells[0]['manifest_hash']}.jsonl"
    records = list(map(json.loads, first.read_text().splitlines()))
    candidate = next(r for r in records[1:] if r["batch_size"] == 32)
    candidate["token_ids"][1] += 1
    candidate["chosen_logprobs"][1] -= 0.5
    first.write_text("".join(json.dumps(r) + "\n" for r in records))

    control = tmp_path / "control-qwen05-4bit.jsonl"
    args = ["run", "--limit", "2", "--batch-sizes", "32", "--slots", "0", "--max-tokens", "2"]
    assert main([*args, "--repeat-control", "2", "--out", str(control)]) == 0
    assert main(["sweep-report", str(raw)]) == 0
    write_summary(raw, tmp_path, [control])

    template = Path(__file__).resolve().parents[1] / "results/baseline-2027-01/README.md"
    results = tmp_path / "results"
    folder = results / template.parent.name
    folder.mkdir(parents=True)
    readme = folder / template.name
    original = "Keep this paragraph.\n\n" + template.read_text()
    readme.write_text(original)
    aggregated = folder / "summary.json"
    aggregated.write_bytes((tmp_path / "summary.json").read_bytes())
    physical = folder / "sweep-report.json.gz"
    physical.write_bytes(gzip.compress((raw / "sweep-report.json").read_bytes()))
    monkeypatch.setattr(result_sources, "ROOT", tmp_path)
    (results / "sources.sha256").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(tmp_path)}\n"
            for p in (aggregated, physical)
        )
    )
    rebuilt = dict(documents(results))
    assert readme.read_text() == original
    text = rebuilt[readme]
    assert text.startswith("Keep this paragraph.")
    assert "| Qwen2.5-0.5B-Instruct | 4bit | 1/2 | 1 | 0.5 |" in text
    assert "| 128 | 12 | 11 | 11 |" in text
    assert "| 4-bit | 0.00000 | 0.00000 | 0.00000 |" in text
    assert "| vLLM-Metal | `1.2.3` |" in text
    assert rebuilt[folder / "summary.md"] == (tmp_path / "summary.md").read_text()
    assert rebuilt[folder / "sweep-report.md"] == (raw / "sweep-report.md").read_text()
    assert "Fixed-batch repeat controls" in rebuilt[folder / "summary.md"]
    assert "24/24 cells" in rebuilt[folder / "sweep-report.md"]
    assert set(folder.iterdir()) == {readme, aggregated, physical}
