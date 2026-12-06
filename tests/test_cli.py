from pathlib import Path

from mbi.cli import main
from mbi.prompts import build_prompts, dumps_prompts
from mbi.store import read_run


def test_run_writes_a_diverging_sweep(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(5)), encoding="utf-8")
    out = tmp_path / "runs" / "fake.jsonl"
    code = main(
        [
            "run",
            "--prompts",
            str(prompts),
            "--batch-sizes",
            "1,4",
            "--slots",
            "0,last",
            "--max-tokens",
            "4",
            "--limit",
            "2",
            "--diverge-at",
            "1",
            "--model",
            "toy",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    manifest, records = read_run(out)
    assert manifest.model == "toy"
    assert len(records) == 6
    solo = next(item for item in records if item.batch_size == 1 and item.prompt_id == "p000")
    wide = next(
        item
        for item in records
        if item.batch_size == 4 and item.slot == 0 and item.prompt_id == "p000"
    )
    assert solo.completion.token_ids != wide.completion.token_ids


def test_bad_batch_size_is_a_usage_error(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(2)), encoding="utf-8")
    code = main(
        [
            "run",
            "--prompts",
            str(prompts),
            "--batch-sizes",
            "0",
            "--out",
            str(tmp_path / "out.jsonl"),
        ]
    )
    assert code == 2
