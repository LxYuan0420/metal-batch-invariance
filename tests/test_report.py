import json
from pathlib import Path

from mbi.backends.fake import FakeBackend
from mbi.metrics import compare_to_reference, summarize
from mbi.prompts import build_prompts
from mbi.report import render_json, render_markdown, write_report
from mbi.runner import sweep
from mbi.types import Sampling


def test_report_is_a_function_of_the_pairs(tmp_path: Path) -> None:
    records = sweep(
        FakeBackend(diverge_at=2),
        build_prompts(3),
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=4),
        limit=1,
    )
    pairs = compare_to_reference(records)
    summary = summarize(pairs)
    text = render_markdown(summary, pairs)
    assert text == render_markdown(summary, pairs)
    assert "First divergence" in text
    assert "| 2 | 1 |" in text
    payload = json.loads(render_json(summary, pairs))
    assert payload["summary"]["n_identical"] == 0
    assert payload["pairs"][0]["first_divergence"] == 2
    markdown, document = write_report(tmp_path, summary, pairs)
    assert markdown.read_text(encoding="utf-8") == text
    assert document.suffix == ".json"


def test_real_mlx_fixture_explains_partial_kl_for_report_and_compare(tmp_path: Path) -> None:
    from mbi.cli import main
    from mbi.store import read_run

    fixture = Path(__file__).parent / "fixtures" / "mlx-lm-qwen2.5-smoke.jsonl"
    manifest, records = read_run(fixture)
    assert manifest.notes == ("partial_kl=unavailable",)
    assert [r.batch_size for r in records] == [1, 2, 4, 8, 16, 32]
    assert all(
        len(r.completion.chosen_logprobs) == 4 and not r.completion.top_logprobs for r in records
    )
    # Old runs stored one empty top-k list per token and carried no capability note.
    header, *generations = fixture.read_text().splitlines()
    old_header = json.loads(header)
    del old_header["notes"]
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join([json.dumps(old_header), *generations]) + "\n")
    report = tmp_path / "report.md"
    assert main(["report", str(old), "--report", str(report)]) == 0
    assert "Mean partial KL: n/a (backend does not return top-k)" in report.read_text()

    reference = tmp_path / "fake.jsonl"
    assert (
        main(
            [
                "run",
                "--backend",
                "fake",
                "--batch-sizes",
                "1",
                "--limit",
                "1",
                "--out",
                str(reference),
            ]
        )
        == 0
    )
    assert main(["compare", str(reference), str(fixture), "--report", str(report)]) == 0
    assert "Mean partial KL: n/a (backend does not return top-k)" in report.read_text()
