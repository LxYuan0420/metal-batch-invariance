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
