import json
from dataclasses import replace
from pathlib import Path

import pytest
from mbi.prompts import (
    PROMPT_COUNT,
    PROMPT_SEED,
    build_prompts,
    dumps_prompts,
    file_sha256,
    load_prompts,
    repo_prompts_path,
)
from mbi.types import PromptCategory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "prompts.jsonl"
DIGEST = ROOT / "data" / "prompts.sha256"


def test_committed_set_matches_the_generator() -> None:
    prompts = build_prompts()
    assert len(prompts) == PROMPT_COUNT
    assert prompts[0].prompt_id == "p000"
    assert prompts[-1].index == PROMPT_COUNT - 1
    rendered = dumps_prompts(prompts)
    assert DATA.read_text(encoding="utf-8") == rendered
    assert DIGEST.read_text(encoding="utf-8").strip() == file_sha256(DATA)
    assert load_prompts(repo_prompts_path()) == prompts
    assert build_prompts(seed=PROMPT_SEED) == prompts


def test_categories_include_long_and_shared_prefix() -> None:
    categories = {prompt.category for prompt in build_prompts()}
    assert categories == set(PromptCategory)
    long_ones = [prompt for prompt in build_prompts() if prompt.category is PromptCategory.LONG]
    assert long_ones
    assert all(len(prompt.text.split()) > 40 for prompt in long_ones)
    shared = [p for p in build_prompts() if p.category is PromptCategory.SHARED_PREFIX]
    assert shared
    assert len({prompt.text.split("Question", 1)[0] for prompt in shared}) == 1


def test_loader_skips_blank_lines_and_rejects_junk(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    prompt = replace(build_prompts(1)[0], text="first\u2028second")
    path.write_text("\n" + dumps_prompts([prompt]), encoding="utf-8")
    assert load_prompts(path) == (prompt,)
    path.write_text("\n{\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"prompts\.jsonl:2:"):
        load_prompts(path)
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prompts(path)
    with pytest.raises(ValueError):
        build_prompts(0)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("index", 0, "expected index 1"),
        ("index", True, "expected index 1"),
        ("index", 1.5, "expected index 1"),
        ("prompt_id", "p000", "duplicate prompt_id"),
        ("category", "typo", "'typo' is not a valid PromptCategory"),
        ("text", None, "text must be a nonempty string"),
    ],
)
def test_prompt_identity_error_points_to_the_input_line(
    tmp_path: Path, field: str, value: object, error: str
) -> None:
    path = tmp_path / "prompts.jsonl"
    first, second = dumps_prompts(build_prompts(2)).splitlines()
    changed = {**json.loads(second), field: value}
    path.write_text(f"{first}\n\n{json.dumps(changed)}\n")
    with pytest.raises(ValueError, match=rf"prompts\.jsonl:3: {error}"):
        load_prompts(path)
