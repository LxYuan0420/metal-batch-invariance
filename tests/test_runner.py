from pathlib import Path

import pytest
from mbi.backends.fake import FakeBackend
from mbi.prompts import build_prompts, dumps_prompts
from mbi.runner import run_to_path, sweep
from mbi.store import read_run
from mbi.types import Completion, Sampling


def test_sweep_tokens_do_not_depend_on_the_clock(tmp_path: Path) -> None:
    prompts = build_prompts(6)
    path = tmp_path / "prompts.jsonl"
    path.write_text(dumps_prompts(prompts), encoding="utf-8")
    sampling = Sampling(max_tokens=4)
    backend = FakeBackend(diverge_at=1, slot_flip=0)
    kwargs = {
        "prompts_path": path,
        "model": None,
        "quantization": None,
        "batch_sizes": (1, 4),
        "slot_spec": "0,last",
        "sampling": sampling,
        "limit": 2,
        "created_at": "2026-01-01T00:00:00Z",
    }
    first_manifest, first = run_to_path(backend, out=tmp_path / "a.jsonl", **kwargs)
    second_manifest, second = run_to_path(backend, out=tmp_path / "b.jsonl", **kwargs)
    assert [item.completion.token_ids for item in first] == [
        item.completion.token_ids for item in second
    ]
    assert first_manifest == second_manifest
    loaded_manifest, loaded = read_run(tmp_path / "a.jsonl")
    assert loaded_manifest == first_manifest
    assert loaded[0].completion.token_ids == first[0].completion.token_ids
    by_key = {(item.prompt_id, item.batch_size, item.slot): item for item in first}
    solo = by_key[("p000", 1, 0)].completion.token_ids
    assert by_key[("p000", 4, 0)].completion.token_ids != solo
    assert by_key[("p000", 4, 3)].completion.token_ids == solo


def test_store_rejects_a_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"record_type":"note"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="record_type"):
        read_run(path)
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not an object"):
        read_run(path)
    path.write_text('{"record_type":"generation","prompt_id":"p"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_run(path)
    path.write_text('{"record_type":"manifest"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        read_run(path)


def test_backend_must_return_one_row_per_prompt() -> None:
    class Short:
        name = "short"

        def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            return ()

        def close(self) -> None:
            return None

    with pytest.raises(RuntimeError):
        sweep(
            Short(),
            build_prompts(1),
            batch_sizes=(1,),
            slot_spec="0",
            sampling=Sampling(max_tokens=2),
        )
    with pytest.raises(ValueError):
        sweep(
            FakeBackend(),
            build_prompts(1),
            batch_sizes=(1,),
            slot_spec="0",
            sampling=Sampling(),
            limit=0,
        )
