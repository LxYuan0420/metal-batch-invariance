"""Check the batch's first observable output on the real MLX-LM decode stream."""

import importlib
import json
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Any

import pytest
from mbi import invariant
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.cli import main
from mbi.types import Sampling

pytestmark = pytest.mark.metal


def test_perf_times_selected_ops_with_stock_sampling(tiny_llama: Path, tmp_path: Path) -> None:
    out = tmp_path / "perf.json"
    args = [
        "perf",
        "--backend",
        "mlx-lm",
        "--model",
        str(tiny_llama),
        "--ops",
        "unpad",
        "--batch-sizes",
        "2",
        "--max-tokens",
        "2",
        "--warmups",
        "1",
        "--repeats",
        "6",
        "--out",
        str(out),
    ]
    llama = importlib.import_module("mlx_lm.models.llama")
    native = llama.scaled_dot_product_attention
    for flags, expected in [([], ["on"]), (["--compare"], ["off", "on"])]:
        assert main([*args, *flags]) == 0
        modes = json.loads(out.read_bytes())["modes"]
        assert [row["mode"] for row in modes] == expected
        for row in modes:
            assert row["swapped_ops"] == (["mlx_lm.unpad"] if row["mode"] == "on" else [])
            assert len(row["trials"]) == 6
        assert llama.scaled_dot_product_attention is native
        assert not invariant.is_enabled()


@pytest.mark.parametrize("invariant_mode", [False, True])
def test_first_output_precedes_remaining_decode_steps(
    tiny_llama: Path, monkeypatch: pytest.MonkeyPatch, invariant_mode: bool
) -> None:
    generator = importlib.import_module("mlx_lm.generate").BatchGenerator
    next_generated = generator.next_generated
    events: list[str] = []

    def record_step(instance: Any) -> Any:
        rows = next_generated(instance)
        if any(row.finish_reason != "stop" for row in rows):
            events.append("output step")
        return rows

    monkeypatch.setattr(generator, "next_generated", record_step)
    prompts = ["red </s>", "<s> blue"]
    settings = Sampling(max_tokens=3)
    with (
        closing(MlxLmBackend(str(tiny_llama))) as backend,
        invariant.use_invariant() if invariant_mode else nullcontext(),
    ):
        reference = backend.generate(prompts, sampling=settings)
        events.clear()
        measured = backend.generate_timed(
            prompts, sampling=settings, on_first_token=lambda: events.append("first")
        )
        assert measured == reference
        assert reference[0].token_ids == ()
        assert reference[1].token_ids == (3, 3, 3)
        assert events == ["output step", "first", "output step", "output step"]

        events.clear()
        rows = backend.generate_timed(
            ["red </s>"], sampling=settings, on_first_token=lambda: events.append("first")
        )
        assert rows[0].token_ids == ()
        assert events == []
