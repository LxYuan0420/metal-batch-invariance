"""Exercise the ablation runner with a CPU projection that changes its winner at B>1."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi import invariant
from mbi.backends import mlx_lm, mlx_sampling
from mbi.cli import main
from mbi.invariant import ops
from mbi.store import read_run


class Linear:
    weight = np.eye(2, dtype=np.float16)
    bias = np.array([0, 1], dtype=np.float16)

    def __contains__(self, name: str) -> bool:
        return name == "bias"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # Simulate a batch-dependent dense dispatch at the call site.
        return x + (self.bias if len(x) == 1 else self.bias[::-1])


class Embedding:
    weight = np.eye(2, dtype=np.float16)

    def __contains__(self, name: str) -> bool:
        return False

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        return self.weight[tokens]

    def as_linear(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T


class Model:
    __module__ = "mlx_lm.models.llama"
    args = SimpleNamespace(tie_word_embeddings=True)

    def __init__(self) -> None:
        self.layers: dict[str, Any] = {"embed": Embedding(), "linear": Linear()}

    def leaf_modules(self) -> dict[str, Any]:
        return self.layers.copy()

    def modules(self) -> list[Any]:
        return list(self.layers.values())

    def update_modules(self, layers: dict[str, Any]) -> None:
        self.layers.update(layers)


def test_dense_swap_alone_fixes_the_batch_winner_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Model()
    originals = model.leaf_modules()
    tokenizer = SimpleNamespace(encode=lambda _prompt, **kw: [0, 1])

    def generate(model: Model, _: object, tokens: list[list[int]], sampling: object) -> object:
        assert not invariant.is_enabled() and mlx_sampling.batch_options() == {}
        embed, linear = model.layers["embed"], model.layers["linear"]
        x = embed(np.asarray(tokens)).sum(axis=1, keepdims=True)
        ids = embed.as_linear(linear(x)).argmax(axis=-1)
        return SimpleNamespace(
            token_ids=ids.tolist(), logprobs=[[0.0]] * len(x), texts=[""] * len(x)
        )

    class Module:
        is_module = staticmethod(callable)

    def tree_map(fn: Any, layers: dict[str, Any], *, is_leaf: Any) -> dict[str, Any]:
        return {key: fn(m) for key, m in layers.items() if is_leaf(m)}

    nn = SimpleNamespace(
        Module=Module,
        Linear=Linear,
        Embedding=Embedding,
        QuantizedLinear=type(None),
        QuantizedEmbedding=type(None),
    )
    modules = {
        "mlx.core": SimpleNamespace(float16=np.float16, bfloat16=object()),
        "mlx.nn": nn,
        "mlx.utils": SimpleNamespace(tree_map=tree_map),
    }
    monkeypatch.setattr(ops, "import_module", modules.__getitem__)
    monkeypatch.setattr(ops, "locked_matmul", np.matmul)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(mlx_lm.MlxLmBackend, "_loaded", lambda _: (model, tokenizer))
    monkeypatch.setattr(mlx_lm, "_batch_generate", generate)

    out = tmp_path / "experiment"
    args = ["ablate", "--model", "test", "--out", str(out), "--limit", "2"]
    with monkeypatch.context() as change:
        change.setattr(Linear, "weight", np.eye(2, dtype=np.float32))
        assert main(args) == 2
        assert not out.exists()
    assert main([*args, "--ops", "qmm"]) == 2
    assert main(args) == 0
    assert model.layers == originals
    assert (out / "ablation.md").read_text().endswith("- matmul\n")
    assert main(args) == 2
    assert main(["replay", str(out / "matmul.jsonl"), "--out", str(tmp_path / "again")]) == 0
    active, rows = read_run(tmp_path / "again")
    assert active.invariant.swapped_ops == ("mlx_lm.matmul",)
    assert [r.completion.token_ids for r in rows] == [(1,)] * 4
    assert model.layers == originals
