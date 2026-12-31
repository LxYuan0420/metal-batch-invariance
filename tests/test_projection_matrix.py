"""Exercise the ablation runner with a CPU projection that changes its winner at B>1."""

from __future__ import annotations

import importlib.machinery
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

    def named_modules(self) -> list[tuple[str, Any]]:
        return [("", self.layers), *self.layers.items()]


@pytest.fixture
def cpu_modules(monkeypatch: pytest.MonkeyPatch) -> dict[str, SimpleNamespace]:
    """Use NumPy arrays for model-local operator selection on CPU."""
    nn = SimpleNamespace(
        Module=object,
        Linear=Linear,
        Embedding=Embedding,
        QuantizedLinear=type(None),
        QuantizedEmbedding=type(None),
    )
    modules = {
        "mlx.core": SimpleNamespace(float16=np.float16, bfloat16=object()),
        "mlx.nn": nn,
    }
    monkeypatch.setattr(ops, "import_module", modules.__getitem__)
    monkeypatch.setattr(ops, "locked_matmul", np.matmul)
    return modules


def test_expert_selection_and_weighting(cpu_modules: dict[str, SimpleNamespace]) -> None:
    class Qwen(Model):
        __module__ = "mlx_lm.models.qwen3_moe"

    def softmax(x: np.ndarray, *, axis: int, precise: bool) -> np.ndarray:
        assert precise
        exp = np.exp(x)
        return exp / exp.sum(axis=axis, keepdims=True)

    # Expert i returns i+1. The two rows use the same experts in opposite order.
    experts = SimpleNamespace(
        up_proj=lambda x, ids: (ids[..., None, None] + 1).astype(x.dtype),
        gate_proj=lambda x, ids: np.ones_like(x[..., :1]),
        activation=np.multiply,
        down_proj=lambda x, ids: x,
    )
    block = SimpleNamespace(
        gate=lambda x: x, top_k=2, norm_topk_prob=True, switch_mlp=experts, sharding_group=None
    )
    cpu_modules[Qwen.__module__] = SimpleNamespace(Qwen3MoeSparseMoeBlock=type(block))
    mx = cpu_modules["mlx.core"]
    mx.softmax, mx.argsort, mx.take_along_axis = softmax, np.argsort, np.take_along_axis
    model = Qwen()
    model.layers.update(mlp=block)
    plan = ops.ProjectionPlan(model)
    assert plan.available == ("matmul", "moe")
    assert plan.select(()) == ("matmul",)
    with plan.use(("moe",)):
        output = model.layers["mlp"](np.log([[[1, 3, 2]], [[1, 2, 3]]]))
        plan.check_generation()
        np.testing.assert_allclose(output, [[[2.4]], [[2.6]]])
    assert model.layers["mlp"] is block
    block.sharding_group = object()
    with pytest.raises(ValueError, match="unsharded"):
        plan.select(("moe",))
    with pytest.raises(ValueError, match="VLLM-METAL"):
        ops.parse_ops("moe", backend="vllm-metal")


@pytest.mark.usefixtures("cpu_modules")
def test_dense_swap_alone_fixes_the_batch_winner_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Model()
    originals = model.layers.copy()
    tokenizer = SimpleNamespace(encode=lambda _prompt, **kw: [0, 1])

    def generate(model: Model, _: object, tokens: list[list[int]], sampling: object) -> object:
        assert not invariant.is_enabled() and mlx_sampling.batch_options() == {}
        embed, linear = model.layers["embed"], model.layers["linear"]
        x = embed(np.asarray(tokens)).sum(axis=1, keepdims=True)
        ids = embed.as_linear(linear(x)).argmax(axis=-1)
        return SimpleNamespace(
            token_ids=ids.tolist(), logprobs=[[0.0]] * len(x), texts=[""] * len(x)
        )

    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: importlib.machinery.ModuleSpec(name, None)
    )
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
    direct = tmp_path / "direct.jsonl"
    report = tmp_path / "report.md"
    cmd = [
        "run",
        "--backend",
        "mlx-lm",
        "--model",
        "test",
        "--ops",
        "matmul",
        "--out",
        str(direct),
        "--report",
        str(report),
        "--limit",
        "2",
        "--batch-sizes",
        "1,32",
        "--slots",
        "0",
    ]
    with monkeypatch.context() as change:
        change.setattr(
            model.args, "layer_types", ["full_attention", "sliding_attention"], raising=False
        )
        assert main([*cmd, "--ops", "unpad"]) == 2
        assert not direct.exists()
    assert main(cmd) == 0
    assert model.layers == originals
    assert "Operations: mlx_lm.matmul" in report.read_text()
    assert read_run(direct)[0].invariant.swapped_ops == ("mlx_lm.matmul",)
    assert main(["compare", str(out / "stock.jsonl"), str(direct), "--report", str(report)]) == 0
    assert "Reference operations: stock" in report.read_text()
    assert "Candidate operations: mlx_lm.matmul" in report.read_text()
    assert main(["replay", str(out / "matmul.jsonl"), "--out", str(tmp_path / "again")]) == 0
    active, rows = read_run(tmp_path / "again")
    assert active.invariant.swapped_ops == ("mlx_lm.matmul",)
    assert [r.completion.token_ids for r in rows] == [(1,)] * 4
    assert model.layers == originals
