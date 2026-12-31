"""Compare every prompt position against independent Qwen3 MoE forwards on Metal."""

import json
import shutil
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from mbi.cli import main
from mbi.invariant.ops import ProjectionPlan
from mbi.metal_probe import metal_status
from mbi.store import read_run

pytestmark = pytest.mark.metal


def _model(dtype: str, quantized: bool) -> tuple[Any, dict[str, Any]]:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    qwen = import_module("mlx_lm.models.qwen3_moe")
    args = qwen.ModelArgs(
        model_type="qwen3_moe",
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        moe_intermediate_size=256,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=1,
        head_dim=64,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        max_position_embeddings=2048,
        norm_topk_prob=True,
    )
    high, low = mx.random.state[0].tolist()
    try:
        mx.random.seed(248)
        model = qwen.Model(args)
        model.set_dtype(mx.float16 if dtype == "float16" else mx.bfloat16)
        model.eval()
        if quantized:
            return import_module("mlx_lm.utils").quantize_model(
                model, asdict(args), group_size=64, bits=4, quant_predicate=model.quant_predicate
            )
        return model, asdict(args)
    finally:
        mx.random.seed((high << 32) | low)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("quantized", [False, True], ids=["dense", "affine"])
def test_qwen3_moe_batch_invariance(dtype: str, quantized: bool) -> None:
    model, _ = _model(dtype, quantized)
    mx = import_module("mlx.core")
    tokens = mx.random.randint(0, model.args.vocab_size, (32, 5), key=mx.random.key(42))
    plan = ProjectionPlan(model)
    projection = "qmm" if quantized else "matmul"
    assert set(plan.available) == {"moe", projection}
    blocks = [layer.mlp for layer in model.layers]
    for arm in ((), (projection,), ("moe",), plan.available):
        with plan.use(arm):
            solo = mx.concatenate([model(row[None]) for row in tokens])
            plan.check_generation()
            assert mx.all(mx.isfinite(solo)).item()
            differences = []
            for size in range(1, len(tokens) + 1):
                batch = model(tokens[:size])
                plan.check_generation()
                changes = batch.view(mx.uint16) != solo[:size].view(mx.uint16)
                differences.append(mx.sum(changes).item())
            print(dtype, projection, arm or "stock", sum(differences), "different logit words")
            if arm == plan.available:
                assert not any(differences), differences
        for layer, original in zip(model.layers, blocks, strict=True):
            assert layer.mlp is original


@pytest.mark.parametrize("normalize", [True, False])
def test_tied_gate_uses_lowest_experts_with_model_weighting(normalize: bool) -> None:
    model, _ = _model("float16", False)
    mx = import_module("mlx.core")
    block = model.layers[0].mlp
    block.norm_topk_prob = normalize
    block.gate.weight = mx.zeros_like(block.gate.weight)
    x = mx.random.normal((1, 1, model.args.hidden_size), key=mx.random.key(42)).astype(mx.float16)
    # All eight probabilities are 1/8. Compute the two winning experts directly.
    values = block.switch_mlp(x, mx.array([[[0, 1]]], dtype=mx.uint32))
    weight = 1 / (block.top_k if normalize else block.num_experts)
    expected = (values * weight).sum(axis=-2)
    with ProjectionPlan(model).use(("moe",)):
        actual = model.layers[0].mlp(mx.repeat(x, 32, axis=0))
        assert mx.all(actual.view(mx.uint16) == expected.view(mx.uint16)).item()


def test_quantized_moe_ablation_replays(tiny_llama: Path, tmp_path: Path) -> None:
    model, config = _model("float16", True)
    checkpoint = tmp_path / "qwen"
    shutil.copytree(tiny_llama, checkpoint, ignore=shutil.ignore_patterns("*.safetensors*"))
    (checkpoint / "config.json").write_text(json.dumps(config))
    import_module("mlx_lm.utils").save_model(checkpoint, model)
    out = tmp_path / "ablation"
    args = [
        "ablate",
        "--model",
        str(checkpoint),
        "--out",
        str(out),
        "--limit",
        "2",
        "--max-tokens",
        "3",
        "--batch-size",
        "4",
        "--slot",
        "2",
    ]
    assert main(args) == 0
    source = out / "moe-qmm.jsonl"
    active, rows = read_run(source)
    assert active.invariant.swapped_ops == ("mlx_lm.moe", "mlx_lm.qmm")
    replay = tmp_path / "replay.jsonl"
    assert main(["replay", str(source), "--out", str(replay)]) == 0
    manifest, replayed = read_run(replay)
    assert manifest.invariant == active.invariant
    assert [r.completion for r in rows] == [r.completion for r in replayed]
