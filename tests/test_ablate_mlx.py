"""Exercise projection ablation on a real partially quantized, tied MLX-LM model."""

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mbi.invariant.ops import ProjectionPlan
from mbi.kernels.metal_ops import locked_matmul
from mbi.kernels.quantized import invariant_qmm
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits

pytestmark = pytest.mark.metal


@pytest.mark.parametrize("quantize_tied", [False, True], ids=["dense-readout", "quantized-readout"])
def test_model_local_projection_arms_and_exception_restoration(
    tiny_llama: Path, quantize_tied: bool
) -> None:
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    model, _ = importlib.import_module("mlx_lm.utils").load_model(tiny_llama)
    model.set_dtype(mx.float16)
    attn = model.layers[0].self_attn
    embedding = model.model.embed_tokens

    def sample(shape: tuple[int, ...], seed: int) -> Any:
        return mx.random.normal(shape, key=mx.random.key(seed), dtype=mx.float16) * 0.125

    # Replace zeroed fixture projections locally. Nonzero linear bias is separate from affine bias.
    for seed, layer in enumerate((attn.q_proj, attn.k_proj, embedding)):
        layer.weight = sample(layer.weight.shape, seed)
    attn.q_proj.bias = sample((attn.q_proj.weight.shape[0],), 3)
    attn.k_proj.bias = sample((attn.k_proj.weight.shape[0],), 4)

    quantized = {"model.layers.0.self_attn.q_proj"}
    if quantize_tied:
        quantized.add("model.embed_tokens")
    nn.quantize(model, group_size=64, bits=4, class_predicate=lambda path, _: path in quantized)
    quant, dense, tied = attn.q_proj, attn.k_proj, model.model.embed_tokens
    assert isinstance(quant, nn.QuantizedLinear) and isinstance(dense, nn.Linear)
    assert isinstance(tied, nn.QuantizedEmbedding if quantize_tied else nn.Embedding)

    plan = ProjectionPlan(model)
    assert set(plan.available) == {"matmul", "qmm"}
    tokens = mx.array([[1, 2, 3], [3, 2, 1]], dtype=mx.int32)

    def words(x: Any) -> np.ndarray:
        assert x.dtype == mx.float16
        return np.asarray(output_bits(mx, x))

    stock_logits, lookup = words(model(tokens)), words(tied(tokens))
    # vLLM wraps self_attn after loading the model and bypasses the MLX tree.
    block = model.layers[0]
    with plan.bind(plan.available):
        assert attn.k_proj.out_features == dense.weight.shape[0]
        block.self_attn = nn.Module()
        object.__setattr__(block.self_attn, "_inner", attn)
    assert attn.q_proj is quant and attn.k_proj is dense
    assert block.self_attn._inner is attn
    block.self_attn = attn
    originals = {path: id(module) for path, module in model.named_modules()}
    for op in plan.available:
        with plan.use((op,)):
            assert (attn.q_proj is not quant) == (op == "qmm")
            assert (attn.k_proj is not dense) == (op == "matmul")
            assert (model.model.embed_tokens is not tied) == (
                op == ("qmm" if quantize_tied else "matmul")
            )
            mx.eval(model(tokens))
            plan.check_generation()

    activations = sample((2, 3, model.args.hidden_size), 5)
    rows = activations.reshape(-1, model.args.hidden_size)

    def fixed_qmm(layer: Any) -> Any:
        return invariant_qmm(rows, layer.weight, layer.scales, layer.biases, group_size=64, bits=4)

    expected = (
        fixed_qmm(quant) + quant.bias,
        locked_matmul(rows, dense.weight.T) + dense.bias,
        fixed_qmm(tied) if quantize_tied else locked_matmul(rows, tied.weight.T),
    )
    with pytest.raises(InterruptedError, match="stop the experiment"), plan.use(("qmm", "matmul")):
        np.testing.assert_array_equal(words(model.model.embed_tokens(tokens)), lookup)
        mx.eval(model.model(tokens))
        # The transformer ran, but embedding lookup must not count as the tied output projection.
        with pytest.raises(RuntimeError, match="every selected projection"):
            plan.check_generation()
        mx.eval(model(tokens))
        plan.check_generation()

        actual = (
            attn.q_proj(activations),
            attn.k_proj(activations),
            model.model.embed_tokens.as_linear(activations),
        )
        for output, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(words(output), words(reference.reshape(2, 3, -1)))
        # Only three leaves ran since the previous successful generation check.
        with pytest.raises(RuntimeError, match="every selected projection"):
            plan.check_generation()
        raise InterruptedError("stop the experiment")

    assert {path: id(module) for path, module in model.named_modules()} == originals
    np.testing.assert_array_equal(words(model(tokens)), stock_logits)


def test_qwen35_ablation_visits_gdn_full_attention_and_tied_readout() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    qwen = pytest.importorskip("mlx_lm.models.qwen3_5")
    config = dict(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        full_attention_interval=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        tie_word_embeddings=True,
    )
    model = qwen.Model(qwen.ModelArgs("qwen3_5", config))
    model.eval()
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    layers = (nn.QuantizedLinear, nn.QuantizedEmbedding)
    leaves = {id(layer) for _, layer in model.named_modules() if isinstance(layer, layers)}
    # Five GDN projections, four attention projections, two three-layer MLPs and the readout.
    assert len(leaves) == 5 + 4 + 2 * 3 + 1
    called: set[int] = set()
    plan = ProjectionPlan(model)
    with plan.use(("qmm",), observe=lambda layer, op, x: called.add(id(layer))):
        mx.eval(model(mx.array([[1, 2], [3, 4]])))
        plan.check_generation()
    assert called == leaves
