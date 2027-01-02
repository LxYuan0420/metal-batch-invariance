"""Exercise projection ablation on a real partially quantized, tied MLX-LM model."""

import importlib
import json
import shutil
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mbi import invariant
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.backends.mlx_unpad import SoloQMM
from mbi.cli import main
from mbi.invariant import ops
from mbi.invariant.ops import ProjectionPlan
from mbi.kernels.metal_ops import locked_matmul
from mbi.kernels.quantized import invariant_qmm
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits
from mbi.store import read_run
from mbi.types import Sampling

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


def test_dense_tiles_are_opt_in_and_include_the_tied_readout(
    tiny_llama: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    padded = ops.padded_matmul
    calls: set[tuple[int, int]] = set()

    def record(rows: Any, weight: Any, *, tile_rows: int) -> Any:
        calls.add((tile_rows, weight.shape[1]))
        return padded(rows, weight, tile_rows=tile_rows)

    monkeypatch.setattr(ops, "padded_matmul", record)
    prompts, sampling = ["red blue", "blue red"], Sampling(max_tokens=2)
    with closing(MlxLmBackend(str(tiny_llama))) as backend:
        stock = backend.generate(prompts, sampling=sampling)
        defaults = backend.select_ops(())
        assert defaults == ("matmul",)
        with backend.use_ops(defaults):
            backend.generate(prompts, sampling=sampling)
        assert not calls

        with backend.use_ops(("matmul_tile32",)):
            assert backend.invariant_manifest().swapped_ops == ("mlx_lm.matmul_tile32",)
            batch = backend.generate(prompts, sampling=sampling)
            solo = tuple(backend.generate([p], sampling=sampling)[0] for p in prompts)
            assert batch == solo
        config = json.loads((tiny_llama / "config.json").read_text())
        assert calls == {
            (32, config[key]) for key in ("hidden_size", "intermediate_size", "vocab_size")
        }

        calls.clear()
        assert not backend.invariant_manifest().enabled
        assert backend.generate(prompts, sampling=sampling) == stock
        assert not calls


def test_failed_generation_cannot_supply_projection_visits_to_retry(tiny_llama: Path) -> None:
    def interrupt() -> None:
        raise InterruptedError("first token")

    sampling = Sampling(max_tokens=2)
    with closing(MlxLmBackend(str(tiny_llama))) as backend:
        with backend.use_ops(("matmul",)):
            with pytest.raises(InterruptedError, match="first token"):
                backend.generate_timed(["red blue"], sampling=sampling, on_first_token=interrupt)
            # A retry which bypasses the model must fail even after a full forward pass.
            with (
                pytest.raises(RuntimeError, match="every selected projection"),
                backend._generation([[1, 2]]),
            ):
                pass
            assert backend.generate(["red blue"], sampling=sampling)
        with invariant.use_invariant():
            assert backend.generate(["red blue"], sampling=sampling)


def _qwen35() -> tuple[Any, dict[str, Any]]:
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
    # A random first-token EOS would leave the ablation without a comparison.
    mx.random.seed(0)
    model = qwen.Model(qwen.ModelArgs("qwen3_5", config))
    model.eval()
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    return model, config


def test_qwen35_ablation_visits_gdn_full_attention_and_tied_readout() -> None:
    model, _ = _qwen35()
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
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


@pytest.mark.parametrize("projection", ["qmm", "solo_qmm"])
def test_qwen35_unpadded_batch_and_replay(
    tiny_llama: Path, tmp_path: Path, projection: str
) -> None:
    """Run the real batch generator with different prefix lengths and a nonzero slot."""
    model, config = _qwen35()
    checkpoint = tmp_path / "qwen"
    shutil.copytree(tiny_llama, checkpoint, ignore=shutil.ignore_patterns("*.safetensors*"))
    config.update(model_type="qwen3_5", quantization={"group_size": 64, "bits": 4})
    (checkpoint / "config.json").write_text(json.dumps(config))
    importlib.import_module("mlx_lm.utils").save_model(checkpoint, model)
    qwen = importlib.import_module("mlx_lm.models.qwen3_next")
    original = qwen.scaled_dot_product_attention
    out = tmp_path / "matrix"
    args = [
        "ablate",
        "--model",
        str(checkpoint),
        "--ops",
        f"unpad,{projection}",
        "--out",
        str(out),
        "--batch-size",
        "3",
        "--slot",
        "2",
        "--limit",
        "2",
        "--max-tokens",
        "3",
    ]
    assert main(args) == 0
    plain, _ = read_run(out / "unpad.jsonl")
    assert plain.invariant.swapped_ops == ("mlx_lm.unpad",)
    source = out / f"{projection}-unpad.jsonl"
    active, rows = read_run(source)
    assert active.invariant.swapped_ops == (f"mlx_lm.{projection}", "mlx_lm.unpad")
    assert qwen.scaled_dot_product_attention is original
    replay = tmp_path / "replayed.jsonl"
    assert main(["replay", str(source), "--out", str(replay)]) == 0
    manifest, replayed = read_run(replay)
    assert manifest.invariant == active.invariant
    assert [r.completion for r in rows] == [r.completion for r in replayed]
    assert qwen.scaled_dot_product_attention is original


@pytest.mark.parametrize("bits", [4, 8])
def test_solo_qmm_keeps_each_native_projection_width(bits: int) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    layer = nn.Linear(256, 256, bias=True)
    layer.weight = mx.random.normal(layer.weight.shape, key=mx.random.key(82), dtype=mx.bfloat16)
    layer.bias = mx.random.normal(layer.bias.shape, key=mx.random.key(83), dtype=mx.bfloat16)
    projection = nn.QuantizedLinear.from_linear(layer, group_size=64, bits=bits)
    layer.weight = -layer.weight
    layer.bias = -layer.bias
    other = nn.QuantizedLinear.from_linear(layer, group_size=64, bits=bits)
    schedule = SoloQMM()
    lengths = [17, 31, 22]
    schedule.prepare([range(n + 1) for n in lengths])

    def words(x: Any) -> np.ndarray:
        return np.asarray(output_bits(mx, x))

    # A packed worker can project every token or just the final token per request.
    packed = mx.random.normal((1, sum(lengths), 256), key=mx.random.key(9), dtype=mx.bfloat16)
    offsets = [0, 17, 48, 70]
    for x in (packed, packed[:, [16, 47, 69]]):
        boundaries = offsets if x.shape[1] == sum(lengths) else [0, 1, 2, 3]
        expected = mx.concatenate(
            [projection(x[:, start:end]) for start, end in pairwise(boundaries)], axis=1
        )
        np.testing.assert_array_equal(
            words(schedule.packed(projection, x, offsets)), words(expected)
        )
    for invalid in (offsets[:-1], [1, 70], [0, 0, 70], [0, 17, 48, 70, 80]):
        with pytest.raises(ValueError, match="request boundaries"):
            schedule.packed(projection, packed, invalid)

    # Chunk 1 fills the grid, chunk 2 has a different valid tail per row.
    for offset, width in ((0, 16), (16, 15)):
        x = mx.random.normal((3, width, 256), key=mx.random.key(offset), dtype=mx.bfloat16)
        # The compiled slices are shared. Each layer has its own weights and bias.
        for current in (projection, other):
            output = schedule(current, x)
            for i, n in enumerate(lengths):
                valid = min(width, n - offset)
                np.testing.assert_array_equal(
                    words(output[i : i + 1, :valid]), words(current(x[i : i + 1, :valid]))
                )
                if valid < width:
                    assert not np.any(words(output[i, valid:]))

    # A batched decode crosses MLX's vector/matrix threshold on M2 Max.
    schedule.prepare([range(2)] * 32)
    x = mx.random.normal((32, 1, 256), key=mx.random.key(84), dtype=mx.bfloat16)
    solo = mx.concatenate([projection(x[i : i + 1]) for i in range(32)])
    np.testing.assert_array_equal(words(schedule(projection, x)), words(solo))
