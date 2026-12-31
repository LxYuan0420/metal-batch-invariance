"""Check per-token LoRA against FP32 products and independent Qwen2 requests."""

import random
from importlib import import_module, util
from typing import Any

import pytest
from examples.lora import fixed_linear, fixed_mapping
from mbi.invariant.ops import ProjectionPlan
from mbi.metal_probe import metal_status

pytestmark = pytest.mark.metal


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return import_module("mlx.core")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mixed_ranks_match_solo_and_dense_reference(mx: Any, dtype: str) -> None:
    precision = getattr(mx, dtype)
    rows, width, out = 65, 896, 128
    ranks = [16, 8, 0]
    rng = random.Random(252)
    slots = mx.array([-1, 0, 1, 2, *(rng.randrange(-1, 3) for _ in range(rows - 4))])

    def sample(seed: int, shape: tuple[int, ...]) -> Any:
        return mx.random.normal(shape, key=mx.random.key(seed)).astype(precision)

    x = sample(0, (rows, width))
    y = mx.full((rows, out), -0.0, dtype=precision)
    a = sample(1, (3, 16, width)) / width**0.5
    b = sample(2, (3, out, 16)) / 4
    a[1, 8:] = 0
    b[1, :, 8:] = 0
    scale = 0.5
    result = fixed_linear(y, x, a, b, slots, scale, ranks)
    assert mx.all(mx.isfinite(result)).item()
    for i, slot in enumerate(slots.tolist()):
        row = slice(i, i + 1)
        solo = fixed_linear(y[row], x[row], a, b, slots[row], scale, ranks)
        assert mx.array_equal(result[row].view(mx.uint16), solo.view(mx.uint16)).item()
        if slot < 0 or ranks[slot] == 0:
            assert mx.array_equal(result[row].view(mx.uint16), y[row].view(mx.uint16)).item()
            continue
        rank = ranks[slot]
        hidden = x[i].astype(mx.float32) @ a[slot, :rank].astype(mx.float32).T
        reference = (hidden @ b[slot, :, :rank].astype(mx.float32).T) * scale
        error = mx.sqrt(mx.mean(mx.square(result[i].astype(mx.float32) - reference)))
        assert error.item() <= mx.finfo(precision).eps
    with pytest.raises(ValueError, match="one slot"):
        fixed_linear(y, x, a, b, slots[:-1], scale, ranks)


@pytest.mark.parametrize("quantized", [False, True], ids=["dense", "affine4"])
def test_mixed_adapter_qwen_logits(mx: Any, tiny_qwen: Any, quantized: bool) -> None:
    if util.find_spec("vllm_metal") is None:
        pytest.skip("requires vLLM-Metal text LoRA")
    lora = import_module("vllm_metal.v1.lora")
    if not hasattr(lora.PunicaWrapperMLX, "token_slots"):
        pytest.skip("requires the MLX adapter slot API")
    nn = import_module("mlx.nn")
    model = tiny_qwen
    model.set_dtype(mx.float16)
    model.eval()
    if quantized:
        nn.quantize(model, group_size=64, bits=4)
    wrapper = lora.MLXQuantizedLinearWithLoRA if quantized else lora.MLXLinearWithLoRA
    mapping = fixed_mapping(2)
    width = model.args.hidden_size
    attention = model.layers[0].self_attn
    layer = wrapper(attention.o_proj, max_loras=2, max_lora_rank=16, dtype=mx.float16)
    layer.set_mapping(mapping)
    for slot, rank in enumerate((8, 16)):
        a = mx.random.normal((rank, width), key=mx.random.key(10 + slot)) / width**0.5
        b = mx.random.normal((width, rank), key=mx.random.key(20 + slot)) / rank**0.5
        layer.set_lora(slot, a, b)
    attention.o_proj = layer
    plan = ProjectionPlan(model)
    tokens = mx.array([[1, 3, 5, 7, 9]])

    def run(ids: tuple[int, ...]) -> Any:
        packed = tuple(adapter for adapter in ids for _ in range(tokens.shape[1]))
        mapping.update_metadata(lora.LoRAMapping(packed, ids, is_prefill=True), [72, 17])
        logits = model(mx.repeat(tokens, len(ids), axis=0))
        plan.check_generation()
        assert mx.all(mx.isfinite(logits)).item()
        return logits.view(mx.uint16)

    with plan.use(plan.available):
        solo = {adapter: run((adapter,)) for adapter in (0, 17, 72)}
        assert not mx.array_equal(solo[0], solo[17]).item()
        assert not mx.array_equal(solo[17], solo[72]).item()
        rng = random.Random(252)
        for batch in (2, 8, 16, 32):
            ids = tuple(rng.choices(list(solo), k=batch))
            expected = mx.concatenate([solo[i] for i in ids])
            assert mx.array_equal(run(ids), expected).item()
        layer.reset_lora(0)
        assert mx.array_equal(run((72, 17)), mx.concatenate([solo[0], solo[17]])).item()
