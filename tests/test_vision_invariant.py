"""Check Qwen3-VL feature isolation through the first text prediction on Metal."""

import os
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status


@pytest.mark.metal
def test_qwen3_vl_images_match_solo() -> None:
    """Run with a local Qwen3-VL checkpoint. A normal test run downloads no weights."""
    checkpoint = os.environ.get("MBI_VISION_MODEL")
    if not checkpoint:
        pytest.skip("set MBI_VISION_MODEL to a local Qwen3-VL checkpoint")
    if not Path(checkpoint).is_dir():
        pytest.fail("MBI_VISION_MODEL must be a local Qwen3-VL directory")
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    torch = import_module("torch")
    image = import_module("PIL.Image")
    inputs = import_module("vllm.multimodal.inputs")
    field = inputs.MultiModalFieldConfig
    plugin = import_module("vllm_metal.multimodal.qwen3_vl.adapter")
    config = import_module("transformers").AutoConfig.from_pretrained(
        checkpoint, local_files_only=True
    )
    model, processor = import_module("mlx_vlm").load(checkpoint, trust_remote_code=False)
    adapter = plugin.Qwen3VLMultimodalAdapter.from_loaded_model(model, config)

    def prepare(color: str, size: tuple[int, int]) -> tuple[Any, Any]:
        prompt = "<|vision_start|><|image_pad|><|vision_end|>What color?"
        data = processor(images=[image.new("RGB", size, color)], text=[prompt])
        tokens = data["input_ids"][0].tolist()
        span = inputs.PlaceholderRange(
            tokens.index(config.image_token_id), tokens.count(config.image_token_id)
        )
        # The scheduler hands the adapter one Torch patch matrix and one grid row.
        fields = {
            "pixel_values": field.flat("image", [slice(None)]),
            "image_grid_thw": field.batched("image"),
        }
        tensors = {key: torch.tensor(np.array(data[key])) for key in fields}
        item = inputs.MultiModalKwargsItems.from_hf_inputs(tensors, fields)["image"][0]
        return data, inputs.MultiModalFeatureSpec(item, "image", color, span)

    cases = [prepare("red", (256, 256)), prepare("blue", (512, 256)), prepare("green", (544, 544))]
    target, spec = cases[0]
    ids = target["input_ids"]
    positions, _ = adapter.get_mrope_input_positions(ids[0].tolist(), [spec])
    reference = model(
        ids, pixel_values=target["pixel_values"], image_grid_thw=target["image_grid_thw"]
    ).logits[0, -1]

    def predict(result: Any) -> Any:
        embeddings, _ = model.merge_input_ids_with_image_features(
            result.hidden_states,
            adapter.embed_tokens(ids),
            ids,
            model.config.image_token_index,
            model.config.video_token_index,
        )
        return adapter.call_lm(
            ids,
            embeddings,
            cache=None,
            position_ids=positions,
            visual_pos_masks=ids == config.image_token_id,
            deepstack_visual_embeds=result.deepstack_visual_embeds,
        ).logits[0, -1]

    def exact(actual: Any, expected: Any) -> None:
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert mx.all(mx.isfinite(actual)).item()
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()

    solo = [adapter.encode_multimodal([feature])[0] for _, feature in cases]
    exact(predict(solo[0]), reference)
    for order in ((0, 1), (1, 0), (2, 0, 1)):
        batch = adapter.encode_multimodal([cases[i][1] for i in order])
        for i, result in zip(order, batch, strict=True):
            exact(result.hidden_states, solo[i].hidden_states)
            assert result.deepstack_visual_embeds
            for layer, expected in zip(
                result.deepstack_visual_embeds, solo[i].deepstack_visual_embeds, strict=True
            ):
                exact(layer, expected)
        exact(predict(batch[order.index(0)]), reference)
