"""Read one GDN/GDN/GDN/QSA period of the Qwen4-35B-A3B text checkpoint."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

PERIOD = 4
DEPTH = 40
_NGRAM = "model.layers.1.ple.ple_embedding.ngram_embedding."
_AFFINE = {"bits": 4, "group_size": 64, "mode": "affine"}


class _Lookup:
    """Resolve only the n-gram rows actually requested by the paged embedding."""

    def __init__(self, mx: Any, shards: dict[str, Any], offsets: np.ndarray) -> None:
        self.mx = mx
        self.shards = shards
        self.offsets = offsets

    def __call__(self, ids: Any) -> Any:
        rows, inverse = np.unique(np.asarray(ids).reshape(-1), return_inverse=True)
        # Each head has its own prime-sized table in this text export.
        parts: dict[str, list[Any]] = {"weight": [], "scales": [], "biases": []}
        for row in rows:
            head = int(np.searchsorted(self.offsets, row, side="right")) - 1
            index = int(row - self.offsets[head])
            for suffix, dest in parts.items():
                name = f"{_NGRAM}{head}.{suffix}"
                dest.append(self.mx.array(self.shards[name].get_slice(name)[index : index + 1]))
        data = [self.mx.concatenate(part) for part in parts.values()]
        values = self.mx.dequantize(*data, **_AFFINE)
        return values[self.mx.array(inverse)].reshape(*ids.shape, -1)


def _period_keys(names: dict[str, Any], start: int) -> Iterator[tuple[str, str]]:
    """Map absolute checkpoint layers to the four local layer indices."""
    for key in names:
        if key.startswith(_NGRAM):
            continue
        if key.startswith("model.layers."):
            _, _, number, suffix = key.split(".", 3)
            index = int(number) - start
            if 0 <= index < PERIOD:
                yield key, f"model.layers.{index}.{suffix}"
        elif (key.startswith("model.embed_tokens.") and start == 0) or (
            start == DEPTH - PERIOD
            and key.startswith(("model.hyper_connection_mixer.", "lm_head."))
        ):
            yield key, key


def _build(mx: Any, args: Any, shards: dict[str, Any], start: int) -> Any:
    """Load every trained parameter of this period, including the first or last readout."""
    nn = import_module("mlx.nn")
    language = import_module("mlx_vlm.models.qwen4_moe")
    adapter = import_module("mlx_vlm.models.qwen4_exp.qwen4_exp")
    window = replace(
        args,
        num_hidden_layers=PERIOD,
        layer_types=args.layer_types[start : start + PERIOD],
        ple_layer_ids=args.ple_layer_ids if start == 0 else [],
    )
    model = language.LanguageModel(window)
    if start == 0:
        embedding = model.model.layers[1].ple.ple_embedding
        embedding.ngram_embedding = _Lookup(mx, shards, np.asarray(embedding.ngram_heads_offsets))
    else:
        del model.model.embed_tokens
    if start != DEPTH - PERIOD:
        del model.model.hyper_connection_mixer
        del model.lm_head

    data = {
        name: mx.array(shards[key].get_tensor(key)) for key, name in _period_keys(shards, start)
    }
    # Use the same norm unfolding and merged injection split as the full MLX-VLM loader.
    layout, _ = adapter._from_mlx_lm_layout(SimpleNamespace(language_model=model), data, {})
    weights = {k.removeprefix("language_model."): v for k, v in layout.items()}
    nn.quantize(model, **_AFFINE, class_predicate=lambda path, layer: path + ".scales" in weights)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def periods(mx: Any, path: Path) -> Iterator[tuple[int, Any]]:
    """Keep shards mapped while loading four layers at a time. No model download."""
    config = json.loads((path / "config.json").read_text())
    args = import_module("mlx_vlm.models.qwen4_moe.config").TextConfig.from_dict(
        config["text_config"]
    )
    if (
        config["quantization"] != _AFFINE
        or args.model_type != "qwen4_moe_text"
        or (args.indexer_budget, args.indexer_compress_ratio) != (2048, 4)
        or args.num_hidden_layers != DEPTH
        or args.ple_layer_ids != [2]
        or args.layer_types
        != (["linear_attention"] * 3 + ["qwen_sparse_attention"]) * (DEPTH // PERIOD)
    ):
        raise ValueError("expected Qwen4-35B-A3B-4bit-text")
    files = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    reader = import_module("safetensors").safe_open
    with ExitStack() as stack:
        opened = {}
        for name in set(files.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("expected a shard filename in the checkpoint index")
            opened[name] = stack.enter_context(reader(str(path / name), framework="pt"))
        shards = {key: opened[name] for key, name in files.items()}
        for start in range(0, DEPTH, PERIOD):
            yield start, _build(mx, args, shards, start)
