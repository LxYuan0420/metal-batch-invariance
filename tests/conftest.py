"""Local checkpoints for GPU tests. Optional packages are loaded inside fixtures."""

import importlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import settings
from mbi.metal_probe import metal_status

# Keep pull requests reproducible. Nightly runs explore a larger, varying sample.
settings.register_profile("mbi-ci", max_examples=50, derandomize=True, deadline=None)
settings.register_profile("mbi-nightly", max_examples=500, derandomize=False, deadline=None)


@pytest.fixture(scope="session")
def tiny_llama(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a one-layer Llama whose tied embeddings repeat the last prompt token."""
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)

    mx = importlib.import_module("mlx.core")
    llama = importlib.import_module("mlx_lm.models.llama")
    tokenizers = importlib.import_module("tokenizers")
    transformers = importlib.import_module("transformers")
    path = tmp_path_factory.mktemp("tiny-llama")

    vocab = {"[UNK]": 0, "<s>": 1, "red": 2, "blue": 3, "green": 4, "</s>": 5}
    codec = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    codec.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    codec.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", vocab["<s>"])]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=codec, bos_token="<s>", eos_token="</s>", unk_token="[UNK]"
    )
    tokenizer.save_pretrained(path)

    # Two 64-wide attention heads exercise the paged Metal engine on this checkpoint.
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 128,
        "num_hidden_layers": 1,
        "intermediate_size": 256,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "vocab_size": len(vocab),
        "tie_word_embeddings": True,
        "torch_dtype": "float16",
        "bos_token_id": vocab["<s>"],
        "eos_token_id": vocab["</s>"],
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    model = llama.Model(llama.ModelArgs.from_dict(config))
    # Unit norm weights and zero projections leave only the residual token embedding.
    model.apply(lambda w: mx.ones_like(w) if w.ndim == 1 else mx.zeros_like(w))
    model.model.embed_tokens.weight = mx.eye(len(vocab), config["hidden_size"])
    model.set_dtype(mx.float16)
    importlib.import_module("mlx_lm.utils").save_model(path, model)
    return path


@pytest.fixture
def tiny_qwen() -> Iterator[Any]:
    """Build a trainable Qwen2 and isolate the random state used by the test."""
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    qwen = importlib.import_module("mlx_lm.models.qwen2")
    args = qwen.ModelArgs(
        model_type="qwen2",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    high, low = mx.random.state[0].tolist()
    try:
        mx.random.seed(257)
        yield qwen.Model(args)
    finally:
        mx.random.seed((high << 32) | low)
