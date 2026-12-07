"""Exercise the actual mlx-lm tokenizer, batching, cache, and transformer on Metal."""

import importlib
from typing import Any

import pytest
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.metal_probe import metal_status
from mbi.types import Sampling


@pytest.mark.metal
def test_target_tokens_reach_one_batched_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)

    mx = importlib.import_module("mlx.core")
    mlx_lm = importlib.import_module("mlx_lm")
    llama = importlib.import_module("mlx_lm.models.llama")
    tokenizers = importlib.import_module("tokenizers")
    transformers = importlib.import_module("transformers")
    wrapper = importlib.import_module("mlx_lm.tokenizer_utils").TokenizerWrapper

    vocab = {"[UNK]": 0, "<s>": 1, "red": 2, "blue": 3, "green": 4}
    codec = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    codec.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    codec.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", 1)]
    )
    tokenizer = wrapper(
        transformers.PreTrainedTokenizerFast(tokenizer_object=codec, bos_token="<s>")
    )
    calls: list[tuple[list[list[int]], Any]] = []
    forward = llama.Model.__call__

    def record(model: Any, tokens: Any, **kwargs: Any) -> Any:
        logits = forward(model, tokens, **kwargs)
        calls.append((tokens.tolist(), logits[:, -1, :]))
        return logits

    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=len(vocab),
        )
    )
    # Make the tied head repeat the last token so EOS and surviving rows are known.
    model.model.embed_tokens.weight = mx.eye(len(vocab), 16)
    layer = model.model.layers[0]
    layer.self_attn.o_proj.weight = mx.zeros_like(layer.self_attn.o_proj.weight)
    layer.mlp.down_proj.weight = mx.zeros_like(layer.mlp.down_proj.weight)
    monkeypatch.setattr(llama.Model, "__call__", record)
    monkeypatch.setattr(mlx_lm, "load", lambda _name: (model, tokenizer))
    backend = MlxLmBackend("local-tiny-llama")
    target = "<s> red blue"
    expected = [1, 2, 3]
    try:
        for size in (1, 32):
            slot = size // 2
            prompts = ["green blue red green"] * size
            prompts[slot] = target
            calls.clear()
            rows = backend.generate(prompts, sampling=Sampling(max_tokens=2))
            prefill, first_decode = calls[:2]
            assert len(prefill[0]) == len(first_decode[0]) == size
            prefix = prefill[0][slot]
            assert prefix[:2] + first_decode[0][slot] == expected
            assert prefix[2:] == ([0, 0] if size > 1 else [])
            assert len(rows) == size
            for row, logits in zip(rows, first_decode[1], strict=True):
                token = mx.argmax(logits).item()
                assert row.token_ids[0] == token
                assert row.chosen_logprobs[0] == pytest.approx(
                    (logits[token] - mx.logsumexp(logits)).item()
                )
                assert len(row.token_ids) == len(row.chosen_logprobs) == 2
        tokenizer.eos_token_ids = {vocab["green"]}
        early, survivor = backend.generate(["red green", target], sampling=Sampling(max_tokens=2))
        assert early.token_ids == early.chosen_logprobs == ()
        assert survivor.token_ids == (vocab["blue"], vocab["blue"])
        assert len(survivor.chosen_logprobs) == 2
    finally:
        backend.close()
