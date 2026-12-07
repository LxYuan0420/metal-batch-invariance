import importlib
from pathlib import Path

import pytest
from mbi.prompts import build_bucket_prompts


def test_fake_bucket_is_exact_reproducible_and_ordered() -> None:
    for length in (1, 128, 511, 512, 513, 1024, 2048):
        rows = build_bucket_prompts(length, 3)
        assert rows == build_bucket_prompts(length, 3)
        assert [p.index for p in rows] == [0, 1, 2]
        assert len({p.text for p in rows}) == 3
        assert all(len(p.text.split()) == length for p in rows)
    with pytest.raises(ValueError, match="positive"):
        build_bucket_prompts(0, 2)


@pytest.mark.metal
def test_bucket_measures_real_tokenizer_with_bos(tiny_llama: Path) -> None:
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(tiny_llama)
    for length in (128, 511, 512, 513, 1024, 2048):
        rows = build_bucket_prompts(length, 2, tokenizer=tokenizer)
        for row in rows:
            tokens = tokenizer.encode(row.text)
            assert tokens[0] == tokenizer.bos_token_id
            assert len(tokens) == length
    with pytest.raises(ValueError, match="special tokens"):
        build_bucket_prompts(1, 2, tokenizer=tokenizer)


@pytest.mark.metal
def test_bucket_expands_when_space_prefixed_repetitions_merge() -> None:
    from mbi.prompts import _clip_tokens

    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    pieces = ["a", " ", " a", " aa", " aaa", " aaaa"]
    merges = [(left, "a") for left in pieces[1:-1]]
    codec = tokenizers.Tokenizer(
        tokenizers.models.BPE({s: i for i, s in enumerate(pieces)}, merges)
    )
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=codec)
    assert len(tokenizer.encode("aaaa")) == 4
    assert len(tokenizer.encode("aaaa aaaa")) == 5
    assert len(tokenizer.encode(_clip_tokens("aaaa", 512, tokenizer))) == 512


def test_slow_tokenizer_decode_preserves_budget_including_specials() -> None:
    class WordTokenizer:
        is_fast = False

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[str]:
            words = text.split()
            return ["<s>", *words] if add_special_tokens else words

        def __call__(
            self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
        ) -> dict[str, list[str]]:
            assert not return_offsets_mapping
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

        def decode(self, tokens: list[str], *, clean_up_tokenization_spaces: bool) -> str:
            return " ".join(tokens)

    tokenizer = WordTokenizer()
    rows = build_bucket_prompts(512, 3, tokenizer=tokenizer)
    assert all(len(tokenizer.encode(row.text)) == 512 for row in rows)
    with pytest.raises(ValueError, match="special tokens"):
        build_bucket_prompts(1, 2, tokenizer=tokenizer)
