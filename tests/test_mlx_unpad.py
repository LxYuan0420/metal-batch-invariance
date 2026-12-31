"""Check MLX-LM's right-padded prefill and left-padded decode using physical row IDs."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi.backends import mlx_unpad

_MODULE = "mlx_lm.models.qwen3_next"


@pytest.fixture
def attention(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    def attend(
        q: np.ndarray, k: np.ndarray, v: np.ndarray, *, mask: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        # Uniform attention over the visible keys. The mask must follow both slices.
        assert mask.shape == (*q.shape[:3], k.shape[2])
        assert k.shape == v.shape
        return (mask @ v) / mask.sum(axis=-1, keepdims=True)

    module = SimpleNamespace(scaled_dot_product_attention=attend)
    modules = {
        "mlx.core": np,
        _MODULE: module,
        "mlx_lm.models.cache": SimpleNamespace(BatchKVCache=SimpleNamespace),
    }
    monkeypatch.setattr(mlx_unpad, "import_module", modules.__getitem__)
    return module


def test_chunked_prefill_followed_by_early_finish(attention: SimpleNamespace) -> None:
    # All rows already consumed a 2048-token chunk. The longest row finishes first.
    lengths = [2051, 2055, 2052]
    cache = SimpleNamespace(left_padding=np.array([4, 0, 3]))

    def call(batch: int, queries: int, keys: int) -> np.ndarray:
        q = np.zeros((batch, 1, queries, 1))
        kv = np.broadcast_to(np.arange(keys, dtype=float)[None, None, :, None], (batch, 1, keys, 1))
        mask = np.ones((batch, 1, queries, keys), dtype=bool)
        return attention.scaled_dot_product_attention(q, kv, kv, cache=cache, scale=1.0, mask=mask)[
            :, 0, :, 0
        ]

    with mlx_unpad.unpadded_attention([range(n) for n in lengths], _MODULE):
        output = call(3, 6, 2054)
        np.testing.assert_array_equal(output[0], [1024.5, 1024.5, 0, 0, 0, 0])
        np.testing.assert_array_equal(output[1], [1026.5] * 6)
        np.testing.assert_array_equal(output[2], [1025, 1025, 1025, 0, 0, 0])
        np.testing.assert_array_equal(call(3, 1, 2055)[:, 0], [1029, 1027, 1028.5])
        # Dropping the longest row removes three common padding positions.
        # The new width falls below the original maximum but is still decode.
        cache.left_padding = np.array([1, 0])
        np.testing.assert_array_equal(call(2, 1, 2053)[:, 0], [1026.5, 1026])


def test_interception_is_scoped_and_rejects_missing_decode(attention: SimpleNamespace) -> None:
    native = attention.scaled_dot_product_attention
    with mlx_unpad.unpadded_attention([[1], [2]], _MODULE):
        assert attention.scaled_dot_product_attention is native

    batch = [[1, 2], [3, 4, 5]]
    with (
        pytest.raises(RuntimeError, match="did not observe"),
        mlx_unpad.unpadded_attention(batch, _MODULE),
    ):
        with (
            pytest.raises(RuntimeError, match="experiment is active"),
            mlx_unpad.unpadded_attention(batch, _MODULE),
        ):
            pytest.fail("nested swaps must not run")
        q = np.ones((1, 1, 1, 1))
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(
                attention.scaled_dot_product_attention, q, q, q, cache=None, scale=1, mask=q
            )
            np.testing.assert_array_equal(result.result(), q)
    assert attention.scaled_dot_product_attention is native
    with pytest.raises(InterruptedError), mlx_unpad.unpadded_attention(batch, _MODULE):
        raise InterruptedError
    assert attention.scaled_dot_product_attention is native
