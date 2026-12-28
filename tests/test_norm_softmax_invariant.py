"""Keep stock RMSNorm and softmax bitwise row-invariant on the measured Metal shapes."""

import importlib

import numpy as np
import pytest
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits

from kernel_harness import assert_row_invariant

pytestmark = pytest.mark.metal

# Exercise the 32-row boundary, the widest measured vector, and a 4K-row batch.
_GRID = [(896, (31, 32, 33, 4096)), (8192, (31, 32, 33))]
_RMS_EPS = 1e-5


@pytest.mark.parametrize(("width", "batch_sizes"), _GRID)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("name", ["rms_norm", "softmax"])
def test_stock_reduction_preserves_probe_words(
    width: int, batch_sizes: tuple[int, ...], dtype: str, name: str
) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    with mx.stream(mx.gpu):
        scalar = getattr(mx, dtype)
        inputs = mx.random.normal((max(batch_sizes), width), dtype=scalar, key=mx.random.key(195))
        weight = mx.random.uniform(0.5, 1.5, (width,), dtype=scalar, key=mx.random.key(196))

        def project(indices: np.ndarray) -> np.ndarray:
            rows = mx.take(inputs, mx.array(indices), axis=0)
            if name == "rms_norm":
                reduced = mx.fast.rms_norm(rows, weight, _RMS_EPS)
            else:
                reduced = mx.softmax(rows, axis=-1)
            assert reduced.dtype == scalar
            return np.asarray(output_bits(mx, reduced))

        assert_row_invariant(project, np.arange, batch_sizes)
