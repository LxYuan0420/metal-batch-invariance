"""Predict the dense matmul dispatch family for the measured MLX weight layout."""

from mbi.microbench.runtime import MlxRuntime

# mlx/backend/metal/matmul.cpp: gemv_wide_config and steel_matmul_axpby.
_WIDE_MIN_GENERATION = 15
_WIDE_MAX_ROWS = 15  # Up to three passes of five vectors each.
_WIDE_LOAD_WIDTH = 4
_SPLIT_TILE = 16
_SPLIT_MIN_K = 128  # At least eight K tiles.
_SPLIT_MAX_TILES = 2048  # Max and Ultra GPUs.
_SPLIT_OTHER_TILES = 1024


def _tiles(extent: int) -> int:
    return (extent + _SPLIT_TILE - 1) // _SPLIT_TILE


def predict_path(m: int, n: int, k: int, *, runtime: MlxRuntime, dtype: str) -> str:
    """Predict X[M,K] @ W[N,K].T for contiguous, zero-offset, same-dtype matrices.

    The labels describe kernel families. NAX availability depends on the installed
    build and OS as well as the chip, so ambiguous Steel dispatch returns unknown.
    """
    architecture = runtime.pinned_architecture()
    if architecture is None or min(m, n, k) < 1 or dtype not in {"float16", "bfloat16", "float32"}:
        return "unknown"
    if m == n == 1:
        return "dot"
    if min(m, n) == 1:
        return "gemv"

    generation, suffix = architecture
    # With this layout both leading dimensions are K and both batch strides are zero.
    if (
        generation >= _WIDE_MIN_GENERATION
        and m <= _WIDE_MAX_ROWS
        and k % _WIDE_LOAD_WIDTH == 0
        and dtype in {"float16", "bfloat16"}
    ):
        return "gemv_wide"

    # device.cpp::is_nax_available can enable an earlier Steel specialization on these chips.
    nax_min_generation = 18 if suffix == "p" else 17
    if generation >= nax_min_generation:
        return "unknown"
    tile_budget = _SPLIT_MAX_TILES if suffix in {"s", "d"} else _SPLIT_OTHER_TILES
    if k >= max(_SPLIT_MIN_K, m, n) and _tiles(m) * _tiles(n) <= tile_budget:
        return "split_k"
    return "gemm"
