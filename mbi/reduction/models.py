"""Reduction models for the reference plans and one measured stock QMM dispatch."""

from __future__ import annotations

from mbi.kernels.plan import kv_chunks, tile_spans
from mbi.microbench.qmm_dispatch import QmmRuntime, vector_limit
from mbi.reduction import Leaf, Op, RowModel, Tree, fold

# The published M2 Max experiment used transposed shared weights and fp16
# inputs. Restrict the stock model to one 32-row output tile on MLX 0.32.4.
_M2 = QmmRuntime(
    "0.32.4",
    "36969c094354086e15d2a327a9c50feb20b9cf11",
    "release_tag",
    "applegpu_g14s",
    "Apple M2 Max",
)
_FEATURES = 2048
_MATRIX_TILE = 32
_SIMD_LANES = 32
_VALUES_PER_LANE = 16  # Two 32-bit packs of affine 4-bit weights.
_SPLITS = 8  # Target 512 threadgroups / 64 output-column tiles.


def sequential_dot(k: int) -> RowModel:
    """Model the separate multiply and add in the CPU sequential_matmul reference."""
    if k < 1:
        raise ValueError("k must be positive")
    tree = fold(Op("multiply", (Leaf("x", i), Leaf("weight", i))) for i in range(k))
    return RowModel(((1, tree),))


def fixed_tile(model: RowModel, tile: int) -> RowModel:
    """Every physical invocation sees the same padded tile width, including the tail."""
    start, end = tile_spans(1, tile)[0]
    return RowModel(((1, model.at(end - start)),))


def fixed_chunks(length: int, chunk: int) -> RowModel:
    """Model fixed KV chunk membership and merge order for a single additive statistic."""
    partials = (
        fold(Leaf("value", i) for i in range(start, stop))
        for start, stop in kv_chunks(length, chunk)
    )
    return RowModel(((1, fold(partials)),))


def stock_affine_qmm() -> RowModel:
    """Model the exposed grouping of K terms, retaining opaque device primitives.

    One logical term represents a probe activation and its corresponding
    quantized weight. The source specifies which terms enter a lane or a
    matrix partition. It does not expose the internal tree of a SIMD sum or
    matrix instruction, so each is a distinct primitive.
    """
    terms = tuple(Leaf("quantized_term", i) for i in range(_FEATURES))
    lanes: list[Tree] = []
    for lane in range(_SIMD_LANES):
        starts = range(lane * _VALUES_PER_LANE, _FEATURES, _VALUES_PER_LANE * _SIMD_LANES)
        lanes.append(fold(Op("affine_qdot", terms[s : s + _VALUES_PER_LANE]) for s in starts))
    qmv = Op("simd_sum", tuple(lanes))

    partials = tuple(
        Op("matrix_partition", terms[a:b]) for a, b in kv_chunks(_FEATURES, _FEATURES // _SPLITS)
    )
    split_k = Op("sum_fp32_partitions", partials)
    limit = vector_limit(_M2, _FEATURES, _FEATURES)
    assert limit is not None  # Pinned architecture and release above.
    return RowModel(((1, qmv), (limit, split_k)), max_rows=_MATRIX_TILE)
