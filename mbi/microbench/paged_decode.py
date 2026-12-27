"""Compare the native one-token decode output for each row with its solo run."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module, metadata
from typing import TYPE_CHECKING, Protocol

from mbi.microbench.runtime import MlxRuntime, collect_runtime

if TYPE_CHECKING:
    import numpy as np

BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
SEQUENCE_LENGTHS = (64, 256, 511, 512, 513, 1024, 1025, 2048, 4096)
BLOCK_SIZES = (16, 32)
SEED = 182


@dataclass(frozen=True)
class Geometry:
    """FP16 attention dimensions of the Qwen2.5-0.5B decoder."""

    query_heads: int = 14
    kv_heads: int = 2
    head_dim: int = 64


@dataclass(frozen=True)
class DecodeDispatch:
    """Recorded kernel family and the resulting partition width and count per row."""

    family: str
    partition_size: int
    partitions: int


@dataclass(frozen=True)
class PagedDecodeCell:
    batch_size: int
    sequence_length: int
    block_size: int
    mismatching_rows: tuple[int, ...]
    batched_dispatch: DecodeDispatch
    solo_dispatch: DecodeDispatch


@dataclass(frozen=True)
class PagedDecodeStudy:
    runtime: MlxRuntime
    plugin_version: str
    plugin_binary_sha256: str
    detected_gpu_cores: int
    min_decode_grid: int
    numpy_version: str
    geometry: Geometry
    dtype: str
    seed: int
    cells: tuple[PagedDecodeCell, ...]


class DecodeAdapter(Protocol):
    def prepare(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        tables: np.ndarray,
        sequence_length: int,
    ) -> Callable[[tuple[int, ...]], tuple[np.ndarray, DecodeDispatch]]: ...


def make_inputs(
    batch: int, length: int, block: int, geometry: Geometry, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build disjoint, shuffled pages while keeping each logical row stable across layouts."""
    import numpy as np

    pages = (length + block - 1) // block
    q_seed, k_seed, v_seed, table_seed = np.random.SeedSequence(seed).spawn(4)
    query = (
        np.random.default_rng(q_seed)
        .standard_normal((batch, geometry.query_heads, geometry.head_dim), dtype=np.float32)
        .astype(np.float16)
    )
    tables = np.random.default_rng(table_seed).permutation(batch * pages).astype(np.int32)
    tables = tables.reshape(batch, pages)
    shape = (batch * pages, block, geometry.kv_heads, geometry.head_dim)
    key = np.empty(shape, dtype=np.float16)
    value = np.empty_like(key)
    for cache, cache_seed in ((key, k_seed), (value, v_seed)):
        for row, row_seed in enumerate(cache_seed.spawn(batch)):
            rng = np.random.default_rng(row_seed)
            cache[tables[row]] = rng.standard_normal((pages, *shape[1:]), dtype=np.float32)
    return query, key, value, tables


def measure_cells(
    adapter: DecodeAdapter,
    batch_sizes: Sequence[int],
    lengths: Sequence[int],
    blocks: Sequence[int],
    geometry: Geometry,
) -> tuple[PagedDecodeCell, ...]:
    """Run all requested batches against independent, row-specific B=1 references."""
    import numpy as np

    cells: list[PagedDecodeCell] = []
    for block in blocks:
        for length in lengths:
            query, key, value, tables = make_inputs(max(batch_sizes), length, block, geometry, SEED)
            run = adapter.prepare(query, key, value, tables, length)
            # The adapter owns the prepared cache. Release host pages before constructing the next.
            del key, value
            references = np.empty_like(query)
            solo_routes: set[DecodeDispatch] = set()
            for i in range(len(query)):
                output, route = run((i,))
                _check_output(output, query[i : i + 1].shape)
                references[i] = output[0]
                solo_routes.add(route)
            if len(solo_routes) != 1:
                raise RuntimeError(f"solo dispatch changed within length={length}, block={block}")
            solo = solo_routes.pop()
            for batch in batch_sizes:
                output, dispatch = run(tuple(range(batch)))
                _check_output(output, references[:batch].shape)
                bits_differ = output.view(np.uint16) != references[:batch].view(np.uint16)
                indices = np.flatnonzero(bits_differ.any(axis=(1, 2)))
                cells.append(
                    PagedDecodeCell(batch, length, block, tuple(map(int, indices)), dispatch, solo)
                )
            del run
    return tuple(cells)


def _check_output(output: np.ndarray, shape: tuple[int, ...]) -> None:
    import numpy as np

    if output.dtype != np.float16 or output.shape != shape:
        raise RuntimeError(
            f"expected fp16 decode output {shape}, got {output.dtype} {output.shape}"
        )
    if not np.isfinite(output).all():
        raise RuntimeError("native decode returned a non-finite value for finite inputs")


def measure(*, quick: bool) -> PagedDecodeStudy:
    """Measure the full grid or a small run bracketing the 512-token split boundary."""
    from mbi.microbench.paged_native import open_native_decode

    with open_native_decode() as adapter:
        import numpy as np

        mx = import_module("mlx.core")
        geometry = Geometry()
        runtime = collect_runtime(mx.device_info(mx.gpu))
        plugin_version = metadata.version("vllm-metal")
        detected_gpu_cores = adapter.detected_gpu_cores
        min_decode_grid = adapter.min_decode_grid
        binary_sha = adapter.plugin_binary_sha256
        cells = measure_cells(
            adapter,
            (1, 4, 32) if quick else BATCH_SIZES,
            (511, 512, 513) if quick else SEQUENCE_LENGTHS,
            BLOCK_SIZES,
            geometry,
        )
        return PagedDecodeStudy(
            runtime=runtime,
            plugin_version=plugin_version,
            plugin_binary_sha256=binary_sha,
            detected_gpu_cores=detected_gpu_cores,
            min_decode_grid=min_decode_grid,
            numpy_version=np.__version__,
            geometry=geometry,
            dtype="float16",
            seed=SEED,
            cells=cells,
        )
