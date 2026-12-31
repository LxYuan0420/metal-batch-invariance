"""Measure fixed-order SIMD matrix tiles against native MLX on one Apple GPU."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from examples.bench_split_k import INPUT_SEED, WEIGHT_SEED, WIDTHS, K, compare
from mbi.kernels.metal_ops import padded_matmul
from mbi.kernels.quantized import invariant_qmm
from mbi.metal_probe import metal_status

TILES = (8, 16, 32)
_ROWS = 32
_PAIRS = 31
_GROUP = 64

# One SIMD group owns a square output tile. A native matrix fragment is 8 by 8.
_MATRIX = """
template <typename T, int K, int N, int TILE, int GROUP, bool Q4,
          typename A, typename W, typename S>
inline void product(A x, W w, S scales, S biases, device T* out, uint2 pos,
                    threadgroup T* panel) {
    constexpr int F = TILE / 8;
    const uint row = pos.y * TILE;
    const uint col = (pos.x / 32) * TILE;
    simdgroup_matrix<float, 8, 8> acc[F][F];
    for (int i = 0; i < F; ++i)
        for (int j = 0; j < F; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < K; k += 8) {
        simdgroup_matrix<T, 8, 8> left[F], right[F];
        for (int i = 0; i < F; ++i)
            simdgroup_load(left[i], x + size_t(row + 8*i)*K + k, K);
        if constexpr (Q4) {
            // One packed word holds eight adjacent features of one output.
            for (uint p = pos.x % 32; p < TILE * 8; p += 32) {
                const size_t column = col + p / 8;
                const uint word = w[column * (K / 8) + k / 8];
                const size_t group = column * (K / GROUP) + k / GROUP;
                const T code = T((word >> ((p % 8) * 4)) & 15u);
                panel[p] = fma(code, scales[group], biases[group]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < F; ++j)
                simdgroup_load(right[j], panel + j*64, 8, ulong2(0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int j = 0; j < F; ++j)
                simdgroup_load(right[j], w + size_t(col + 8*j)*K + k, K, ulong2(0), true);
        }
        for (int i = 0; i < F; ++i)
            for (int j = 0; j < F; ++j)
                simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
    }
    for (int i = 0; i < F; ++i) {
        for (int j = 0; j < F; ++j) {
            simdgroup_matrix<T, 8, 8> result;
            for (int s = 0; s < 2; ++s)
                result.thread_elements()[s] = T(acc[i][j].thread_elements()[s]);
            simdgroup_store(result, out + size_t(row + 8*i)*N + col + 8*j, N);
        }
    }
}
"""
_DENSE = """
    product<T, K, N, TILE, GROUP, false>(
        x, w, nullptr, nullptr, out, thread_position_in_grid.xy, nullptr);
"""
_PACKED = """
    threadgroup T panel[TILE * 8];
    product<T, K, N, TILE, GROUP, true>(
        x, w, scales, biases, out, thread_position_in_grid.xy, panel);
"""


def projection(mx: Any, weight: Any, *, tile: int, q4: bool) -> Callable[[Any], Any]:
    """Prepare one aligned [N, K] matrix. Only the input row count may vary."""
    n, k = weight.shape
    if tile not in TILES or min(n, k) < 1 or n % tile or k % _GROUP:
        raise ValueError("use a supported tile, N divisible by the tile and K divisible by 64")
    if weight.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("use float16 or bfloat16 weights")
    weights = mx.quantize(weight, bits=4, group_size=_GROUP) if q4 else (weight,)
    dtype = weight.dtype
    mx.eval(*weights)
    kernel = mx.fast.metal_kernel(
        name="mbi_mma_q4" if q4 else "mbi_mma_dense",
        input_names=["x", "w", "scales", "biases"] if q4 else ["x", "w"],
        output_names=["out"],
        header=_MATRIX,
        source=_PACKED if q4 else _DENSE,
        compile_options={"math_mode": "safe"},
    )

    def apply(x: Any) -> Any:
        if x.ndim != 2 or x.shape[1] != k or x.dtype != dtype or not x.shape[0]:
            raise ValueError("expected a nonempty [M, K] input matching the weights")
        m = x.shape[0]
        pad = -m % tile
        rows = mx.pad(x, ((0, pad), (0, 0))) if pad else x
        return kernel(
            inputs=[rows, *weights],
            template=[("T", x.dtype), ("K", k), ("N", n), ("TILE", tile), ("GROUP", _GROUP)],
            grid=(32 * (n // tile), (m + pad) // tile, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(m + pad, n)],
            output_dtypes=[x.dtype],
        )[0][:m]

    return apply


def bench(mx: Any, dtype: Any, n: int) -> None:
    """Time three tile sizes on the same inputs as the split-K study."""
    x = mx.random.normal((_ROWS, K), key=mx.random.key(INPUT_SEED)).astype(dtype)
    weight = mx.random.normal((n, K), key=mx.random.key(WEIGHT_SEED)).astype(dtype)
    right = weight.T
    packed = mx.quantize(weight, bits=4, group_size=_GROUP)
    mx.eval(x, right, *packed)
    dense = {"stock": lambda a: a @ right, "tile32": lambda a: padded_matmul(a, right)}
    affine = {
        "stock": lambda a: mx.quantized_matmul(
            a, *packed, bits=4, group_size=_GROUP, transpose=True
        ),
        "tile32": lambda a: invariant_qmm(a, *packed, bits=4, group_size=_GROUP, tile_rows=32),
    }
    for tile in TILES:
        for label, baselines in (("dense", dense), ("q4", affine)):
            mma = projection(mx, weight, tile=tile, q4=label == "q4")
            ops = {**baselines, "mma": mma}
            compare(mx, f"{label}/{tile}", x, n, ops, "mma", _PAIRS, tuple(baselines))


def main() -> None:
    available, reason = metal_status()
    if not available:
        raise SystemExit(reason)
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu):
        print(f"{mx.device_info(mx.gpu)['device_name']} MLX {mx.__version__} K={K}, {_PAIRS} pairs")
        for dtype in (mx.float16, mx.bfloat16):
            print(f"{dtype}  kind+tile  M  N  base  base_ms  mma_ms  speedup  base_diffs")
            for n in WIDTHS:
                bench(mx, dtype, n)


if __name__ == "__main__":
    main()
