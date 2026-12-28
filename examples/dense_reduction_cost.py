"""Time stock matmul and one sequential fp32 FMA accumulator per fp16 output on Metal."""

from collections.abc import Callable
from importlib import import_module
from importlib.metadata import version
from math import fsum, isclose
from statistics import median
from time import perf_counter_ns
from typing import Any

_SHAPES = ((1, 512, 512), (16, 512, 512), (32, 2048, 2048))  # M, N, K
_PAIRS = 12
_BODY = """
    uint n = thread_position_in_grid.x;
    uint m = thread_position_in_grid.y;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        acc = fma(float(x[m * K + k]), float(w[n * K + k]), acc);
    }
    y[m * N + n] = half(acc);
"""


def time_call(mx: Any, project: Callable[[], Any]) -> int:
    """Include dispatch and completion of the already-warmed projection."""
    start = perf_counter_ns()
    mx.eval(project())
    return perf_counter_ns() - start


def compare(mx: Any, kernel: Any, m: int, n: int, k: int) -> None:
    """Check row bits before timing both arms on the same resident inputs."""
    x = mx.random.uniform(-1, 1, (m, k), dtype=mx.float16, key=mx.random.key(180))
    w = mx.random.uniform(-1, 1, (n, k), dtype=mx.float16, key=mx.random.key(181))
    right = w.T
    mx.eval(x, w, right)

    def locked(rows: Any) -> Any:
        count = rows.shape[0]
        return kernel(
            inputs=[rows, w],
            template=[("K", k), ("N", n)],
            grid=(n, count, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(count, n)],
            output_dtypes=[mx.float16],
        )[0]

    output = locked(x)
    mx.eval(output)
    for i in range(m):
        solo = locked(x[i : i + 1])
        if not mx.array_equal(output[i].view(mx.uint16), solo[0].view(mx.uint16)).item():
            raise ValueError(f"sequential output changed for row {i} at {m=}, {n=}, {k=}")
    # Exclude a constant or incorrectly indexed implementation from the timings.
    for i, j in ((0, 0), (m // 2, n // 2), (m - 1, n - 1)):
        products = [a * b for a, b in zip(x[i].tolist(), w[j].tolist(), strict=True)]
        reference = fsum(products)
        # Gamma_K bounds the float32 FMA accumulation error. Allow the final fp16 cast.
        unit = 2.0**-24
        tolerance = k * unit / (1 - k * unit) * sum(abs(p) for p in products)
        tolerance += abs(reference) * 2.0**-11 + 2.0**-24
        if not isclose(output[i, j].item(), reference, rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"sequential output disagrees with the scalar reference at {i}, {j}")

    arms = (lambda: x @ right, lambda: locked(x))
    for project in arms:
        mx.eval(project())
    samples: tuple[list[int], list[int]] = ([], [])
    for pair in range(_PAIRS):
        for arm in (0, 1) if pair % 2 == 0 else (1, 0):
            samples[arm].append(time_call(mx, arms[arm]))
    stock, sequential = (median(times) / 1_000 for times in samples)
    print(f"{m} {n} {k} {stock:.1f} {sequential:.1f} {sequential / stock:.2f}", flush=True)


def main() -> None:
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu):
        kernel = mx.fast.metal_kernel(
            name="dense_order_cost", input_names=["x", "w"], output_names=["y"], source=_BODY
        )
        print(f"MLX {version('mlx')}, {mx.device_info(mx.gpu)['device_name']}, {_PAIRS} pairs")
        print("M N K stock_us sequential_us median_ratio")
        for shape in _SHAPES:
            compare(mx, kernel, *shape)


if __name__ == "__main__":
    main()
