"""Compare one fp16 probe row through an affine 4-bit projection on Metal."""

from importlib import import_module
from importlib.metadata import version


def rank(bits: int) -> int:
    """Order finite fp16 encodings by numerical value, counting both zeros once."""
    if bits & 0x7C00 == 0x7C00:  # All exponent bits set means infinity or NaN.
        raise ValueError("ULP distances require finite fp16 output")
    sign = 1 << 15
    return bits if bits < sign else sign - bits


def main() -> None:
    mx = import_module("mlx.core")
    width, max_rows = 2048, 34  # Span the largest vector limit (33) in MLX 0.32.4.
    quantization = {"mode": "affine", "group_size": 64, "bits": 4}
    with mx.stream(mx.gpu):
        weights = mx.random.uniform(-1, 1, (width, width), dtype=mx.float16, key=mx.random.key(0))
        inputs = mx.random.uniform(-1, 1, (max_rows, width), dtype=mx.float16, key=mx.random.key(1))
        packed = mx.quantize(weights, **quantization)

        def probe(m: int) -> list[int]:
            out = mx.quantized_matmul(inputs[:m], *packed, transpose=True, **quantization)
            mx.eval(out)
            return out[0].view(mx.uint16).tolist()

        expected = probe(1)
        print(f"MLX {version('mlx')}, {mx.device_info(mx.gpu)['device_name']}, K=N={width}")
        for m in range(2, max_rows + 1):
            words = probe(m)
            changed = sum(a != b for a, b in zip(words, expected, strict=True))
            if m == 2 or changed:
                ulps = max(abs(rank(a) - rank(b)) for a, b in zip(words, expected, strict=True))
                print(f"M={m}: {changed}/{width} words differ, max ULP distance {ulps}")
            if changed:
                break
        else:
            print(f"All tested batches matched M=1 through M={max_rows}.")


if __name__ == "__main__":
    main()
