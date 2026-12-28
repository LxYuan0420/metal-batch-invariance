---
quadrant: how-to
---

# Add a kernel

Choose an operator and a measured stock shape that changes the probe row's bits. Keep the weight matrix, input rows, chip and dtype fixed while varying the physical batch.

1. Add a regression using `assert_row_invariant` in `tests/kernel_harness.py`. Include first, middle and last slots with distinct filler rows. Evaluate the device output before reading its words.
2. Compute accuracy separately against an independent high-precision oracle. Choose tolerances from the operation, dtype and input range. Include a test for the original failing shape and record the replacement's cost.
3. Define the shape, dtype and quantization combinations the replacement supports. Register it at the module attribute its caller uses. Add the kernel's license and provenance header and update the source inventory when applicable.
4. Build and run on the target device. Confirm the run manifest lists the operation in `invariant.swapped_ops` when the measurement uses it.

```bash
uv run python scripts/check_headers.py
MBI_REQUIRE_METAL=1 uv run pytest -m metal
```

[Kernel row invariance](../reference/invariance-spec.md) · [Register an operation](../reference/invariant-mode.md)

## Work through a dense projection

The stock dense fixture in `tests/test_locked_matmul_reference.py` puts
the same input row at different slots in a four-row batch. Start by running
the fixed-order reference on the CPU. Its inner loop traverses K in order
and updates each output accumulator independently.

```bash
uv sync --locked --group dev
uv run pytest tests/test_locked_matmul_reference.py -m 'not metal'
```

The property test applies `assert_row_invariant` to the candidate and
checks a separate float64 accuracy bound. The negative controls change the
reduction order based on batch size. They demonstrate that the test can
detect the defect. The reference is in `mbi/kernels/reference.py`.

On an Apple Silicon machine, reproduce the stock twin and collect the
corresponding comparison table. The fixture uses its own seeded fp32
operands. The targeted sweep measures the fp16 and bf16 grids separately.

```bash
uv sync --locked --group dev --extra metal
MBI_REQUIRE_METAL=1 uv run pytest -m metal tests/test_locked_matmul_reference.py -rxX
uv run mbi bench --op matmul --quick --out runs/dense-quick.json
```

For a small device candidate, call stock matmul with exactly one input row
per launch. Capture the stock function before registration. This example
trades throughput for a known execution shape and accepts only the quick
sweep's two dtypes and 512×512 weight matrix.

```bash
uv run python - <<'PYTHON'
import json
from pathlib import Path

import mlx.core as mx
from mbi import invariant
from mbi.cli import main

stock = mx.matmul


def project(x: mx.array, w: mx.array) -> mx.array:
    parts = []
    for i in range(x.shape[0]):
        part = stock(x[i : i + 1], w)
        mx.eval(part)
        parts.append(part)
    return mx.concatenate(parts, axis=0)


def supports(shape: tuple[int, ...], dtype: str, quant: str | None) -> bool:
    return shape[1:] == (512, 512) and dtype in {"float16", "bfloat16"} and quant is None


out = Path("runs/one-row.json")
invariant.register("matmul", mx, "matmul", project, supports=supports)
try:
    assert main(["bench", "--op", "matmul", "--quick", "--compare-locked", "--out", str(out)]) == 0
finally:
    invariant.unregister("matmul")
series = json.loads(out.read_text())["series"]
assert len(series) == 2
assert all(row["locked_bitwise_equal"] is True for case in series for row in case["measurements"])
PYTHON
```

The benchmark compares each replacement row with that replacement's own
single-row result. A null value means the replacement or its single-row
reference was unavailable. Apply the independent accuracy check to a new
device implementation before interpreting equal bits as a correct result.

Before submitting, include the failing stock shape, candidate result, device
and runtime, and a warmed timing with the same inputs. Run `make lint`,
`make test` and `uv run python scripts/check_headers.py`.
[Bitwise policy](../adr/0002-bitwise-comparison.md) · [Dense measurement method](../SPEC.md#dense-matmul-dispatch-sweep)
