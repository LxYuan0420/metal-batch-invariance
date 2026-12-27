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
