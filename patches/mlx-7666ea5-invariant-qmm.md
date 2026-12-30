# Proposal for row-independent quantized projections on Metal

MLX source revision `7666ea5718970a65111a454d6d8319868af4b0ea` (B6).
The [local patch](mlx-7666ea5-invariant-qmm.patch) adds an opt-in
dispatch option. It is disabled by default.

## Change

Route shared, transposed affine 4-bit and 8-bit weights to the existing
`qmv` dispatcher before any row-count heuristic. The input must be row
contiguous after the existing layout preparation. Vector width and tail
handling can still depend on K and N. Widen the activation and output row
offsets to `size_t` because a large prefill can now enter this path.

Leave non-transposed products, batched weights and other quantization modes
on their usual paths. The option changes neither weight packing nor model
files. Rebaseline the solo reference when opting in. Short-K inputs may
otherwise use the quad vector kernel even for a single row.

## Use

In a process built with the patch, set `MLX_METAL_INVARIANT_QMM=1`
before startup or use the scoped configuration below. Evaluate the result
inside the scope because MLX defers dispatch.

```python
with mx.config.scoped_update(MLX_METAL_INVARIANT_QMM=1):
    result = mx.quantized_matmul(x, w, scales, biases, group_size=64, bits=4)
    mx.eval(result)
```

Unset the variable or set it to zero to return to regular dispatch.
The target is independence from the number of rows for a fixed layout
and device. Model-wide identity and cross-device agreement remain
separate questions.

## Reproduce the comparison

From a clean MLX checkout at the revision above, set `PATCH` to the
absolute path of the patch. Use the same Python environment and build
options for both runs. The first build contains only the regression test.

```bash
git apply --check "$PATCH"
git apply --include='python/tests/*' "$PATCH"
export CMAKE_GENERATOR=Ninja
export CMAKE_ARGS="-DMLX_BUILD_GGUF=OFF -DMLX_BUILD_PYTHON_STUBS=OFF -DMLX_BUILD_SAFETENSORS=OFF -DMLX_METAL_JIT=ON"
python setup.py build_ext --inplace
export PYTHONPATH="$PWD/python:$PWD/python/tests"
python -m unittest test_quantized.TestQuantized.test_metal_invariant_qmm
git apply --include='mlx/*' "$PATCH"
python setup.py build_ext --inplace
python -m unittest test_quantized.TestQuantized.test_metal_invariant_qmm
```

The same test failed in 25 of 32 subcases on the unmodified library and
passed all 32 with the patch. It compares every stored 16-bit output word
with the corresponding one-row product. Cases cover fp16 and bf16, groups
of 32, 64 and 128, both weight widths, and output tails of 129 and 257.
The tested row counts were 2, 13, 14, 15, 32, 33, 64 and 256.

Keep the patched build on `PYTHONPATH` and use the same Python environment
with NumPy installed. Repeat the [timing grid](../examples/bench_mlx_dispatch.py)
from the root of this project. The command checks each sampled row against
its matching solo reference before timing it. Use a new output path.

```bash
cd "$(dirname "$PATCH")/.."
python -m examples.bench_mlx_dispatch qmm --out runs/qmm-dispatch.json
```

## Cost on Apple M2 Max

MLX `0.33.0.dev20261230+7666ea5` on macOS 27.2.1 with Python 3.12.7.
The same patched build ran with the option off and on. Each shape used
resident inputs, one warmup per arm and seven pairs, alternating the
leading arm. Each call includes dispatch and completion. Input generation,
weight preparation and configuration changes are outside the timer.

Use independent standard normal activations and weights with MLX keys 179
and 180, respectively. Cast to the listed dtype before preparing weights.
Use the first M rows of a 256-row activation pool for each call.
Pack affine weights once for each bit width and group size.

Across 144 cases, the first, middle and last rows matched their own
one-row output bit for bit with the option enabled. With the option
disabled, 105 cases had a mismatch in at least one of those rows.
Each ratio is the median of the seven paired times for enabled divided
by disabled. Values above one mean the fixed path took longer.

| K | N | Type | Bits | Group | M=1 | M=14 | M=32 | M=256 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2048 | float16 | 4 | 32 | 0.95× | 1.40× | 1.97× | 3.06× |
| 2048 | 2048 | float16 | 4 | 64 | 1.01× | 1.08× | 1.25× | 3.15× |
| 2048 | 2048 | float16 | 4 | 128 | 1.05× | 1.45× | 1.51× | 3.13× |
| 2048 | 2048 | float16 | 8 | 32 | 0.98× | 1.12× | 2.03× | 3.29× |
| 2048 | 2048 | float16 | 8 | 64 | 0.97× | 1.10× | 2.06× | 3.26× |
| 2048 | 2048 | float16 | 8 | 128 | 0.99× | 1.10× | 2.01× | 3.41× |
| 2048 | 2048 | bfloat16 | 4 | 32 | 0.98× | 1.38× | 1.80× | 2.62× |
| 2048 | 2048 | bfloat16 | 4 | 64 | 1.00× | 1.40× | 1.83× | 2.67× |
| 2048 | 2048 | bfloat16 | 4 | 128 | 0.99× | 1.48× | 1.79× | 2.68× |
| 2048 | 2048 | bfloat16 | 8 | 32 | 0.99× | 1.45× | 1.97× | 2.72× |
| 2048 | 2048 | bfloat16 | 8 | 64 | 1.02× | 1.48× | 1.87× | 2.89× |
| 2048 | 2048 | bfloat16 | 8 | 128 | 0.99× | 1.44× | 1.57× | 2.70× |
| 4096 | 4096 | float16 | 4 | 32 | 1.03× | 1.57× | 2.18× | 3.74× |
| 4096 | 4096 | float16 | 4 | 64 | 0.99× | 1.60× | 2.31× | 3.85× |
| 4096 | 4096 | float16 | 4 | 128 | 1.01× | 1.56× | 2.23× | 3.71× |
| 4096 | 4096 | float16 | 8 | 32 | 1.00× | 1.57× | 2.24× | 4.05× |
| 4096 | 4096 | float16 | 8 | 64 | 1.01× | 1.63× | 2.36× | 4.00× |
| 4096 | 4096 | float16 | 8 | 128 | 0.99× | 1.56× | 2.29× | 3.99× |
| 4096 | 4096 | bfloat16 | 4 | 32 | 1.00× | 1.50× | 1.96× | 3.01× |
| 4096 | 4096 | bfloat16 | 4 | 64 | 0.97× | 1.54× | 2.02× | 3.09× |
| 4096 | 4096 | bfloat16 | 4 | 128 | 0.94× | 1.54× | 2.01× | 3.03× |
| 4096 | 4096 | bfloat16 | 8 | 32 | 0.96× | 1.59× | 2.12× | 3.23× |
| 4096 | 4096 | bfloat16 | 8 | 64 | 0.97× | 1.50× | 2.07× | 3.34× |
| 4096 | 4096 | bfloat16 | 8 | 128 | 1.01× | 1.57× | 2.09× | 3.29× |
| 4096 | 11008 | float16 | 4 | 32 | 0.98× | 1.92× | 2.74× | 4.15× |
| 4096 | 11008 | float16 | 4 | 64 | 1.03× | 2.00× | 2.73× | 4.20× |
| 4096 | 11008 | float16 | 4 | 128 | 0.99× | 2.07× | 2.72× | 4.17× |
| 4096 | 11008 | float16 | 8 | 32 | 0.99× | 2.09× | 3.01× | 4.55× |
| 4096 | 11008 | float16 | 8 | 64 | 0.99× | 2.05× | 2.94× | 4.58× |
| 4096 | 11008 | float16 | 8 | 128 | 1.01× | 2.10× | 2.98× | 4.54× |
| 4096 | 11008 | bfloat16 | 4 | 32 | 1.01× | 1.94× | 2.22× | 3.23× |
| 4096 | 11008 | bfloat16 | 4 | 64 | 0.98× | 1.95× | 2.35× | 3.33× |
| 4096 | 11008 | bfloat16 | 4 | 128 | 1.02× | 1.99× | 2.34× | 3.32× |
| 4096 | 11008 | bfloat16 | 8 | 32 | 1.01× | 2.02× | 2.48× | 3.50× |
| 4096 | 11008 | bfloat16 | 8 | 64 | 1.03× | 1.98× | 2.40× | 3.55× |
| 4096 | 11008 | bfloat16 | 8 | 128 | 1.00× | 1.95× | 2.42× | 3.59× |

[Raw samples and row mismatches](../results/mlx-invariant-qmm-m2-max-7666ea5.json.gz)
