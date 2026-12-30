# Proposal for row-independent dense matrix products on Metal

MLX source revision `7666ea5718970a65111a454d6d8319868af4b0ea` (B6).
The [local patch](mlx-7666ea5-invariant-dense.patch) adds an opt-in
dispatch option. It is disabled by default.

## Change

Use the existing 32 × 32 × 16 Steel kernel with a 2 × 2 SIMD group layout
for real matrix products that reduce to one output matrix after batch
collapse. Select it before the dot product, GEMV, split-K and NAX branches.
Keep the M-tail function constant enabled even on complete tiles. This
also holds the specialization fixed when a row crosses a tile boundary.

The measured contract is `mx.matmul` with contiguous input rows and a
shared transposed weight. Independent batched weights, complex products,
convolution and AddMM keep their existing dispatch. In particular,
`nn.Linear` with a bias calls `mx.addmm`. For a controlled biased projection,
evaluate `(x @ w.T) + bias` explicitly and establish a new reference for
that expression. Do not infer invariance of an unmodified biased model.

The input layout check precedes the dispatch option. A strided singleton
may be copied where a taller column-major view can stay transposed. Use
contiguous rows for both calls. The option does not change model files.
Rebaseline the solo reference because the option uses a matrix kernel for
a single row.

## Use

In a process built with the patch, set `MLX_METAL_INVARIANT_MATMUL=1`
before startup or use the scoped configuration below. Evaluate the result
inside the scope because MLX defers dispatch.

```python
with mx.config.scoped_update(MLX_METAL_INVARIANT_MATMUL=1):
    result = x @ w.T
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
python -m unittest test_blas.TestBlas.test_metal_invariant_matmul
git apply --include='mlx/*' "$PATCH"
python setup.py build_ext --inplace
python -m unittest test_blas.TestBlas.test_metal_invariant_matmul
```

The same test failed in 29 of 36 subcases on the unmodified library and
passed all 36 with the patch. It compares all output bits with the
corresponding one-row calls for fp16, bf16 and fp32. The tested (K, N)
pairs were (512, 512) and (513, 127), at M = 2, 15, 16, 32, 33 and 65.

Keep the patched build on `PYTHONPATH` and use the same Python environment
with NumPy installed. Repeat the [timing grid](../examples/bench_mlx_dispatch.py)
from the root of this project. The command checks each sampled row against
its matching solo reference before timing it. Use a new output path.

```bash
cd "$(dirname "$PATCH")/.."
python -m examples.bench_mlx_dispatch dense --out runs/dense-dispatch.json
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

Across 32 cases, the first, middle and last rows matched their own
one-row output bit for bit with the option enabled. With the option
disabled, 15 cases had a mismatch in at least one of those rows.
Each ratio is the median of the seven paired times for enabled divided
by disabled. Values above one mean the fixed path took longer.

The last column uses a separate set of seven pairs against the sequential
fp32 FMA kernel in `locked_matmul` at `c6cd28d`. Its denominator is the
locked latency. The two fixed algorithms can have different solo bits.

| K | N | Type | M | Disabled ms | Enabled ms | Enabled / disabled | Enabled / locked |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 512 | float16 | 1 | 0.2180 | 0.2613 | 1.17× | 0.840× |
| 512 | 512 | float16 | 14 | 0.2548 | 0.2687 | 1.05× | 0.702× |
| 512 | 512 | float16 | 32 | 0.5866 | 0.6054 | 1.03× | 0.606× |
| 512 | 512 | float16 | 256 | 0.6045 | 0.6101 | 1.02× | 0.143× |
| 512 | 512 | bfloat16 | 1 | 0.2248 | 0.2782 | 1.25× | 0.632× |
| 512 | 512 | bfloat16 | 14 | 0.2620 | 0.2880 | 1.10× | 0.649× |
| 512 | 512 | bfloat16 | 32 | 0.5899 | 0.6021 | 1.02× | 0.522× |
| 512 | 512 | bfloat16 | 256 | 0.2665 | 0.2430 | 0.93× | 0.180× |
| 2048 | 2048 | float16 | 1 | 0.2530 | 0.3555 | 1.36× | 0.771× |
| 2048 | 2048 | float16 | 14 | 0.2656 | 0.3645 | 1.31× | 0.216× |
| 2048 | 2048 | float16 | 32 | 0.2534 | 0.2761 | 1.08× | 0.106× |
| 2048 | 2048 | float16 | 256 | 0.5644 | 0.5710 | 1.01× | 0.026× |
| 2048 | 2048 | bfloat16 | 1 | 0.2615 | 0.3358 | 1.30× | 0.660× |
| 2048 | 2048 | bfloat16 | 14 | 0.2986 | 0.3175 | 1.06× | 0.306× |
| 2048 | 2048 | bfloat16 | 32 | 0.2994 | 0.3208 | 1.07× | 0.167× |
| 2048 | 2048 | bfloat16 | 256 | 0.5804 | 0.5768 | 0.98× | 0.042× |
| 4096 | 4096 | float16 | 1 | 0.3517 | 0.9074 | 2.67× | 0.703× |
| 4096 | 4096 | float16 | 14 | 0.5851 | 0.9303 | 1.59× | 0.098× |
| 4096 | 4096 | float16 | 32 | 0.4100 | 0.4285 | 1.05× | 0.042× |
| 4096 | 4096 | float16 | 256 | 1.8565 | 1.7549 | 0.95× | 0.016× |
| 4096 | 4096 | bfloat16 | 1 | 0.3387 | 0.9864 | 2.90× | 0.556× |
| 4096 | 4096 | bfloat16 | 14 | 0.3632 | 0.4830 | 1.33× | 0.132× |
| 4096 | 4096 | bfloat16 | 32 | 0.4430 | 0.4488 | 1.01× | 0.062× |
| 4096 | 4096 | bfloat16 | 256 | 1.5209 | 1.5077 | 0.98× | 0.027× |
| 513 | 127 | float16 | 1 | 0.7372 | 0.7712 | 1.05× | 0.985× |
| 513 | 127 | float16 | 14 | 0.2194 | 0.2676 | 1.22× | 0.827× |
| 513 | 127 | float16 | 32 | 0.2440 | 0.2753 | 1.19× | 0.767× |
| 513 | 127 | float16 | 256 | 0.2602 | 0.2601 | 1.05× | 0.244× |
| 513 | 127 | bfloat16 | 1 | 0.5435 | 0.6060 | 1.12× | 0.850× |
| 513 | 127 | bfloat16 | 14 | 0.2588 | 0.3033 | 1.18× | 0.732× |
| 513 | 127 | bfloat16 | 32 | 0.2836 | 0.3301 | 1.16× | 0.843× |
| 513 | 127 | bfloat16 | 256 | 0.2669 | 0.3085 | 1.15× | 0.282× |

[Raw samples and row mismatches](../results/mlx-invariant-dense-m2-max-7666ea5.json.gz)
