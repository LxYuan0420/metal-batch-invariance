---
quadrant: explanation
---

# Should MLX fix the reduction order by default?

**Keep both experiments opt-in.** The fixed dense schedule was expensive
for a single row. The fixed quantized schedule slowed wider projections and
training steps. A single default would charge that cost to every matching
operation, including calls outside language models.

## What changes

These are two separate experiments at MLX revision `7666ea5`. The options
belong to the patches. A released MLX wheel does not provide this contract.

- [Dense][dense] selects a 32 × 32 × 16 Steel tile in `matmul.cpp` before
  the vector, split-K and accelerator paths. It fixes tail handling. The
  tests cover contiguous rows and a shared transposed weight. Biased
  `nn.Linear` uses AddMM and keeps its usual path.
- [Quantized][qmm] selects the existing vector reduction in `quantized.cpp`
  for every row count with shared transposed affine 4-bit and 8-bit weights.
  Batched weights and the reverse product for input gradients keep their
  usual paths.

Neither patch changes signatures or checkpoint formats. A new reduction
order can change a solo result. Record the original solo outputs before
switching and establish a separate reference for the new mode. Evaluate
inside the configuration scope because MLX dispatch is lazy.

## Cost by workload

Each cell is the median of seven paired on/off time ratios on one M2 Max,
macOS 27.2.1, MLX `0.33.0.dev20261230+7666ea5`. Both arms use the same
patched build, resident inputs and a 4,096 × 4,096 FP16 projection.
Quantized runs use affine Q4 with groups of 64. A ratio of 2 means twice
the elapsed time.

| Workload | 1 row | 32 rows | 256 rows |
| --- | ---: | ---: | ---: |
| Dense forward | 2.67× | 1.05× | 0.95× |
| Dense SGD | 1.47× | 1.11× | 1.01× |
| Q4 forward | 0.99× | 2.31× | 3.85× |
| Rank-16 adapter SGD through frozen Q4 | 0.99× | 1.66× | 2.34× |

At 32 rows, the dense and Q4 forward tests found 56 and 4,695 output
words different from their stock solo references across the sampled
slots. The fixed paths matched their own solo references in both cases.
[Dense samples][dense-data] and [Q4 samples][qmm-data] include the other
sizes and data types.

Each [training step][steps] starts from the same parameters, computes mean squared
error in FP32, differentiates and updates the trainable weights once.
The adapter feeds the frozen projection so the gradient passes through it.
Both steps checked finite losses and finite, changed parameters. Losses
also changed between modes at 32 rows. These times cover one layer.
They establish neither model convergence nor deterministic gradients.

## Reproduce

Build the [dense][dense] and [quantized][qmm] patches in separate
environments. Run these commands from the project root with the matching
build on the Python path. Set `KIND` to `dense` or `qmm`. Both builds have
the same version string. If no loss or weight update changes across the
training grid, the script cannot verify activation and saves no timings.

```bash
python -m examples.bench_mlx_dispatch "$KIND" --out "runs/$KIND-forward.json"
python -m examples.bench_mlx_training "$KIND" --out "runs/$KIND-step.json"
```

## Proposed rollout

1. **Opt in per operation.** Require zero changed output words against
   the selected mode's solo result across all supported shapes, dtypes,
   slots and row permutations. Check disabled behavior against the
   unmodified build. Keep the two flags independent.
2. **Trial a default in a release candidate.** First repeat on at least
   three physical chip generations. For every workload, require the upper
   95% bound on paired median time below 1.05×, including decode, prefill
   and training. Run full training jobs against an agreed loss and accuracy
   tolerance before changing any training default. Publish changed solo
   results and the exact scope. Today's measurements fail the cost gate.
3. **Promote one operation at a time.** Require one full release candidate
   with no unresolved correctness or cost regressions. Preserve an explicit
   zero for `MLX_METAL_INVARIANT_MATMUL` or `MLX_METAL_INVARIANT_QMM`.
   If a regression appears, restore zero for the affected operation,
   restart the process and replay the original reference.

[dense]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/patches/mlx-7666ea5-invariant-dense.md
[qmm]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/patches/mlx-7666ea5-invariant-qmm.md
[dense-data]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/mlx-invariant-dense-m2-max-7666ea5.json.gz
[qmm-data]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/mlx-invariant-qmm-m2-max-7666ea5.json.gz
[steps]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/dispatch-policy-m2-max.json
