# Cached decode cost

Only the MLX-LM projections change. Attention, normalization, cache updates and
sampling stay stock. Both arms start from a fresh stock prefill.

The prediction adds each projection group's median paired change to the median
stock step. Measured slowdown is the median of the paired fixed/stock ratios.
The residual is measured minus predicted slowdown. Times per token divide batch
latency by the number of prompts.

| Batch | Stock ms | Fixed ms | Predicted ms | Predicted ms/token | Fixed ms/token | Predicted slowdown | Measured slowdown | Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.3238 | 14.0169 | 11.8195 | 11.8195 | 14.0169 | 2.220x | 2.278x | +0.058x |
| 2 | 8.5319 | 12.5386 | 16.0105 | 8.0053 | 6.2693 | 1.877x | 1.735x | -0.141x |
| 8 | 5.9480 | 9.7232 | 9.4683 | 1.1835 | 1.2154 | 1.592x | 1.602x | +0.011x |
| 32 | 10.0073 | 13.7663 | 12.2448 | 0.3826 | 0.4302 | 1.224x | 1.375x | +0.152x |

## Isolated projections

Each shape is timed as a group using all its original inputs and weights.
Per-call times divide the median group duration by the number of calls.

| Batch | Operation | K x N | Dtype | Bias | Weights | Calls/step | Stock median ms/call | Fixed median ms/call |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | qmm | 896 x 896 | mlx.core.float16 | yes | 4-bit, group 64 | 24 | 0.0219 | 0.0563 |
| 1 | qmm | 896 x 128 | mlx.core.float16 | yes | 4-bit, group 64 | 48 | 0.0113 | 0.0292 |
| 1 | qmm | 896 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0172 | 0.0536 |
| 1 | qmm | 896 x 4864 | mlx.core.float16 | no | 4-bit, group 64 | 48 | 0.0245 | 0.0614 |
| 1 | qmm | 4864 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0276 | 0.0738 |
| 1 | qmm | 896 x 151936 | mlx.core.float16 | no | 4-bit, group 64 | 1 | 0.8526 | 1.9238 |
| 2 | qmm | 896 x 896 | mlx.core.float16 | yes | 4-bit, group 64 | 24 | 0.0306 | 0.0818 |
| 2 | qmm | 896 x 128 | mlx.core.float16 | yes | 4-bit, group 64 | 48 | 0.0142 | 0.0403 |
| 2 | qmm | 896 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0252 | 0.0783 |
| 2 | qmm | 896 x 4864 | mlx.core.float16 | no | 4-bit, group 64 | 48 | 0.0649 | 0.0990 |
| 2 | qmm | 4864 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0551 | 0.1142 |
| 2 | qmm | 896 x 151936 | mlx.core.float16 | no | 4-bit, group 64 | 1 | 1.9572 | 2.6434 |
| 8 | qmm | 896 x 896 | mlx.core.float16 | yes | 4-bit, group 64 | 24 | 0.0328 | 0.0479 |
| 8 | qmm | 896 x 128 | mlx.core.float16 | yes | 4-bit, group 64 | 48 | 0.0136 | 0.0306 |
| 8 | qmm | 896 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0273 | 0.0426 |
| 8 | qmm | 896 x 4864 | mlx.core.float16 | no | 4-bit, group 64 | 48 | 0.0220 | 0.0426 |
| 8 | qmm | 4864 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0280 | 0.0510 |
| 8 | qmm | 896 x 151936 | mlx.core.float16 | no | 4-bit, group 64 | 1 | 0.6015 | 1.0005 |
| 32 | qmm | 896 x 896 | mlx.core.float16 | yes | 4-bit, group 64 | 24 | 0.0347 | 0.0556 |
| 32 | qmm | 896 x 128 | mlx.core.float16 | yes | 4-bit, group 64 | 48 | 0.0135 | 0.0320 |
| 32 | qmm | 896 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.0339 | 0.0584 |
| 32 | qmm | 896 x 4864 | mlx.core.float16 | no | 4-bit, group 64 | 48 | 0.0505 | 0.0704 |
| 32 | qmm | 4864 x 896 | mlx.core.float16 | no | 4-bit, group 64 | 24 | 0.1379 | 0.0882 |
| 32 | qmm | 896 x 151936 | mlx.core.float16 | no | 4-bit, group 64 | 1 | 1.2902 | 1.7770 |
