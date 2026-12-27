---
quadrant: reference
---

# Backend support matrix

| Backend | Execution | Token evidence | Use |
| --- | --- | --- | --- |
| `fake` | CPU, base installation | Synthetic token IDs, chosen logprobs and up to two top logprobs | Exercise the harness, introduce a known divergence and test report generation. |
| `mlx-lm` | Apple Silicon with MLX-LM and a compatible checkpoint | Generated token IDs and chosen logprobs | Compare rows in greedy text generation. Partial KL is unavailable. |
| `vllm-metal` | Apple Silicon with a separately installed compatible vLLM and Metal plugin | Generated token IDs, chosen logprobs and available top logprobs | Measure offline `LLM.generate`. The adapter checks sequence capacity and prefix-cache settings and records the resolved engine configuration. |

The matrix describes measurements the adapter can produce. A guarantee for a
specific model, weight format, kernel or chip needs evidence for that
configuration. A process with invariant mode enabled can have zero registered
replacements. Inspect `invariant.swapped_ops` and the recorded backend before
interpreting an on/off comparison. [Invariant mode](invariant-mode.md)

The stock quantized matmul study records measured shapes, weight formats and
the first differing row count on an M2 Max. The quick operator benchmark also
includes dense matmul and attention over gathered pages. [Published operator results](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/README.md#operators)
