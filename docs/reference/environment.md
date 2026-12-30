---
quadrant: reference
---

# Environment variables

| Variable | Values and effect |
| --- | --- |
| `MBI_ALLOW_UNSUPPORTED` | Exactly `1` allows [unverified invariant configurations](support-matrix.md) in offline vLLM-Metal with a warning. |
| `VLLM_BATCH_INVARIANT` | `1`, `true` and `yes` enable the registry for `run`, `sweep`, `bench` and `bisect`. Whitespace and letter case are ignored. Replay restores the recorded mode. For `mbi perf --mode off` (the default) and `mbi perf --compare`, unset this variable or set it to `0`. Those commands require stock measurements. Use `--mode on` for an invariant-only measurement. |
| `MBI_VLLM_TRACE_LAYERS` | Set to `1` for `mbi bisect --backend vllm-metal` to install the diagnostic in its dedicated engine. Other commands use their normal worker. |
| `MBI_REQUIRE_METAL` | Exactly `1` makes an unavailable device an error when the Metal probe runs. With the default setting, applicable tests can skip on a CPU host. |
| `MBI_VLLM_KV_CACHE_MEMORY_BYTES` | Positive integer. Set the vLLM engine's KV cache budget in bytes. |
| `MBI_VLLM_MAX_MODEL_LEN` | Positive integer. Set the vLLM engine's maximum context length in tokens. |
| `MBI_VLLM_MAX_NUM_BATCHED_TOKENS` | Positive integer. Limit the tokens the vLLM scheduler may batch in one iteration. |

Leave an engine limit unset to use the engine or harness default. Replay restores the values from the recorded manifest.

The manifest captures process variables whose names begin with `VLLM_`, `MLX_` or `MBI_`. The writer redacts `VLLM_API_KEY`. Recording a variable does not mean the harness interprets it. The selected engine can also consume its own configuration. [Run schema](run-schema.md)
