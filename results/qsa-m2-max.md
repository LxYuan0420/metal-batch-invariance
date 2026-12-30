# Qwen sparse attention with a short or long neighbor

On an Apple M2 Max, **changing only the length and selected groups of the
second request changed the first request's output at batch size two**.
The input tensors had the same shapes in both calls. The first request kept
the same query, visible tokens, KV pages, page table, group IDs and slot.

| Other work in the call | Query rows | KV splits | FP16 changes | BF16 changes | FP16 / BF16 changes with solo splits |
| --- | ---: | ---: | ---: | ---: | ---: |
| None, repeated solo | 1 | 32 | 0 | 0 | — |
| Decode at 32 tokens | 2 | 32 | 0 | 0 | 0 / 0 |
| Decode at 2,305 tokens | 2 | 16 | 8 | 1 | 0 / 0 |
| Same long neighbor, reversed rows | 2 | 16 | 8 | 1 | 0 / 0 |
| 31 prefill rows plus the decode row | 32 | 1 | 11 | 3 | — |

Counts compare the target's 4,096 output values to a fresh call with just
that query row. The last column repeats the two-row call with the same
inputs and the solo partition count. Only the partition decision changes.
The 32-row grid writes directly and bypasses the selector, so that control
does not apply there. Reversing the rows tests the kernel's request mapping.
The mixed case contains two requests, with 31 rows belonging to one request.

[Measurements and source fingerprints](qsa-m2-max.json) · [Reproducer](../examples/qsa_batch_probe.py) · [Independent reference](../mbi/microbench/qsa_reference.py)

## What the control isolates

The launcher considers both the longest row and the total work in the grid.
A long neighbor takes the target from 32 to 16 partitions. Each partition
processes a different stripe of KV tiles. Merging the partial softmax
statistics then changes the order of floating-point operations. Restoring
32 splits removed every observed two-row difference on this input.

For example, at zero-based head 11, channel 102, the BF16 outputs straddle
the FP64 reference.

| Solo | Long neighbor | FP64 |
| ---: | ---: | ---: |
| 0.0015869140625 | 0.00159454345703125 | 0.0015907219244341115 |

Across layouts, the largest absolute error against FP64 was 0.00004485
in FP16 and 0.0004373 in BF16 (rounded up). Both are within the respective
0.0005 and 0.002 accuracy bounds for this fixture. A tolerance check alone
would miss the batch-dependent values.

This experiment isolates one attention operator with group selection held
fixed for the target. It does not run the indexer, router, logits or sampler.
It cannot establish a token change or explain differences between two
implementations that use different matrix accumulation orders. The forced split count is used only for diagnosis.

## Reproduce on a Mac

Use a separate Python process with MLX, NumPy and a compatible
`vllm-metal` checkout containing the unified QSA launcher. No checkpoint,
server or network connection is needed once the environment is ready.
Run from the root of this repository.

```sh
python -m examples.qsa_batch_probe --out runs/qsa.json
```

Use `--require-invariant` to exit unsuccessfully on any changed native
word after writing the JSON. The probe temporarily intercepts the split
selector in its own process. It calls the original planner for native
measurements and restores it after each launch. Keep it out of serving
processes. The regression test checks the pinned control exactly and
compares native results against FP64 independently.

```sh
python -m pytest tests/test_qsa_reference.py tests/test_qsa_probe.py
```

### Measured setup

- Apple M2 Max, macOS 27.2.1 arm64, Python 3.12.7, NumPy 2.3.5,
  MLX and MLX-Metal 0.32.4. This is a correctness experiment without timings.
- QSA launcher and runtime-compiled shaders from `vllm-metal` source
  `e9015f6c69a3f068c359d06095cfce53c07455a5`. The surrounding
  environment had vLLM 0.34.0+cpu. The source hashes in the JSON identify
  the actual launcher and shader strings used.
- NumPy seed 2049, 16 query heads, two KV heads, width 256, scale 1/16.
  Each 2,305-token context spans three nonconsecutive 1,056-token pages.
  The target sees 512 evenly spaced complete groups of four among 576,
  plus the one-token tail. Unused cache entries contain NaNs.
- The CPU reference gathers selected tokens from the original logical
  contexts after rounding inputs to the measured dtype. It computes
  stable softmax and weighted values per query head in FP64. Native
  results widen exactly to FP32 before bit comparison, preserving signed
  zero. Every isolated replay must match the original solo output.
