---
name: Bug
about: A harness, kernel, or report failure
title: ""
labels: bug
---

## What happened

## What you expected

## How to reproduce

Include the command, model revision, quantization, batch size and slot.
Replace private prompts, paths and credentials with public examples.
Please leave out raw run files and environment dumps.

## For a change in answers or speed

- Did the same request change with different neighbors or after switching modes?
- Which token or chosen score changed first? Does the same batch repeat?
- For a slowdown, include the time ratio, token count and number of paired runs.
- For a worker regression, does restarting with `VLLM_BATCH_INVARIANT=0` restore the previous result?

## Environment

- Machine (chip, memory):
- macOS:
- Python:
- mlx / mlx-lm / vllm / vllm-metal versions:
- `VLLM_BATCH_INVARIANT` (unset, 0 or 1) and active operations:
