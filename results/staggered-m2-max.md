# Staggered arrivals on Apple M2 Max

In all **200 scenarios**, the probe produced the same 12 greedy token IDs
alone and with two neighbors. Each comparison ran on the same invariant
worker with the same token budget. The solo call ran first, so physical
cache allocation could differ between calls.

[Input IDs, step traces and outputs](staggered-m2-max.jsonl.gz) ·
[Driver](../examples/staggered.py) · [CPU replay check](../tests/test_scenarios.py)

## What the worker actually ran

| Token budget | Matching probes | Two probe chunks | Three probe chunks | Shared decode steps with late request |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 67/67 | 28 | 39 | 134 |
| 32 | 67/67 | 40 | 27 | 126 |
| 48 | 66/66 | 33 | 33 | 125 |

The budget limits the sum of prefill and decode tokens per scheduler
step. The middle two columns count how many mixed runs took two or
three steps to prefill the probe. The solo run always took two. The
last column counts steps, so a single probe can contribute several.

In every mixed run, an early neighbor shared the first prefill and then
decoded while the probe continued prefill. A late request arrived at
step 3, 4 or 5, using zero-based indices. Its prompt took two chunks
alongside probe decode. Both requests then decoded together before
the probe finished alone. The traces come from the worker's paged forward
calls. Counting submitted requests alone would miss serial execution.

For example, seed 0 submitted a 31-token probe at a budget of 16.
Solo prefill used 16 then 15 tokens. In the mixed run, the early request
used eight tokens of the first step's budget. Probe prefill used 8, 15 and 8
tokens. At step 5 the late request began prefill in chunks of 15 and 6
tokens while the probe decoded. Both decoded at step 7.

## Scope

The probe payloads are synthetic token IDs. Of 200 outputs, 75 ended
with at least four identical consecutive IDs. Each seed exercises one
budget. This checks token stability within that budget and does not
compare the same prompt across budgets. The experiment collected
neither logprobs nor stock-worker results. It cannot establish that
stock would fail, that the replacements are necessary or that scores
are identical.

## Reproduce

Check the saved measurements on a CPU. This rebuilds each request from
its seed, validates the saved worker layouts and checks output equality.

```sh
uv run --locked pytest -q tests/test_scenarios.py
```

To generate a fresh trace, set `MODEL` to a local snapshot of
`mlx-community/Qwen2.5-0.5B-Instruct-4bit`, revision
`a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. Run from the repository
root in the [offline worker environment](../docs/reference/invariant-mode.md#offline-vllm-metal-workers).
Use a new output path for each run.

```sh
python -m examples.staggered --model "$MODEL" --out runs/staggered.jsonl
python -m examples.staggered --model "$MODEL" --seed 0 --scenarios 1 \
  --out runs/staggered-seed-0.jsonl
```

A single-seed replay reconstructs the requests on a fresh worker.
To reproduce the history of KV allocations, run the original seed
range. The full run groups seeds by budget, starting a worker for each
group. The first seed in each group is recorded as `first_worker_seed`.

- Apple M2 Max, macOS 27.2.1 arm64, CPython 3.12.7 and NumPy 2.3.5.
- MLX 0.32.4, MLX-LM `0.32.3.dev12+g4cfc64784`, vLLM `0.34.0+cpu`
  (`62d4bc3c7`) and vLLM-Metal 0.34.0. The paged worker executed on
  Metal. The engine reported a BF16 model configuration.
- Worker bindings were `vllm_metal.qmm_tile32` and
  `vllm_metal.paged_decode`. Prefill attention and sampling stayed native.
- Two active requests at most, 128-token model limit, 32 KV blocks of
  16 tokens each, chunked prefill on, prefix caching and asynchronous
  scheduling off. Greedy sampling used seed zero and ignored EOS.
- Tokenizer initialization was disabled. The engine warned that chat
  template warmup failed. The requests used token IDs directly and all
  three workers completed their runs.
- The archive contains the original JSONL, compressed without edits.
  SHA-256 of the uncompressed bytes is
  `d97fde781fdc8b9c8225bf6b9969294719a6c9b6fd481ab99bf50b2508b7f4cf`.
  SHA-256 of the measured driver is
  `7dee4ebef816ec2ced92846de38ab8fee1917d3cef32890872fb06e283aa6cb9`.
