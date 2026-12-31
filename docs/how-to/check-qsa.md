---
quadrant: how-to
---

# Check Qwen sparse attention on Metal

From this repository, use the Python environment that runs vLLM-Metal on your
Mac. It needs the [Split-KV QSA launcher](https://github.com/vllm-project/vllm-metal/commit/e9015f6c69a3f068c359d06095cfce53c07455a5).
The check needs no model weights or running server.

```sh
python -m mbi qsa
```

Each fraction counts query rows whose output bits match the same work in
isolation. **Native** uses the engine's batch schedule. **Planned** keeps the
split count the engine would choose for the isolated input. A changed row can
still be within the usual numerical tolerance.

The mixed case packs one decode token with a 31-token prefill. The two lines
answer different questions.

- **Requests** keeps all 31 prefill tokens together when running the second
  request alone. Use this comparison for a serving workload.
- **Single rows** runs each query alone. Use this comparison to isolate
  scheduling effects inside the attention operator.

The check exits unsuccessfully if the planned output drifts. To fail on
native drift as well, use `--require-invariant`. An optional JSON report
is written before the verdict.

```sh
python -m mbi qsa --timing-pairs 100 --out runs/qsa.json
```

The time ratio is the median paired planned/native latency. Timings include
host planning, device indexing and synchronization. They exclude reference
replays. Peak MiB measures extra MLX allocation above resident inputs per
warm call. The JSON includes a separate direct-write control measured
against its own direct-write baseline.

## Try the per-request planner in a model

The original launcher has no split override. On that version the command
prints `diagnostic` and temporarily intercepts the selector in its own
process. Keep the diagnostic out of serving processes. Its timings include
the hook overhead.

For an explicit split parameter, use a **disposable** vLLM-Metal checkout
at `e9015f6c` with its test dependencies and native extension installed.
Set `METAL` to the checkout path. Run these commands from this repository.

```sh
git -C "$METAL" apply "$PWD/patches/vllm-metal-e9015f6c-qsa.patch"
PYTHONPATH="$METAL" python -m mbi qsa --timing-pairs 100
PYTHONPATH="$METAL" python -m examples.qsa_model
```

The patch leaves native scheduling as the default. The example assigns
`request_attention` to each QSA wrapper on the test model. It uses the
scheduler's request boundaries and visible lengths, groups rows that share
a split count and restores the original row order. It reuses the native
Metal shaders and leaves page tables and cache storage in place.

The example runs a seeded eight-layer Qwen4 model from the upstream test
suite. It compares eight greedy tokens and all target logits with and
without a second prompt joining at the first decode step. It also checks
that the new schedule preserves native solo logits. Other layers can still
change the model output. This experiment does not enable invariant mode
for Qwen4 or measure a trained checkpoint.

## What to expect on an M2 Max

With the patch above and MLX 0.32.5, the mixed request case matched 32 of
32 rows in both FP16 and BF16. Native scheduling matched 0 and 2 rows
respectively. Over 100 warm pairs, the planned call took 15% longer in
FP16 and 14% longer in BF16. Extra peak allocation rose from 0.25 to 2 MiB.

In the eight-layer example both schedules matched all eight generated tokens.
Only 971 of 4,096 logits matched exactly with native scheduling and 958 with
the planner. Matching the attention rows alone did not improve whole-model
agreement in this test.
