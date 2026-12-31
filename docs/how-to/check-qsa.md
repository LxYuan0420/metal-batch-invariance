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

When a replay differs, the command names the first changed row for each
schedule. For example, `native row 1 (2 words)` means two output values
changed in the second query. Row numbers start at zero.

In the JSON, `native_changed_words_by_row` and
`segmented.changed_words_by_row` compare every query with its single-row
replay. For a packed prefill, use `by_request.native_changed_words_by_row`
and `by_request.changed_words_by_row` to keep each request intact.
`direct.changed_words_by_row` uses the direct-write reference. The fields
`changed_words` and `first_difference` describe only the target at `slot`.

Equal counts can hide different rows. On an M2 Max with MLX 0.32.5,
native BF16 matched 2 of 32 mixed queries in both comparisons. Rows 9
and 13 matched by request. Rows 13 and 30 matched in single-row replay.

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
suite. A 95-token prompt joins a 272-token prompt at the first decode step.
The command compares each request with its own native solo run. It checks
the original configuration with all eight experts and a second configuration
that selects two experts per token. It exits unsuccessfully if the combined
configuration changes a single FP32 next-token logit in a solo or packed run.

The two controls address different sources of drift. Planning QSA keeps
each request's split count. Running dense projections and each mixture of
experts block per request also preserves their input widths. The model
still uses packed attention and paged state updates. Only the example's
model uses these replacements.

## What to expect on an M2 Max

With the patch above and MLX 0.32.5, the mixed request case matched 32 of
32 rows in both FP16 and BF16. Native scheduling matched 0 and 2 rows
respectively. Over 100 warm pairs, the planned call took 15% longer in
FP16 and 14% longer in BF16. Extra peak allocation rose from 0.25 to 2 MiB.

In the model example, every configuration matched all eight target tokens
and seven neighbor tokens. The table counts bitwise matches across the
512 next-token logits at each step.

| QSA | Projections and experts | Target (all) | Neighbor (all) | Target (top 2) | Neighbor (top 2) |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | Packed | 971/4096 | 870/3584 | 992/4096 | 790/3584 |
| Planned | Packed | 958/4096 | 887/3584 | 972/4096 | 864/3584 |
| Native | Per request | 1555/4096 | 1145/3584 | 1569/4096 | 1124/3584 |
| Planned | Per request | 4096/4096 | 3584/3584 | 4096/4096 | 3584/3584 |

The per-request calls add work. In a separate timing run with two experts
per token, the median time for all eight model steps went from 148 to
164 ms. The last six steps, when both requests were decoding, went from
43 to 57 ms. These are medians across 12 alternating pairs after one warm-up
pair. Each step includes the paged forward pass and synchronized evaluation
of logits and cache updates. It excludes setup and reference runs.

This check covers these inputs and seeded weights. It does not establish
parity for trained checkpoints, compare expert IDs or measure serving throughput.
